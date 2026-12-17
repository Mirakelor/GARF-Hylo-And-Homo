"""Pack HyloFrac meshes and adjacency labels for GARF.

Interface labels are recomputed after mesh simplification using the distance
tolerance from each scene's adjacency file.

Output layout (read directly by ``assembly.data.breaking_bad``):

    /data_split/everyday/{train,val,test}   variable-length sample names
    /<sample name>/pieces_names             fragment file stems
    /<sample name>/removal_masks            (P, P) bool, iterative removal
    /<sample name>/removal_order            (P,)   piece removed at each step
    /<sample name>/pieces/<idx>/vertices    (V, 3) float32
    /<sample name>/pieces/<idx>/faces       (F, 3) int32
    /<sample name>/pieces/<idx>/shared_faces (F,)  int64, neighbour id or -1
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import h5py
import numpy as np
import trimesh

trimesh.util.log.setLevel("ERROR")

SPLITS = ("train", "val", "test")
CATEGORY = "everyday"
PAD = 3  # zero-padded piece group keys -> h5py key order == numeric order


# --------------------------------------------------------------------------- #
# geometry helpers
# --------------------------------------------------------------------------- #


def load_mesh(path: str) -> trimesh.Trimesh:
    mesh = trimesh.load(path, force="mesh", process=False)
    if isinstance(mesh, trimesh.Scene):
        mesh = trimesh.util.concatenate(tuple(mesh.geometry.values()))
    return mesh


def decimate(mesh: trimesh.Trimesh, face_target: int) -> trimesh.Trimesh:
    """Quadric-decimate down to ``face_target`` faces (no-op if already small)."""
    if face_target <= 0 or len(mesh.faces) <= face_target:
        return mesh
    try:
        out = mesh.simplify_quadric_decimation(face_count=int(face_target))
    except Exception as exc:  # noqa: BLE001 - decimation is best effort
        print(f"[warn] decimation failed ({exc}); keeping full mesh", flush=True)
        return mesh
    if len(out.faces) == 0:
        return mesh
    return out


def label_interface_faces(
    meshes: list[trimesh.Trimesh],
    edges: list[tuple[int, int]],
    eps: float,
    samples_per_face: int = 6,
    sample_cap: int = 200_000,
) -> list[np.ndarray]:
    """Per-face neighbour id for faces lying on a fracture interface.

    Reimplements the rule from HyloFrac's ``annotate.py``: a face of fragment
    ``i`` is an interface face for neighbour ``j`` when all three of its
    vertices lie within ``eps`` of fragment ``j``.  ``j`` is represented by a
    dense surface sample (``samples_per_face`` points per face) so that the
    test measures distance to the *surface* rather than to the sparse vertices
    left behind by decimation.
    """
    from scipy.spatial import cKDTree

    n = len(meshes)
    verts = [np.asarray(m.vertices, dtype=np.float64) for m in meshes]
    faces = [np.asarray(m.faces) for m in meshes]
    clouds = []
    for m in meshes:
        count = min(sample_cap, max(samples_per_face, samples_per_face * len(m.faces)))
        surf, _ = trimesh.sample.sample_surface(m, count)
        clouds.append(cKDTree(np.asarray(surf, dtype=np.float64)))

    out = [np.full(len(faces[k]), -1, dtype=np.int64) for k in range(n)]
    for i, j in edges:
        d, _ = clouds[j].query(verts[i], k=1)
        sel = (d < eps)[faces[i]].all(axis=1)
        out[i][sel] = j
        d, _ = clouds[i].query(verts[j], k=1)
        sel = (d < eps)[faces[j]].all(axis=1)
        out[j][sel] = i
    return out


def removal_plan(graph: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Iteratively drop pieces while the remaining graph stays connected.

    Same rule as GARF's ``process_breakingbad.py``: walk pieces largest-volume
    first and remove one only if the rest stays connected.  This produces the
    missing-part schedules used by the ``num_removal`` evaluation.
    """
    from scipy.sparse.csgraph import connected_components

    n = graph.shape[0]
    order_largest_first = np.arange(n)[::-1]  # caller passes volume-sorted
    removal_masks, removal_order = [], []
    keep = np.ones(n, dtype=bool)
    for _ in range(n):
        for idx in order_largest_first:
            if not keep[idx]:
                continue
            trial = keep.copy()
            trial[idx] = False
            if not trial.any():
                continue
            sub = graph[np.ix_(trial, trial)]
            n_comp, _ = connected_components(sub, directed=False)
            if n_comp == 1:
                keep = trial
                removal_masks.append(trial.copy())
                removal_order.append(idx)
                break
    return np.array(removal_masks, dtype=bool), np.array(removal_order, dtype=np.int64)


# --------------------------------------------------------------------------- #
# per-scene packing
# --------------------------------------------------------------------------- #


def process_scene(job: dict) -> tuple[str, dict] | None:
    scene_dir = job["scene_dir"]
    split = job["split"]
    face_target = job["face_target"]
    frac_dir = os.path.join(scene_dir, "fragments")
    frag_files = [f for f in os.listdir(frac_dir) if f.endswith(".obj")]
    if not frag_files:
        return None
    # frag_00.obj -> 0 so the GT adjacency indices line up with the file order
    frag_files.sort(key=lambda f: int(os.path.splitext(f)[0].split("_")[-1]))
    indices = [int(os.path.splitext(f)[0].split("_")[-1]) for f in frag_files]
    pos = {idx: k for k, idx in enumerate(indices)}  # GT index -> local slot
    n_parts = len(frag_files)
    if not (job["min_parts"] <= n_parts <= job["max_parts"]):
        return None

    try:
        meshes = [
            decimate(load_mesh(os.path.join(frac_dir, f)), face_target)
            for f in frag_files
        ]
    except Exception as exc:  # noqa: BLE001
        print(f"[skip] {scene_dir}: {exc}", flush=True)
        return None
    if any(len(m.faces) == 0 for m in meshes):
        return None

    # ---- GT adjacency -----------------------------------------------------
    adj_path = os.path.join(scene_dir, "gt", "adjacency.json")
    raw_edges: list[dict] = []
    eps_adj = 0.02
    if os.path.exists(adj_path):
        with open(adj_path, encoding="utf-8") as fh:
            adj = json.load(fh)
        eps_adj = float(adj.get("eps", eps_adj))
        raw_edges = list(adj.get("edges", []))

    graph = np.zeros((n_parts, n_parts), dtype=bool)
    edges: list[tuple[int, int]] = []
    for e in raw_edges:
        gi, gj = int(e["frag_i"]), int(e["frag_j"])
        if gi not in pos or gj not in pos:
            continue
        i, j = pos[gi], pos[gj]
        if graph[i, j]:
            continue
        graph[i, j] = graph[j, i] = True
        edges.append((i, j))

    # ---- fracture-surface labels -----------------------------------------
    shared_faces = label_interface_faces(meshes, edges, eps_adj)

    # ---- missing-part schedule -------------------------------------------
    volumes = np.array([abs(float(m.volume)) for m in meshes])
    order_largest_first = np.argsort(volumes)[::-1]
    # removal_plan walks pieces largest first; pass the order via a permutation
    g_perm = graph[np.ix_(order_largest_first, order_largest_first)]
    masks_perm, order_perm = removal_plan(g_perm)
    removal_masks = np.zeros((n_parts, n_parts), dtype=bool)
    for r in range(len(masks_perm)):
        full = np.zeros(n_parts, dtype=bool)
        full[order_largest_first[masks_perm[r]]] = True
        removal_masks[r] = full
    removal_order = (
        order_largest_first[order_perm]
        if len(order_perm)
        else np.array([], dtype=np.int64)
    )

    specimen = job["specimen"]
    variant = job["variant"]
    name = f"hylofrac/{split}/{specimen}_{variant}"

    payload = {
        "name": name,
        "split": split,
        "pieces_names": np.array(
            [os.path.splitext(f)[0] for f in frag_files], dtype=object
        ),
        "vertices": [np.asarray(m.vertices, dtype=np.float32) for m in meshes],
        "faces": [np.asarray(m.faces, dtype=np.int32) for m in meshes],
        "shared_faces": shared_faces,
        "removal_masks": removal_masks,
        "removal_order": removal_order,
        "n_edges": len(edges),
        "n_fracture_faces": int(sum(int((sf != -1).sum()) for sf in shared_faces)),
        "n_faces": int(sum(len(m.faces) for m in meshes)),
        "eps": eps_adj,
    }
    return name, payload


# --------------------------------------------------------------------------- #
# driver
# --------------------------------------------------------------------------- #


def collect_jobs(root: str, splits) -> list[dict]:
    jobs = []
    for split in splits:
        split_dir = os.path.join(root, split)
        if not os.path.isdir(split_dir):
            continue
        for specimen in sorted(os.listdir(split_dir)):
            sdir = os.path.join(split_dir, specimen)
            if not os.path.isdir(sdir):
                continue
            for variant in sorted(os.listdir(sdir)):
                vdir = os.path.join(sdir, variant)
                if not vdir.startswith(os.path.join(sdir, "v")):
                    continue
                if not os.path.isdir(os.path.join(vdir, "fragments")):
                    continue
                jobs.append(
                    {
                        "scene_dir": vdir,
                        "split": split,
                        "specimen": specimen,
                        "variant": variant,
                    }
                )
    return jobs


def write_atomically(h5, name, payload, str_dtype):
    grp = h5.create_group(name)
    grp.create_dataset(
        "pieces_names",
        data=np.array([s.encode() for s in payload["pieces_names"]], dtype=object),
        dtype=str_dtype,
    )
    grp.create_dataset(
        "removal_masks", data=payload["removal_masks"], compression="gzip"
    )
    grp.create_dataset(
        "removal_order", data=payload["removal_order"], compression="gzip"
    )
    pieces = grp.create_group("pieces")
    for k, key in enumerate(
        sorted(
            range(len(payload["vertices"])), key=lambda i: payload["pieces_names"][i]
        )
    ):
        sub = pieces.create_group(f"{k:0{PAD}d}")
        sub.create_dataset(
            "vertices", data=payload["vertices"][key], compression="gzip", shuffle=True
        )
        sub.create_dataset(
            "faces", data=payload["faces"][key], compression="gzip", shuffle=True
        )
        sub.create_dataset(
            "shared_faces", data=payload["shared_faces"][key], compression="gzip"
        )


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--splits", nargs="*", default=list(SPLITS))
    ap.add_argument(
        "--face-target",
        type=int,
        default=50000,
        help="quadric-decimation budget per fragment (0 = keep)",
    )
    ap.add_argument("--min-parts", type=int, default=2)
    ap.add_argument("--max-parts", type=int, default=100)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--limit", type=int, default=0, help="debug: cap scenes per split")
    ap.add_argument(
        "--only",
        default=None,
        help="debug: only scenes whose path contains this substring",
    )
    args = ap.parse_args()

    jobs = collect_jobs(args.root, args.splits)
    if args.only:
        jobs = [j for j in jobs if args.only in j["scene_dir"]]
    if args.limit:
        per_split: dict[str, int] = {}
        capped = []
        for j in jobs:
            per_split.setdefault(j["split"], 0)
            if per_split[j["split"]] < args.limit:
                per_split[j["split"]] += 1
                capped.append(j)
        jobs = capped
    for j in jobs:
        j.update(
            {
                "face_target": args.face_target,
                "min_parts": args.min_parts,
                "max_parts": args.max_parts,
            }
        )
    print(f"[pack] {len(jobs)} scenes from {args.root} -> {args.out}", flush=True)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    tmp = args.out + ".partial"
    if not jobs:
        ap.error("No matching scenes")
    if os.path.exists(tmp) or os.path.exists(args.out):
        ap.error("Choose a new output path")
    str_dtype = h5py.string_dtype(encoding="utf-8")

    names: dict[str, list[str]] = {s: [] for s in args.splits}
    stats = {"kept": 0, "skipped": 0, "faces": 0, "frac_faces": 0, "edges": 0}
    t0 = time.time()

    with (
        h5py.File(tmp, "x") as h5,
        ProcessPoolExecutor(max_workers=args.workers) as pool,
    ):
        for k, (name, payload) in enumerate(
            pool.map(process_scene, jobs, chunksize=1), 1
        ):
            if name is None:
                stats["skipped"] += 1
            else:
                write_atomically(h5, name, payload, str_dtype)
                names[payload["split"]].append(name)
                stats["kept"] += 1
                stats["faces"] += payload["n_faces"]
                stats["frac_faces"] += payload["n_fracture_faces"]
                stats["edges"] += payload["n_edges"]
            if k % 50 == 0 or k == len(jobs):
                print(
                    f"[pack] {k}/{len(jobs)} kept={stats['kept']} "
                    f"skipped={stats['skipped']} {time.time() - t0:.0f}s",
                    flush=True,
                )

        split_grp = h5.create_group("data_split").create_group(CATEGORY)
        for split in args.splits:
            if not names[split]:
                continue
            split_grp.create_dataset(
                split,
                data=np.array([s.encode() for s in names[split]], dtype=object),
                dtype=str_dtype,
            )
        h5.attrs["source"] = "HyloFrac"
        h5.attrs["face_target"] = args.face_target
        h5.attrs["min_parts"] = args.min_parts
        h5.attrs["max_parts"] = args.max_parts

    os.replace(tmp, args.out)
    print(
        f"[pack] done: kept={stats['kept']} skipped={stats['skipped']} "
        f"faces={stats['faces']:,} fracture_faces={stats['frac_faces']:,} "
        f"edges={stats['edges']:,}",
        flush=True,
    )
    for split in args.splits:
        print(f"[pack]   {split}: {len(names[split])} scenes", flush=True)
    print(f"[pack] wrote {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
