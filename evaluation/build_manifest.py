"""Build deterministic T3c foreign selections in HyloFrac's original pool.

Only fragment identities are stored.  The evaluator reads the same decimated
fragments from GARF's HDF5, so the geometry protocol stays compatible with the
published none-degradation results.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re

import numpy as np


def rng_for(scene_id: str, seed_offset: int = 0) -> np.random.Generator:
    digest = hashlib.sha256(f"{scene_id}|foreign".encode()).digest()
    seed = int.from_bytes(digest[:8], "little") ^ int(seed_offset)
    return np.random.default_rng(seed)


def scan_scene(split_dir: str, specimen: str, variant: str) -> dict:
    scene_dir = os.path.join(split_dir, specimen, variant)
    with open(
        os.path.join(scene_dir, "metadata.json"), "r", encoding="utf-8"
    ) as handle:
        meta = json.load(handle)
    fragments = sorted(
        name[:-4]
        for name in os.listdir(os.path.join(scene_dir, "fragments"))
        if name.startswith("frag_") and name.endswith(".obj")
    )
    return {
        "scene_id": f"{specimen}_{variant}",
        "part": str(meta.get("part", "")).lower(),
        "fragments": fragments,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--splits", nargs="+", default=["val", "test"])
    parser.add_argument("--seed-offset", type=int, default=0)
    args = parser.parse_args()

    manifest: dict[str, dict] = {}
    for split in args.splits:
        split_dir = os.path.join(args.root, split)
        scenes: list[dict] = []
        for specimen in sorted(os.listdir(split_dir)):
            specimen_dir = os.path.join(split_dir, specimen)
            if not os.path.isdir(specimen_dir) or not re.fullmatch(
                r"\d{6,9}", specimen
            ):
                continue
            for variant in sorted(os.listdir(specimen_dir)):
                scene_dir = os.path.join(specimen_dir, variant)
                if not variant.startswith("v") or not os.path.isdir(scene_dir):
                    continue
                if not os.path.isdir(os.path.join(scene_dir, "fragments")):
                    continue
                item = scan_scene(split_dir, specimen, variant)
                item["specimen"] = specimen
                item["split"] = split
                scenes.append(item)

        pools: dict[str, list[dict]] = {}
        for item in scenes:
            pools.setdefault(item["part"], [])
            for fragment in item["fragments"]:
                pools[item["part"]].append(
                    {
                        "source_scene": f"hylofrac/{split}/{item['scene_id']}",
                        "source_id": item["scene_id"],
                        "piece": fragment,
                    }
                )

        for item in scenes:
            scene_id = item["scene_id"]
            specimen = item["specimen"]
            pool = [
                candidate
                for candidate in pools[item["part"]]
                if not candidate["source_id"].startswith(f"{specimen}_v")
            ]
            if not pool:
                raise RuntimeError(f"{scene_id}: empty foreign pool for {item['part']}")
            entry = {
                "split": split,
                "part": item["part"],
                "pool_size": len(pool),
            }
            for count in (1, 2, 3):
                rng = rng_for(scene_id, args.seed_offset)
                chosen = rng.choice(
                    len(pool), size=min(count, len(pool)), replace=False
                )
                entry[str(count)] = [pool[int(index)] for index in chosen]
            manifest[scene_id] = entry

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2, sort_keys=True)
    print(f"[manifest] scenes={len(manifest)} -> {args.out}")
    for split in args.splits:
        print(
            f"[manifest] {split}: {sum(v['split'] == split for v in manifest.values())}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
