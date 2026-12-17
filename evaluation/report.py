"""Summarize GARF scene predictions without importing the model."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from hylofrac.eval.metrics import rmse_rot_geodesic, rmse_trans
from scipy.spatial.transform import Rotation


def rotation_matrices(poses):
    # GARF stores WXYZ. SciPy expects XYZW by default.
    return Rotation.from_quat(poses[:, [4, 5, 6, 3]]).as_matrix()


def score(scene):
    foreign = len(list(filter(None, scene.get("redundant_pieces", "").split(","))))
    count = int(scene["num_parts"]) - foreign
    gt = np.asarray(scene["gt_trans_rots"], dtype=float)[:count]
    pred = np.asarray(scene["pred_trans_rots"][-1], dtype=float)[:count]
    if count < 1 or gt.shape != (count, 7) or pred.shape != gt.shape:
        raise ValueError(f"Invalid pose dimensions for {scene['name']}")
    if not np.isfinite(gt).all() or not np.isfinite(pred).all():
        raise ValueError("Non-finite pose")
    _, rotation = rmse_rot_geodesic(rotation_matrices(gt), rotation_matrices(pred))
    translation_rms, translation = rmse_trans(gt[:, :3], pred[:, :3])
    row = {"scene": scene["name"], "parts": count, "foreign": foreign}
    for key in ("part_acc", "rmse_r", "rmse_t", "shape_cd"):
        row[key] = float(scene[key])
    row["shape_cd_all"] = float(scene["shape_cd_all"]) if foreign else row["shape_cd"]
    row["geodesic_mean_deg"] = rotation.mean()
    row["translation_rms"] = translation_rms
    return row, rotation, translation


def aggregate(group, records):
    rows, angles, distances = zip(*records)
    angles = np.concatenate(angles)
    distances = np.concatenate(distances)
    result = {"group": group, "scenes": len(rows), "parts": len(angles)}
    for key in ("part_acc", "rmse_r", "rmse_t", "shape_cd", "shape_cd_all"):
        result[key] = np.mean([row[key] for row in rows])
    result.update(
        geodesic_scene_rms_deg=np.sqrt(
            np.mean([r["geodesic_mean_deg"] ** 2 for r in rows])
        ),
        translation_scene_rms=np.sqrt(
            np.mean([r["translation_rms"] ** 2 for r in rows])
        ),
        geodesic_part_rms_deg=np.sqrt(np.mean(angles**2)),
        translation_part_rms=np.sqrt(np.mean(distances**2)),
        geodesic_part_median_deg=np.median(angles),
        translation_part_median=np.median(distances),
    )
    return result


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize(root, output):
    paths = sorted(root.rglob("json_results/**/*.json"))
    if root.name == "json_results":
        paths = sorted(root.rglob("*.json"))
    if not paths:
        raise ValueError(f"No scene predictions under {root}")
    records = [score(json.loads(path.read_text(encoding="utf-8"))) for path in paths]
    rows = [record[0] for record in records]
    if len({row["scene"] for row in rows}) != len(rows):
        raise ValueError("Duplicate scene names. Select a single run.")
    groups = [aggregate("all", records)]
    for low, high in ((2, 5), (6, 20), (21, 50), (51, 100)):
        subset = [r for r in records if low <= r[0]["parts"] <= high]
        if subset:
            groups.append(aggregate(f"{low}-{high}", subset))
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "scenes.csv", rows)
    write_csv(output / "summary.csv", groups)
    print(f"Scored {len(rows)} scenes in {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    summarize(args.run, args.output)
