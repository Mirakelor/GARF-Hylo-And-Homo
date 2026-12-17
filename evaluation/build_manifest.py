"""Map HyloFrac donor selections to GARF HDF5 scene and piece identifiers."""

import argparse
import json
import re
from pathlib import Path
from tempfile import TemporaryDirectory

from hylofrac.eval.evaluate import FOREIGN_COUNTS
from hylofrac.eval.loader import _scene_seed, select_foreign_fragments


def index_split(root, split, index):
    """Expose nested variants as a flat, names-only index for the HyloFrac selector."""
    scenes = {}
    pieces = {}
    for folder in sorted((root / split).glob("*/v*/fragments")):
        specimen, variant = folder.parts[-3:-1]
        if not re.fullmatch(r"\d{6,9}", specimen):
            continue
        scene_id = f"{specimen}_{variant}"
        metadata = json.loads((folder.parent / "metadata.json").read_text())
        part = metadata["part"].lower()
        scenes[scene_id] = part
        target = index / split / specimen
        names = target / "fragments"
        names.mkdir(parents=True, exist_ok=True)
        meta = target / "metadata.json"
        if meta.exists() and json.loads(meta.read_text())["part"] != part:
            raise ValueError(f"Inconsistent anatomy across variants of {specimen}")
        meta.write_text(json.dumps({"part": part}))
        for obj in sorted(folder.glob("frag_*.obj")):
            entry = names / f"frag_{variant}_{obj.name}"
            entry.touch()
            pieces[str(entry)] = {
                "source_scene": f"hylofrac/{split}/{scene_id}",
                "piece": obj.stem,
            }
    if not scenes:
        raise ValueError(f"No scenes found in {root / split}")
    return scenes, pieces


def build(root, split, offset):
    manifest = {}
    with TemporaryDirectory() as directory:
        scenes, pieces = index_split(root, split, Path(directory))
        for scene_id, part in scenes.items():
            entry = {}
            for count in FOREIGN_COUNTS.values():
                selected = select_foreign_fragments(
                    directory,
                    split,
                    part,
                    scene_id,
                    count,
                    _scene_seed(f"{scene_id}|foreign", offset),
                )
                if len(selected) != count:
                    raise ValueError(f"{scene_id} needs {count} eligible donors")
                entry[str(count)] = [pieces[path] for path, _ in selected]
            manifest[scene_id] = entry
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--splits", nargs="+", choices=("val", "test"), default=["val", "test"]
    )
    parser.add_argument("--seed-offset", type=int, default=0)
    args = parser.parse_args()
    manifest = {}
    for split in args.splits:
        entries = build(args.root, split, args.seed_offset)
        if manifest.keys() & entries.keys():
            parser.error("Scene identifiers must be unique across splits.")
        manifest.update(entries)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(manifest, indent=2, sort_keys=True))
    print(f"Indexed {len(manifest)} scenes in {args.out}")


if __name__ == "__main__":
    main()
