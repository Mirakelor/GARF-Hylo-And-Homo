# Evaluating GARF assemblies

Run the examples from the root of this repository. Use a separate output directory for each checkpoint, split and initialization mode. Model weights and datasets are external inputs.

## Environment

Use a CUDA environment with the dependencies of [GARF](https://github.com/ai4ce/GARF/tree/2d489c0b7b58de8af774aa1657c86c638e4744c2), including PyTorch3D, torch-scatter, spconv, Lightning, Hydra and PEFT. Install builds compatible with your PyTorch and CUDA versions. Mesh packing also uses h5py, trimesh, SciPy and fast-simplification. The evaluation tools import [HyloFrac](https://github.com/Mirakelor/HyloFrac) directly for mesh loading, perturbation settings, erosion, random seeds and pose metrics. Use the pinned revision below because the seed helper is internal. Reporting requires Python 3.10+, NumPy, SciPy, trimesh and the HyloFrac source tree.

```bash
git clone https://github.com/Mirakelor/HyloFrac.git ../HyloFrac
git -C ../HyloFrac checkout --detach 2f4638303ea7f4fe0f6949513d87fce863239f1a
export PYTHONPATH="$(cd ../HyloFrac/src && pwd)${PYTHONPATH:+:$PYTHONPATH}"
```

Apply the evaluation patch once to a dedicated checkout. It adds split selection, weighted loading fixes, feature extractor buffer handling, perturbations and Chamfer distance including distractors. The patch targets the linked GARF revision and its changes to GARF are distributed under [GARF's GPLv3 license](https://github.com/ai4ce/GARF/blob/2d489c0b7b58de8af774aa1657c86c638e4744c2/LICENSE).

```bash
git clone https://github.com/ai4ce/GARF.git ../GARF-eval
export GARF_ROOT="$(cd ../GARF-eval && pwd)"
git -C "$GARF_ROOT" checkout --detach 2d489c0b7b58de8af774aa1657c86c638e4744c2
git -C "$GARF_ROOT" apply --check "$PWD/evaluation/garf.patch"
git -C "$GARF_ROOT" apply "$PWD/evaluation/garf.patch"
```

## Single runs

The examples assume a released GARF checkpoint and optional rank-128 GARF LoRA checkpoints. Use only trusted checkpoints. Loading restores Python objects embedded by Lightning and PEFT. Omit `--adapter` for pretrained GARF. The adapter is independent of the evaluation dataset, so both fine-tuned models can be compared on the same scenes.

```bash
python evaluation/evaluate.py --garf "$GARF_ROOT" --base weights/garf.ckpt \
  --adapter weights/hylo.ckpt --dataset hylo --data data/hylo.hdf5 \
  --split val --one-step --limit 1 --output runs/hylo-smoke

python evaluation/evaluate.py --garf "$GARF_ROOT" --base weights/garf.ckpt \
  --adapter weights/homo.ckpt --dataset homo --data data/skull.hdf5 \
  --split test --one-step --output runs/homo-test

python evaluation/evaluate.py --garf "$GARF_ROOT" --base weights/garf.ckpt \
  --dataset bone --data data/bone.hdf5 --output runs/bone-base
```

Remove `--limit 1` for a full split. Standard initialization is the default. The `--one-step` flag changes initialization and retains the 20 integration steps. Use `--steps`, `--batch-size`, `--workers` and `--seed` to control execution. Defaults are one scene per batch and zero loader workers. Keep batch size and seed fixed across comparisons.

| Dataset | HDF5 category | Default split | Native part cap | Seed |
| --- | --- | --- | ---: | ---: |
| hylo | everyday | val | 100 | 1116 |
| homo | artifact | test | 100 | 42 |
| bone | pig_bone | val | 4 | 42 |

All three inputs follow the GARF Breaking Bad HDF5 schema. Each split lists scene paths under `data_split/<category>/<split>`. Skull and pig bone examples require prepared files.

## HyloFrac preparation and robustness

Skip packing if you already have a GARF HDF5 file. The raw root contains split, specimen and variant directories. Each variant contains fragment OBJ files in `fragments/`, `metadata.json` and `gt/adjacency.json`. Check the packing log for skipped scenes. Build the manifest from the same split directories used for packing. Donors come from other specimens of the same anatomical part within the split.

```bash
python evaluation/pack_hylo.py --root data/HyloFrac --splits val test --out data/hylo.hdf5
python evaluation/build_manifest.py --root data/HyloFrac --out data/foreign.json
python evaluation/sweep.py --garf "$GARF_ROOT" --base weights/garf.ckpt \
  --adapter weights/hylo.ckpt --data data/hylo.hdf5 --split val \
  --manifest data/foreign.json --one-step --output runs/hylo-robustness
```

The sweep runs a clean baseline and three levels each of missing fragments (10%, 20%, 30%), erosion (0.02, 0.05, 0.10) and foreign fragments (1, 2, 3). Each delta in `comparison.csv` is the condition value minus the clean value. To run one condition with `evaluate.py`, add e.g. `--condition missing-2` or `--condition foreign-1 --manifest data/foreign.json`.

## Reports

Each run writes Lightning logs, scene JSON, `scenes.csv` and `summary.csv`. Regenerate reports from one existing run or test the reductions on CPU with the following commands.

```bash
python evaluation/report.py runs/homo-test/eval/version_0 runs/recomputed
python evaluation/test_report.py
```

The summary includes all scenes and nonempty bins by remaining native part count. It averages GARF part accuracy at 0.01, Euler rotation RMSE in degrees, translation RMSE and shape Chamfer distance across scenes. Only `shape_cd_all` includes predicted foreign fragments. Extra pose metrics use the final prediction and exclude appended distractors.

- `geodesic_scene_rms_deg` takes the RMS of the scene means of geodesic angles computed from rotation matrices.
- `translation_scene_rms` takes the RMS of per-scene RMS Euclidean translation errors in normalized coordinates.
- Part RMS and median columns pool individual fragments, giving larger assemblies more weight.
