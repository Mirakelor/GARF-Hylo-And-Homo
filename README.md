# GARF-Hylo and GARF-Homo

This repository contains the shared LoRA fine-tuning loop and training configurations for GARF-Hylo and GARF-Homo. GARF-Hylo uses HyloFrac. GARF-Homo uses the skull-fragment dataset.

| Configuration | Batch size | Gradient accumulation | Seed |
| --- | ---: | ---: | ---: |
| `configs/hylo.yaml` | 16 | 4 | 20261001 |
| `configs/homo.yaml` | 1 | 1 | 20261130 |

Both configurations use 100 epochs, a maximum of 100 parts per scene, and FP16 mixed precision on GPU. Fine-tuning uses the GARF denoiser with LoRA rank 128, alpha 256, and dropout 0.1. The pose heads and shape embedding are also trainable. The optimizer is AdamW with a learning rate of 2e-4.

## Training objective

GARF samples one flow time per scene and perturbs fragment poses using Gaussian translation noise and random rotations. The reference pose stays fixed, with zero target velocity. The loss is the mean squared error between predicted and target six-dimensional velocities over valid fragments.

## Data interface

`train.py` depends on the GARF model implementation, model configuration, and a base checkpoint. Dataset loading and preprocessing are supplied through a loader factory. The factory accepts `dataset_path` as a positional argument and `batch_size`, `max_parts`, and `num_workers` as keyword arguments, and returns a training data loader.

| Batch field | Shape | Meaning |
| --- | --- | --- |
| `pointclouds` | `[B, N, 3]` | Fragment-local points, concatenated in part order |
| `pointclouds_normals` | `[B, N, 3]` | Corresponding fragment-local normals |
| `points_per_part` | `[B, P]` | Points per fragment, with zero for padding |
| `translations` | `[B, P, 3]` | Ground-truth translations |
| `quaternions` | `[B, P, 4]` | Ground-truth rotations in WXYZ order |
| `scale` | `[B, P, 1]` | Per-fragment scale |
| `ref_part` | `[B, P]` | Boolean reference-fragment mask |

The configurations use a single reference fragment and 5,000 sampled points per scene. Preserve any additional batch fields required by the GARF encoder.

## Evaluation

The [evaluation guide](evaluation/README.md) covers pretrained GARF and LoRA inference on HyloFrac, skull fragments and real pig bone. It includes HDF5 preparation for HyloFrac, robustness sweeps and a CPU-only report generator for saved predictions.
