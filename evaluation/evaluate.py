"""Run a GARF checkpoint on one split and one perturbation condition."""

import argparse
import sys
from pathlib import Path

import hydra
import lightning as L
import torch
from lightning.pytorch.loggers import CSVLogger
from omegaconf import OmegaConf

from report import summarize

# Category, maximum native parts, default split and sampling seed.
DATASETS = {
    "hylo": ("everyday", 100, "val", 1116),
    "homo": ("artifact", 100, "test", 42),
    "bone": ("pig_bone", 4, "val", 42),
}
CONDITIONS = {
    "clean": {},
    **{f"missing-{i}": {"missing_frac": x} for i, x in enumerate((0.1, 0.2, 0.3), 1)},
    **{
        f"erosion-{i}": {"erosion_depth": x} for i, x in enumerate((0.02, 0.05, 0.1), 1)
    },
    **{f"foreign-{i}": {"foreign_count": i} for i in range(1, 4)},
}


def load_weights(model, base, adapter):
    checkpoint = torch.load(base, map_location="cpu", weights_only=False)
    state = checkpoint.get("state_dict", checkpoint)
    model.load_state_dict(state, strict=True)
    if adapter is None:
        return

    checkpoint = torch.load(adapter, map_location="cpu", weights_only=False)
    config = checkpoint["lora_config"]
    if not isinstance(config, dict):
        config = vars(config)
    scale = config["lora_alpha"] / config["r"]
    weights = model.denoiser.state_dict()
    pairs = {}
    for name, value in checkpoint["state_dict"].items():
        name = name.removeprefix("base_model.model.")
        if ".lora_A." in name or ".lora_B." in name:
            stem, suffix = name.rsplit(".lora_", 1)
            pairs.setdefault(stem, {})[suffix.split(".")[0]] = value
        else:
            if name not in weights:
                raise KeyError(f"Unknown denoiser parameter: {name}")
            weights[name] = value
    if not pairs:
        raise ValueError("The adapter contains no LoRA matrices.")
    for stem, pair in pairs.items():
        key = f"{stem}.weight"
        delta = pair["B"].float() @ pair["A"].float()
        weights[key] = weights[key].float() + scale * delta
    model.denoiser.load_state_dict(weights)
    if "feature_extractor_state_dict" in checkpoint:
        model.feature_extractor.load_state_dict(
            checkpoint["feature_extractor_state_dict"]
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("garf", "data", "base", "adapter", "output", "manifest"):
        parser.add_argument(
            f"--{name}", type=Path, required=name not in ("adapter", "manifest")
        )
    parser.add_argument("--dataset", choices=DATASETS, required=True)
    parser.add_argument("--condition", choices=CONDITIONS, default="clean")
    parser.add_argument("--split", choices=("val", "test"))
    parser.add_argument(
        "--one-step", action="store_true", help="Enable one-step initialization"
    )
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--limit", type=int, help="Maximum number of test batches")
    args = parser.parse_args()
    if args.condition != "clean" and args.dataset != "hylo":
        parser.error("Perturbations require HyloFrac.")
    if args.condition.startswith("foreign") and not args.manifest:
        parser.error("Foreign fragments require --manifest.")
    if (
        min(args.steps, args.batch_size) < 1
        or args.workers < 0
        or (args.limit is not None and args.limit < 1)
    ):
        parser.error("Invalid batch size, worker count, step count or batch limit.")
    if args.output.exists() and any(args.output.iterdir()):
        parser.error("Choose an empty output directory for each run.")

    category, cap, split, seed = DATASETS[args.dataset]
    seed = args.seed if args.seed is not None else seed
    L.seed_everything(seed, workers=True)
    sys.path.insert(0, str(args.garf.resolve()))
    OmegaConf.register_new_resolver("getIndex", lambda items, idx: items[idx])
    overrides = ["experiment=finetune"]
    if args.condition != "clean":
        overrides.append("data=breaking_bad_t3")
    with hydra.initialize_config_dir(
        version_base="1.3", config_dir=str(args.garf.resolve() / "configs")
    ):
        cfg = hydra.compose(config_name="eval", overrides=overrides)
    cfg.ckpt_path = str(args.base)
    params = dict(CONDITIONS[args.condition])
    if "foreign_count" in params:
        params["foreign_manifest"] = str(args.manifest.resolve())
        cap += 3
    data = hydra.utils.instantiate(
        cfg.data,
        data_root=str(args.data.resolve()),
        categories=[category],
        test_split=args.split or split,
        max_parts=cap,
        batch_size=args.batch_size,
        num_workers=args.workers,
        random_anchor=False,
        multi_ref=False,
        num_removal=0,
        num_redundancy=0,
        **params,
    )
    inference = cfg.model.inference_config
    inference.one_step_init = args.one_step
    inference.num_inference_steps = args.steps
    inference.max_iters = 1
    inference.anchor_free = False
    inference.write_to_json = True
    OmegaConf.update(inference, "save_assembly", False, force_add=True)
    model = hydra.utils.instantiate(cfg.model)
    load_weights(model, args.base, args.adapter)
    logger = CSVLogger(str(args.output.resolve()), name="eval", version=0)
    trainer = L.Trainer(
        accelerator="gpu",
        devices=1,
        precision="16-mixed",
        logger=logger,
        enable_checkpointing=False,
        limit_test_batches=args.limit or 1.0,
    )
    trainer.test(model, datamodule=data)
    summarize(Path(logger.log_dir), args.output)


if __name__ == "__main__":
    main()
