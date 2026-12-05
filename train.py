import argparse
from importlib import import_module
from pathlib import Path

import hydra
import lightning as L
import torch
from lightning.pytorch.callbacks import ModelCheckpoint
from lightning.pytorch.loggers import CSVLogger
from omegaconf import OmegaConf
from torch.nn import functional as F


class FineTuneTask(L.LightningModule):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def training_step(self, batch, batch_idx):
        prediction = self.model(batch)
        loss = F.mse_loss(prediction["model_pred"], prediction["target"])
        self.log("train/velocity_mse", loss, batch_size=batch["points_per_part"].size(0))
        return loss

    def configure_optimizers(self):
        return self.model.configure_optimizers()

    def on_save_checkpoint(self, checkpoint):
        self.model.on_save_checkpoint(checkpoint)


def build_model(garf_configs, base_checkpoint):
    OmegaConf.register_new_resolver("getIndex", lambda values, index: values[index])
    with hydra.initialize_config_dir(version_base="1.3", config_dir=str(garf_configs)):
        cfg = hydra.compose(config_name="train", overrides=["experiment=finetune"])

    model = hydra.utils.instantiate(cfg.model)
    checkpoint = torch.load(base_checkpoint, map_location="cpu", weights_only=False)
    model.load_state_dict(checkpoint["state_dict"])
    model.enable_lora()
    return model


def load_factory(reference):
    module, separator, name = reference.partition(":")
    if not separator or not module or not name:
        raise ValueError("Expected a loader factory in module:function format.")
    return getattr(import_module(module), name)


def main():
    parser = argparse.ArgumentParser(description="Single-device LoRA fine-tuning for GARF-Hylo and GARF-Homo.")
    parser.add_argument("recipe", type=Path)
    parser.add_argument("--garf-configs", required=True, type=Path)
    parser.add_argument("--loader-factory", required=True, metavar="MODULE:FUNCTION")
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--base-checkpoint", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--accelerator", choices=("gpu", "cpu"), default="gpu")
    parser.add_argument("--max-steps", type=int, default=-1)
    args = parser.parse_args()

    recipe = OmegaConf.load(args.recipe)
    L.seed_everything(recipe.seed, workers=True)
    model = build_model(args.garf_configs.resolve(), args.base_checkpoint)
    make_loader = load_factory(args.loader_factory)
    train_loader = make_loader(
        args.dataset,
        batch_size=recipe.batch_size,
        max_parts=recipe.max_parts,
        num_workers=recipe.workers,
    )

    trainer = L.Trainer(
        accelerator=args.accelerator,
        devices=1,
        precision="16-mixed" if args.accelerator == "gpu" else "32-true",
        max_epochs=recipe.epochs,
        max_steps=args.max_steps,
        accumulate_grad_batches=recipe.accumulate_grad_batches,
        limit_val_batches=0,
        log_every_n_steps=1,
        logger=CSVLogger(args.output, name="logs"),
        callbacks=[ModelCheckpoint(
            dirpath=args.output / "checkpoints", save_last=True, save_top_k=0,
        )],
    )
    trainer.fit(FineTuneTask(model), train_dataloaders=train_loader)


if __name__ == "__main__":
    main()
