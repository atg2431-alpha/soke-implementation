"""
Stage 1: Train the Decoupled Tokenizer (DeTok).

Usage::

    python train_tokenizer.py
    python train_tokenizer.py training.epochs=50 training.batch_size=16

The script:
1. Loads the YAML config (``configs/tokenizer.yaml``) via OmegaConf.
2. Builds a :class:`DecoupledTokenizer`.
3. Creates a :class:`TokenizerLoss`.
4. Trains on all configured sign language datasets jointly.
5. Saves the best checkpoint to ``<save_dir>/tokenizer_best.pt``.

Paper: Section 3.1 — Training the Decoupled Tokenizer.
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn as nn
from omegaconf import OmegaConf
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import ConcatDataset, DataLoader
from tqdm import tqdm

from data.sign_dataset import SignLanguageDataset
from losses.vq_loss import TokenizerLoss
from models.tokenizer.vq_vae import DecoupledTokenizer


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def build_datasets(cfg) -> tuple:
    """Build train and val datasets from config, combining multiple sign languages."""
    train_datasets = []
    val_datasets = []
    for dataset_name in cfg.training.datasets:
        for split, container in [("train", train_datasets), ("val", val_datasets)]:
            try:
                ds = SignLanguageDataset(
                    data_root=cfg.data.data_root,
                    dataset=dataset_name,
                    split=split,
                    mbart_path=cfg.data.mbart_path,
                    max_pose_len=cfg.training.max_pose_len,
                    normalize=cfg.data.normalize,
                )
                container.append(ds)
            except FileNotFoundError as exc:
                print(f"[WARN] Dataset not found, skipping: {exc}")

    train_ds = ConcatDataset(train_datasets) if train_datasets else None
    val_ds = ConcatDataset(val_datasets) if val_datasets else None
    return train_ds, val_ds


def run_epoch(
    model: DecoupledTokenizer,
    loader: DataLoader,
    criterion: TokenizerLoss,
    optimizer=None,
    device: torch.device = torch.device("cpu"),
    is_train: bool = True,
) -> dict:
    """Run one epoch of training or validation."""
    model.train(is_train)
    total_loss = 0.0
    total_recon = 0.0
    total_vq = 0.0
    n_batches = 0

    ctx = torch.enable_grad() if is_train else torch.no_grad()
    with ctx:
        for batch in tqdm(loader, desc="train" if is_train else "val", leave=False):
            smplx_pose = batch["smplx_pose"].to(device)  # (B, T, 153)

            # Forward
            recons_dict, total_vq_loss, _ = model(smplx_pose)

            # Build target dict (ground-truth per-part poses)
            targets_dict = model.split_pose(smplx_pose)

            loss, loss_detail = criterion(recons_dict, targets_dict, total_vq_loss)

            if is_train:
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), cfg_global.training.grad_clip)
                optimizer.step()

            total_loss += loss.item()
            total_recon += loss_detail["total_recon"].item()
            total_vq += loss_detail["total_vq"].item()
            n_batches += 1

    n = max(n_batches, 1)
    return {
        "loss": total_loss / n,
        "recon_loss": total_recon / n,
        "vq_loss": total_vq / n,
    }


# ---------------------------------------------------------------------------
# Main training loop
# ---------------------------------------------------------------------------

cfg_global = None  # set in main() for access inside run_epoch


def main() -> None:
    global cfg_global

    # Load config — CLI overrides are merged automatically by OmegaConf
    base_cfg = OmegaConf.load("configs/tokenizer.yaml")
    cli_cfg = OmegaConf.from_cli(sys.argv[1:])
    cfg = OmegaConf.merge(base_cfg, cli_cfg)
    cfg_global = cfg  # make available to run_epoch

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Device: {device}")
    print(OmegaConf.to_yaml(cfg))

    # Model
    model = DecoupledTokenizer(
        num_codes=cfg.model.num_codes,
        latent_dim=cfg.model.latent_dim,
        hidden_dim=cfg.model.hidden_dim,
        commitment_cost=cfg.model.commitment_cost,
    ).to(device)

    # Loss, optimiser, scheduler
    criterion = TokenizerLoss()
    optimizer = AdamW(
        model.parameters(),
        lr=cfg.training.lr,
        weight_decay=cfg.training.weight_decay,
    )
    scheduler = CosineAnnealingLR(optimizer, T_max=cfg.training.epochs)

    # Datasets
    train_ds, val_ds = build_datasets(cfg)
    if train_ds is None:
        print("[ERROR] No training data found. Check data_root and dataset paths.")
        return

    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.training.batch_size,
        shuffle=True,
        num_workers=4,
        pin_memory=True,
    )
    val_loader = (
        DataLoader(val_ds, batch_size=cfg.training.batch_size, num_workers=4)
        if val_ds is not None
        else None
    )

    # Optional WandB logging
    if cfg.logging.use_wandb:
        import wandb
        wandb.init(project=cfg.logging.project, config=OmegaConf.to_container(cfg))

    save_dir = Path(cfg.logging.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    best_val_loss = float("inf")

    for epoch in range(1, cfg.training.epochs + 1):
        train_metrics = run_epoch(model, train_loader, criterion, optimizer, device, is_train=True)
        scheduler.step()

        val_metrics = {}
        if val_loader is not None:
            val_metrics = run_epoch(model, val_loader, criterion, device=device, is_train=False)

        # Pretty-print summary
        print(
            f"Epoch {epoch:3d}/{cfg.training.epochs} | "
            f"train_loss={train_metrics['loss']:.4f}  "
            f"recon={train_metrics['recon_loss']:.4f}  "
            f"vq={train_metrics['vq_loss']:.4f}"
            + (
                f"  | val_loss={val_metrics['loss']:.4f}"
                if val_metrics
                else ""
            )
        )

        if cfg.logging.use_wandb:
            import wandb
            wandb.log({"epoch": epoch, **train_metrics, **{f"val_{k}": v for k, v in val_metrics.items()}})

        # Save best checkpoint
        val_loss = val_metrics.get("loss", train_metrics["loss"])
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            ckpt = {
                "epoch": epoch,
                "model_state": model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "val_loss": val_loss,
                "config": OmegaConf.to_container(cfg),
            }
            torch.save(ckpt, save_dir / "tokenizer_best.pt")
            print(f"  → Saved best checkpoint (val_loss={val_loss:.4f})")


if __name__ == "__main__":
    main()
