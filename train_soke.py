"""
Stage 2: Train the SOKE Generator.

Usage::

    python train_soke.py
    python train_soke.py --resume checkpoints/soke_last.pt
    python train_soke.py training.epochs=30 model.num_decoder_layers=4

The script:
1. Loads ``configs/soke.yaml`` via OmegaConf (CLI overrides supported).
2. Loads and **freezes** the trained DeTok tokenizer.
3. Trains the :class:`SOKEModel` on all configured sign language datasets.
4. Saves the best checkpoint.

Paper: Section 3.2–3.3 — Multi-Head Sign Decoder and retrieval augmentation.
"""

from __future__ import annotations

import argparse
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
from models.generator.soke import SignDictionary, SOKEModel
from models.tokenizer.vq_vae import DecoupledTokenizer


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def load_tokenizer(cfg) -> DecoupledTokenizer:
    """Load trained tokenizer from checkpoint and freeze all parameters."""
    tokenizer = DecoupledTokenizer(
        num_codes=cfg.model.num_codes,
        latent_dim=256,
        hidden_dim=256,
        commitment_cost=0.25,
    )
    ckpt_path = cfg.training.tokenizer_ckpt
    ckpt = torch.load(ckpt_path, map_location="cpu")
    tokenizer.load_state_dict(ckpt["model_state"])
    # Freeze: no gradients, eval mode
    tokenizer.eval()
    for p in tokenizer.parameters():
        p.requires_grad_(False)
    print(f"[INFO] Tokenizer loaded from {ckpt_path} (frozen)")
    return tokenizer


def build_datasets(cfg):
    """Build joint multi-lingual train and val datasets."""
    train_datasets, val_datasets = [], []
    for dataset_name in cfg.training.datasets:
        for split, container in [("train", train_datasets), ("val", val_datasets)]:
            try:
                ds = SignLanguageDataset(
                    data_root=cfg.data.data_root,
                    dataset=dataset_name,
                    split=split,
                    mbart_path=cfg.model.mbart_path,
                    max_pose_len=cfg.data.max_pose_len,
                    max_text_len=cfg.data.max_text_len,
                )
                container.append(ds)
            except FileNotFoundError as exc:
                print(f"[WARN] Dataset not found, skipping: {exc}")

    train_ds = ConcatDataset(train_datasets) if train_datasets else None
    val_ds = ConcatDataset(val_datasets) if val_datasets else None
    return train_ds, val_ds


# ---------------------------------------------------------------------------
# Training / validation epoch
# ---------------------------------------------------------------------------


def run_epoch(
    soke: SOKEModel,
    tokenizer: DecoupledTokenizer,
    loader: DataLoader,
    optimizer=None,
    grad_clip: float = 1.0,
    device: torch.device = torch.device("cpu"),
    is_train: bool = True,
) -> dict:
    """Run one training or validation epoch."""
    soke.train(is_train)
    total_loss = 0.0
    n_batches = 0

    ctx = torch.enable_grad() if is_train else torch.no_grad()
    with ctx:
        for batch in tqdm(loader, desc="train" if is_train else "val", leave=False):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            smplx_pose = batch["smplx_pose"].to(device)

            # Extract discrete tokens from frozen tokenizer
            with torch.no_grad():
                indices = tokenizer.encode(smplx_pose)

            rh_ids = indices["right_hand"]  # (B, T)
            lh_ids = indices["left_hand"]
            ub_ids = indices["upper_body"]

            # Encode text through mBart
            enc_hidden = soke.encode_text(input_ids, attention_mask)

            # Encoder padding mask: True = padding
            enc_key_padding = (attention_mask == 0)

            # Compute SOKE loss
            loss = soke.compute_loss(
                rh_ids, lh_ids, ub_ids,
                enc_hidden=enc_hidden,
                enc_mask=enc_key_padding,
            )

            if is_train:
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(soke.parameters(), grad_clip)
                optimizer.step()

            total_loss += loss.item()
            n_batches += 1

    n = max(n_batches, 1)
    return {"loss": total_loss / n}


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def parse_args():
    """Parse --resume flag; all other overrides go through OmegaConf CLI."""
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--resume", type=str, default=None, help="Path to resume checkpoint.")
    known, remaining = parser.parse_known_args()
    return known, remaining


def main() -> None:
    args, remaining_argv = parse_args()

    base_cfg = OmegaConf.load("configs/soke.yaml")
    cli_cfg = OmegaConf.from_cli(remaining_argv)
    cfg = OmegaConf.merge(base_cfg, cli_cfg)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Device: {device}")
    print(OmegaConf.to_yaml(cfg))

    # Load frozen tokenizer
    tokenizer = load_tokenizer(cfg).to(device)

    # Optional sign dictionary for retrieval
    sign_dict = None
    if cfg.retrieval.use_retrieval and cfg.retrieval.sign_dict_path:
        sign_dict = SignDictionary().load(cfg.retrieval.sign_dict_path)
        print(f"[INFO] Sign dictionary loaded ({len(sign_dict)} entries)")

    # Build SOKE model
    soke = SOKEModel(
        mbart_path=cfg.model.mbart_path,
        num_codes=cfg.model.num_codes,
        hidden_dim=cfg.model.hidden_dim,
        num_decoder_layers=cfg.model.num_decoder_layers,
        num_heads=cfg.model.num_heads,
        dropout=cfg.model.dropout,
        sign_dict=sign_dict,
    ).to(device)

    # Optimiser + scheduler
    optimizer = AdamW(
        filter(lambda p: p.requires_grad, soke.parameters()),
        lr=cfg.training.lr,
        weight_decay=cfg.training.weight_decay,
    )
    scheduler = CosineAnnealingLR(optimizer, T_max=cfg.training.epochs)

    start_epoch = 1
    best_val_loss = float("inf")

    # Resume from checkpoint
    if args.resume:
        resume_ckpt = torch.load(args.resume, map_location=device)
        soke.load_state_dict(resume_ckpt["model_state"])
        optimizer.load_state_dict(resume_ckpt["optimizer_state"])
        start_epoch = resume_ckpt.get("epoch", 0) + 1
        best_val_loss = resume_ckpt.get("val_loss", float("inf"))
        print(f"[INFO] Resumed from epoch {start_epoch - 1} (val_loss={best_val_loss:.4f})")

    # Datasets
    train_ds, val_ds = build_datasets(cfg)
    if train_ds is None:
        print("[ERROR] No training data found.")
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

    # WandB
    if cfg.logging.use_wandb:
        import wandb
        wandb.init(project=cfg.logging.project, config=OmegaConf.to_container(cfg))

    save_dir = Path(cfg.logging.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    for epoch in range(start_epoch, cfg.training.epochs + 1):
        train_metrics = run_epoch(
            soke, tokenizer, train_loader, optimizer,
            grad_clip=cfg.training.grad_clip, device=device, is_train=True,
        )
        scheduler.step()

        val_metrics = {}
        if val_loader is not None:
            val_metrics = run_epoch(
                soke, tokenizer, val_loader,
                device=device, is_train=False,
            )

        print(
            f"Epoch {epoch:3d}/{cfg.training.epochs} | "
            f"train_loss={train_metrics['loss']:.4f}"
            + (f"  | val_loss={val_metrics['loss']:.4f}" if val_metrics else "")
        )

        if cfg.logging.use_wandb:
            import wandb
            wandb.log({"epoch": epoch, **train_metrics, **{f"val_{k}": v for k, v in val_metrics.items()}})

        # Save last checkpoint
        ckpt = {
            "epoch": epoch,
            "model_state": soke.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "val_loss": val_metrics.get("loss", train_metrics["loss"]),
            "config": OmegaConf.to_container(cfg),
        }
        torch.save(ckpt, save_dir / "soke_last.pt")

        val_loss = val_metrics.get("loss", train_metrics["loss"])
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(ckpt, save_dir / "soke_best.pt")
            print(f"  → Saved best checkpoint (val_loss={val_loss:.4f})")


if __name__ == "__main__":
    main()
