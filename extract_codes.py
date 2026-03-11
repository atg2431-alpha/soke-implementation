"""
Extract VQ token codes from a trained DeTok tokenizer.

Usage::

    python extract_codes.py \\
        --tokenizer_ckpt checkpoints/tokenizer_best.pt \\
        --data_root data/ \\
        --dataset how2sign \\
        --split train \\
        --mbart_path deps/mbart-h2s-csl-phoenix

For each sample the script saves a ``{sample_id}_codes.npy`` file alongside
the pose file.  This pre-extracted code cache speeds up Stage 2 training by
avoiding repeated tokenizer forward passes.

Output format:
    A structured NumPy array with fields ``right_hand``, ``left_hand``,
    ``upper_body``, each containing a 1-D integer array of token indices.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from collections import Counter

import numpy as np
import torch
from tqdm import tqdm

from models.tokenizer.vq_vae import DecoupledTokenizer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Extract VQ codes from trained tokenizer.")
    parser.add_argument("--tokenizer_ckpt", required=True, help="Path to tokenizer checkpoint.")
    parser.add_argument("--data_root", required=True, help="Root data directory.")
    parser.add_argument("--dataset", required=True, choices=["how2sign", "csl_daily", "phoenix"])
    parser.add_argument("--split", default="train", choices=["train", "val", "test"])
    parser.add_argument("--mbart_path", default="deps/mbart-h2s-csl-phoenix")
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def load_tokenizer(ckpt_path: str) -> DecoupledTokenizer:
    """Load trained DecoupledTokenizer from a checkpoint."""
    ckpt = torch.load(ckpt_path, map_location="cpu")
    cfg = ckpt.get("config", {})
    model = DecoupledTokenizer(
        num_codes=cfg.get("model", {}).get("num_codes", 512),
        latent_dim=cfg.get("model", {}).get("latent_dim", 256),
        hidden_dim=cfg.get("model", {}).get("hidden_dim", 256),
    )
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)

    # Load tokenizer
    tokenizer = load_tokenizer(args.tokenizer_ckpt).to(device)
    print(f"[INFO] Tokenizer loaded from {args.tokenizer_ckpt}")

    # Load annotation list
    data_dir = Path(args.data_root) / args.dataset
    ann_path = data_dir / f"{args.split}.json"
    with open(ann_path, "r", encoding="utf-8") as f:
        annotations = json.load(f)
    print(f"[INFO] {len(annotations)} samples in {ann_path}")

    # Codebook usage counters
    usage: dict[str, Counter] = {
        "right_hand": Counter(),
        "left_hand": Counter(),
        "upper_body": Counter(),
    }
    total_frames = 0
    saved = 0

    with torch.no_grad():
        for ann in tqdm(annotations, desc="Extracting codes"):
            pose_path = data_dir / ann["pose_file"]
            if not pose_path.exists():
                continue

            pose_np = np.load(str(pose_path)).astype(np.float32)  # (T, 153)
            T = pose_np.shape[0]
            pose_t = torch.from_numpy(pose_np).unsqueeze(0).to(device)  # (1, T, 153)

            indices = tokenizer.encode(pose_t)  # {part: (1, T)}

            # Save codes alongside the pose file
            sample_id = pose_path.stem
            codes_path = pose_path.parent / f"{sample_id}_codes.npy"

            codes_dict = {
                part: idx.squeeze(0).cpu().numpy()
                for part, idx in indices.items()
            }
            np.save(str(codes_path), codes_dict)

            # Update stats
            for part, idx in codes_dict.items():
                usage[part].update(idx.tolist())
            total_frames += T
            saved += 1

    # Print statistics
    print(f"\n[INFO] Saved codes for {saved}/{len(annotations)} samples.")
    print(f"[INFO] Total frames processed: {total_frames}")
    print("\n[INFO] Codebook usage statistics:")
    for part, counter in usage.items():
        active_codes = len(counter)
        total_tokens = sum(counter.values())
        print(f"  {part:12s}: {active_codes} active codes / {total_tokens} total tokens")


if __name__ == "__main__":
    main()
