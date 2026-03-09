"""
Build a sign dictionary from word-level sign video clips.

The sign dictionary maps each word to per-body-part token sequences extracted
by the trained DeTok tokenizer.  This dictionary is used during SOKE training
and inference for retrieval-enhanced generation (Section 3.3 of the paper).

Usage::

    python scripts/prepare_dict.py \\
        --video_dir data/word_clips/ \\
        --tokenizer_ckpt checkpoints/tokenizer_best.pt \\
        --output data/sign_dict.pkl

Expected ``video_dir`` layout::

    video_dir/
        hello/         ← one subdirectory per word
            clip_001.npy    ← SMPL-X pose (T, 153)
            clip_002.npy
        goodbye/
            ...

The script encodes each clip with DeTok and saves the resulting token
sequences to ``output`` as a pickle file.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Allow running from the repo root without installing the package
sys.path.insert(0, str(Path(__file__).parent.parent))

import torch

from models.tokenizer.vq_vae import DecoupledTokenizer
from utils.retrieval import build_sign_dictionary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build a sign dictionary for retrieval-enhanced SOKE generation."
    )
    parser.add_argument(
        "--video_dir",
        required=True,
        help="Path to directory containing word-level SMPL-X pose clips.",
    )
    parser.add_argument(
        "--tokenizer_ckpt",
        required=True,
        help="Path to trained DeTok tokenizer checkpoint.",
    )
    parser.add_argument(
        "--output",
        default="data/sign_dict.pkl",
        help="Output path for the sign dictionary pickle file.",
    )
    parser.add_argument(
        "--device",
        default="cuda" if torch.cuda.is_available() else "cpu",
    )
    return parser.parse_args()


def load_tokenizer(ckpt_path: str, device: torch.device) -> DecoupledTokenizer:
    """Load trained DecoupledTokenizer and move to device."""
    ckpt = torch.load(ckpt_path, map_location="cpu")
    cfg = ckpt.get("config", {}).get("model", {})
    model = DecoupledTokenizer(
        num_codes=cfg.get("num_codes", 512),
        latent_dim=cfg.get("latent_dim", 256),
        hidden_dim=cfg.get("hidden_dim", 256),
    )
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model.to(device)


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)
    print(f"[INFO] Device: {device}")

    tokenizer = load_tokenizer(args.tokenizer_ckpt, device)
    print(f"[INFO] Tokenizer loaded from {args.tokenizer_ckpt}")

    build_sign_dictionary(
        video_dir=args.video_dir,
        tokenizer_model=tokenizer,
        output_path=args.output,
    )


if __name__ == "__main__":
    main()
