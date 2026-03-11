"""
Inference: Text → 3D Sign Pose Generation.

Usage::

    python inference.py \\
        --text "Hello, how are you?" \\
        --lang en \\
        --tokenizer_ckpt checkpoints/tokenizer_best.pt \\
        --soke_ckpt checkpoints/soke_best.pt \\
        --mbart_path deps/mbart-h2s-csl-phoenix \\
        --output output/generated.npy

Optional retrieval augmentation::

    python inference.py ... --use_retrieval --sign_dict_path data/sign_dict.pkl

The output is a NumPy array of shape ``(T, 153)`` containing the generated
SMPL-X pose sequence.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from transformers import MBartTokenizer

from models.generator.soke import SignDictionary, SOKEModel
from models.tokenizer.vq_vae import DecoupledTokenizer

# Language code mapping
LANG_MAP = {
    "en": "en_XX",
    "zh": "zh_CN",
    "de": "de_DE",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="SOKE inference: text → sign pose sequence")
    parser.add_argument("--text", required=True, help="Input text to translate to sign language.")
    parser.add_argument("--lang", default="en", choices=["en", "zh", "de"], help="Source language.")
    parser.add_argument("--tokenizer_ckpt", required=True, help="Path to DeTok tokenizer checkpoint.")
    parser.add_argument("--soke_ckpt", required=True, help="Path to SOKE generator checkpoint.")
    parser.add_argument("--mbart_path", default="deps/mbart-h2s-csl-phoenix")
    parser.add_argument("--output", default="output/generated.npy", help="Output .npy file path.")
    parser.add_argument("--max_len", type=int, default=200, help="Max generated sequence length.")
    parser.add_argument("--use_retrieval", action="store_true", help="Enable retrieval augmentation.")
    parser.add_argument("--sign_dict_path", default=None, help="Path to sign_dict.pkl.")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def load_tokenizer(ckpt_path: str) -> DecoupledTokenizer:
    """Load trained DecoupledTokenizer."""
    ckpt = torch.load(ckpt_path, map_location="cpu")
    cfg = ckpt.get("config", {})
    model_cfg = cfg.get("model", {})
    model = DecoupledTokenizer(
        num_codes=model_cfg.get("num_codes", 512),
        latent_dim=model_cfg.get("latent_dim", 256),
        hidden_dim=model_cfg.get("hidden_dim", 256),
    )
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model


def load_soke(ckpt_path: str, mbart_path: str, sign_dict=None) -> SOKEModel:
    """Load trained SOKEModel."""
    ckpt = torch.load(ckpt_path, map_location="cpu")
    cfg = ckpt.get("config", {})
    model_cfg = cfg.get("model", {})
    model = SOKEModel(
        mbart_path=mbart_path,
        num_codes=model_cfg.get("num_codes", 512),
        hidden_dim=model_cfg.get("hidden_dim", 1024),
        num_decoder_layers=model_cfg.get("num_decoder_layers", 6),
        num_heads=model_cfg.get("num_heads", 8),
        sign_dict=sign_dict,
    )
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)

    print(f"[INFO] Input text : {args.text}")
    print(f"[INFO] Language   : {args.lang}")
    print(f"[INFO] Device     : {device}")

    # Optional sign dictionary
    sign_dict = None
    if args.use_retrieval and args.sign_dict_path:
        sign_dict = SignDictionary().load(args.sign_dict_path)
        print(f"[INFO] Sign dictionary loaded ({len(sign_dict)} entries)")

    # Load models
    tokenizer = load_tokenizer(args.tokenizer_ckpt).to(device)
    soke = load_soke(args.soke_ckpt, args.mbart_path, sign_dict=sign_dict).to(device)

    # Tokenise input text
    mbart_tokenizer = MBartTokenizer.from_pretrained(
        args.mbart_path,
        src_lang=LANG_MAP[args.lang],
    )
    inputs = mbart_tokenizer(
        args.text,
        return_tensors="pt",
        max_length=64,
        truncation=True,
    )
    input_ids = inputs["input_ids"].to(device)
    attention_mask = inputs["attention_mask"].to(device)

    # Retrieval words (simple whitespace tokenisation)
    words = args.text.split() if args.use_retrieval else None

    # Generate sign tokens
    with torch.no_grad():
        token_dict = soke.generate(
            input_ids,
            attention_mask,
            words=words,
            max_len=args.max_len,
        )

    # Decode tokens to SMPL-X poses
    # decode() expects {part: (B, T)} with B=1
    with torch.no_grad():
        batched = {part: idx.unsqueeze(0) for part, idx in token_dict.items()}
        recons_dict = tokenizer.decode(batched)

    # Merge per-part poses back into full 153-dim pose
    T = token_dict["right_hand"].shape[0]
    from utils.pose_utils import _RIGHT_HAND_IDX, _LEFT_HAND_IDX, _UPPER_BODY_IDX
    merged_pose = torch.zeros(1, T, 153, device=device)
    ub_idx = torch.tensor(_UPPER_BODY_IDX, device=device)
    rh_idx = torch.tensor(_RIGHT_HAND_IDX, device=device)
    lh_idx = torch.tensor(_LEFT_HAND_IDX, device=device)
    merged_pose[:, :, ub_idx] = recons_dict["upper_body"]
    merged_pose[:, :, rh_idx] = recons_dict["right_hand"]
    merged_pose[:, :, lh_idx] = recons_dict["left_hand"]

    pose_np = merged_pose.squeeze(0).cpu().numpy()  # (T, 153)

    # Save output
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(str(out_path), pose_np)

    print(f"[INFO] Generated pose shape : {pose_np.shape}")
    print(f"[INFO] Output saved to       : {out_path}")


if __name__ == "__main__":
    main()
