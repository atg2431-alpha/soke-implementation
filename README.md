# SOKE: Signs as Tokens

[![Python 3.9+](https://img.shields.io/badge/python-3.9%2B-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![arXiv](https://img.shields.io/badge/arXiv-2411.17799-red.svg)](https://arxiv.org/abs/2411.17799)
[![ICCV 2025](https://img.shields.io/badge/ICCV-2025-green.svg)](https://openaccess.thecvf.com/ICCV2025)

A clean, thoroughly documented PyTorch reimplementation of:

> **"Signs as Tokens: A Retrieval-Enhanced Multilingual Sign Language Generator"**
> Zuo et al., ICCV 2025 — [arXiv:2411.17799](https://arxiv.org/abs/2411.17799)

---

## Paper Abstract

SOKE introduces a system that converts multilingual text (English, Chinese, German) into
fluent 3D sign language avatar animations.  It discretises continuous SMPL-X pose sequences
into compact sign tokens using a **Decoupled Tokenizer (DeTok)** with separate codebooks per
body part, then autoregressively generates all body-part token streams in parallel with a
**Multi-Head Transformer Decoder**.  A **Retrieval-Enhanced** conditioning mechanism looks
up word-level signs from a sign dictionary to improve lexical faithfulness.

---

## Architecture Diagram

```
 ┌─────────────────────────────────────────────────────────────────┐
 │                         SOKE Pipeline                           │
 └─────────────────────────────────────────────────────────────────┘

  Input text (EN / ZH / DE)
         │
         ▼
  ┌─────────────┐
  │ MBart       │   Multilingual pre-trained encoder
  │ Encoder     │   (frozen or fine-tuned)
  └──────┬──────┘
         │  encoder_hidden  (B, S, 1024)
         │
         │          ┌──────────────────────────────────┐
         │          │  Sign Dictionary Retrieval        │
         │          │  word → {rh_tokens, lh_tokens,   │
         │          │           ub_tokens}              │
         │          └───────────────┬──────────────────┘
         │                         │ retrieval_embeds
         ▼                         ▼
  ┌──────────────────────────────────────────────────┐
  │          Multi-Head Sign Decoder                  │
  │                                                   │
  │   Embed_RH ─┐                                    │
  │   Embed_LH ─┼─► Σ ──► Transformer Decoder ──┐   │
  │   Embed_UB ─┘   + pos_embed + retrieval       │   │
  │                                               ▼   │
  │                              ┌──────────────────┐ │
  │                              │ Head_RH → logits │ │
  │                              │ Head_LH → logits │ │
  │                              │ Head_UB → logits │ │
  │                              └──────────────────┘ │
  └──────────────────────────────────────────────────┘
         │
         │  sign tokens: {rh_ids, lh_ids, ub_ids}  (B, T)
         ▼
  ┌──────────────────────────────────────────────────┐
  │     Decoupled Tokenizer (DeTok) — Decoder side   │
  │                                                   │
  │   Codebook_RH.lookup(rh_ids) → z_q_rh            │
  │   Codebook_LH.lookup(lh_ids) → z_q_lh            │
  │   Codebook_UB.lookup(ub_ids) → z_q_ub            │
  │                                                   │
  │   MLP_Dec_RH(z_q_rh) → right hand poses (B,T,45) │
  │   MLP_Dec_LH(z_q_lh) → left  hand poses (B,T,45) │
  │   MLP_Dec_UB(z_q_ub) → upper body poses (B,T,63) │
  └──────────────────────────────────────────────────┘
         │
         ▼
  SMPL-X Pose Sequence (B, T, 153)
         │
         ▼
  3D Sign Language Avatar Animation
```

---

## To-Do Checklist

- [ ] **Phase 1 — Data Preparation**
  - [ ] Download How2Sign dataset and extract SMPL-X poses
  - [ ] Download CSL-Daily dataset
  - [ ] Download Phoenix-2014T dataset
  - [ ] Run `scripts/download_data.sh` to set up directory structure
  - [ ] Build annotation JSON files per split

- [ ] **Phase 2 — Stage 1: Train DeTok Tokenizer**
  - [ ] Configure `configs/tokenizer.yaml`
  - [ ] Run `python train_tokenizer.py`
  - [ ] Validate codebook usage with `python extract_codes.py`
  - [ ] Build sign dictionary: `python scripts/prepare_dict.py`

- [ ] **Phase 3 — Stage 2: Train SOKE Generator**
  - [ ] Configure `configs/soke.yaml`
  - [ ] Run `python train_soke.py`
  - [ ] (Optional) Enable retrieval: `retrieval.use_retrieval=true`

- [ ] **Phase 4 — Evaluation**
  - [ ] Run `python inference.py` on test set
  - [ ] Compute FID, Diversity, Multimodality metrics

- [ ] **Phase 5 — Visualisation**
  - [ ] Download SMPL-X body models
  - [ ] Run `python visualize.py` to render animations

---

## Installation

```bash
# 1. Create conda environment
conda create -n soke python=3.10 -y
conda activate soke

# 2. Install PyTorch (adjust CUDA version as needed)
conda install pytorch torchvision torchaudio pytorch-cuda=11.8 -c pytorch -c nvidia -y

# 3. Install all other dependencies
pip install -r requirements.txt

# 4. (Optional) Install spaCy English model for word tokenisation
python -m spacy download en_core_web_sm
```

---

## Data Preparation

### Datasets

| Dataset | Language | Download |
|---------|----------|----------|
| [How2Sign](https://how2sign.github.io/) | American Sign Language (EN) | [Registration required](https://how2sign.github.io/#download) |
| [CSL-Daily](https://ustc-slr.github.io/datasets/2021_csl_daily/) | Chinese Sign Language (ZH) | [Official page](https://ustc-slr.github.io/datasets/2021_csl_daily/) |
| [Phoenix-2014T](https://www-i6.informatik.rwth-aachen.de/~koller/RWTH-PHOENIX/) | German Sign Language (DE) | [License agreement](https://www-i6.informatik.rwth-aachen.de/~koller/RWTH-PHOENIX-2014-T/) |

Run the helper script to create the expected directory layout:

```bash
bash scripts/download_data.sh data/
```

### Annotation Format

Each dataset split requires a JSON annotation file:

```json
[
    {"text": "Hello, how are you?", "pose_file": "sample_001.npy"},
    {"text": "Nice to meet you.",   "pose_file": "sample_002.npy"}
]
```

### SMPL-X Pose Format

Each `.npy` pose file is a NumPy array of shape `(T, 153)`:
- `T` = number of frames
- `153` = 51 SMPL-X joints × 3 axis-angle parameters

---

## Model Downloads

### mBart Multilingual Model

```bash
python -c "
from transformers import MBartModel, MBartTokenizer
MBartTokenizer.from_pretrained('facebook/mbart-large-cc25').save_pretrained('deps/mbart-h2s-csl-phoenix')
MBartModel.from_pretrained('facebook/mbart-large-cc25').save_pretrained('deps/mbart-h2s-csl-phoenix')
"
```

### SMPL-X Body Model (for mesh rendering only)

Register and download from [https://smpl-x.is.tue.mpg.de/](https://smpl-x.is.tue.mpg.de/).
Place model files in `deps/smplx/`.

---

## Stage 1: Train the Decoupled Tokenizer

```bash
# Default config
python train_tokenizer.py

# Override specific parameters
python train_tokenizer.py training.epochs=50 training.batch_size=64 model.num_codes=1024

# With WandB logging
python train_tokenizer.py logging.use_wandb=true logging.project=my-soke-run
```

Expected output:
```
Epoch   1/100 | train_loss=0.4821  recon=0.4231  vq=0.1190 | val_loss=0.4503
  → Saved best checkpoint (val_loss=0.4503)
...
```

---

## Stage 2: Train the SOKE Generator

```bash
# Requires tokenizer checkpoint from Stage 1
python train_soke.py

# With retrieval augmentation
python train_soke.py retrieval.use_retrieval=true retrieval.sign_dict_path=data/sign_dict.pkl

# Resume training
python train_soke.py --resume checkpoints/soke_last.pt
```

---

## Inference

```bash
python inference.py \
    --text "Hello, my name is Alice." \
    --lang en \
    --tokenizer_ckpt checkpoints/tokenizer_best.pt \
    --soke_ckpt checkpoints/soke_best.pt \
    --mbart_path deps/mbart-h2s-csl-phoenix \
    --output output/generated.npy
```

Expected output:
```
[INFO] Input text : Hello, my name is Alice.
[INFO] Language   : en
[INFO] Generated pose shape : (87, 153)
[INFO] Output saved to       : output/generated.npy
```

---

## Visualisation

```bash
# Skeleton stick-figure (no SMPL-X model needed)
python visualize.py \
    --pose_file output/generated.npy \
    --output_dir output/frames/ \
    --gif output/animation.gif

# SMPL-X mesh rendering (requires registered model download)
python visualize.py \
    --pose_file output/generated.npy \
    --smplx_model_path deps/smplx/ \
    --output_dir output/frames/ \
    --gif output/animation.gif
```

---

## Component Explanations

### 1. Decoupled Tokenizer (DeTok)

The DeTok converts continuous SMPL-X pose sequences to compact discrete tokens.
Three *separate* VQ-VAE codebooks are used — one per body part (right hand, left
hand, upper body).  Separation is key: it allows each codebook to specialise for
the motion patterns of its body region, significantly improving reconstruction
quality over a single shared codebook.

```
Raw Pose (B,T,153)
    │
    ├── Upper Body (B,T,63) → Encoder MLP → z_ub → VQ → z_q_ub → Decoder → recon_ub
    ├── Right Hand (B,T,45) → Encoder MLP → z_rh → VQ → z_q_rh → Decoder → recon_rh
    └── Left  Hand (B,T,45) → Encoder MLP → z_lh → VQ → z_q_lh → Decoder → recon_lh
```

### 2. Multi-Head Decoder

The decoder predicts tokens for all three body parts *simultaneously* at each
time step using three parallel linear output heads sharing a single Transformer
decoder.  This is 3× faster than flat sequential decoding and naturally models
the spatial synchrony between body parts during signing.

### 3. Retrieval-Enhanced Generation

For each content word in the input text, the system looks up pre-encoded sign
tokens from a sign dictionary and injects them as additional conditioning signals.
This grounds the generated motion in real reference signs, improving lexical
faithfulness — especially for low-frequency words.

---

## Evaluation

```bash
# Run inference on the test set first, then evaluate
python -c "
import numpy as np
from metrics.evaluation import compute_fid, compute_diversity, compute_multimodality

real = np.random.randn(100, 50, 153)   # replace with real features
gen  = np.random.randn(100, 50, 153)   # replace with generated poses

print(f'FID:           {compute_fid(real.reshape(100,-1), gen.reshape(100,-1)):.2f}')
print(f'Diversity:     {compute_diversity(gen):.4f}')
"
```

| Metric | Description | Better |
|--------|-------------|--------|
| FID | Feature distribution distance | ↓ |
| Diversity | Average pairwise L2 | ↑ |
| Multimodality | Diversity per text input | ↑ |
| Avg. Velocity | Frame-to-frame smoothness | context-dependent |

---

## File Structure

```
soke-implementation/
├── README.md
├── requirements.txt
├── .gitignore
│
├── models/
│   ├── tokenizer/
│   │   └── vq_vae.py          # Decoupled VQ-VAE tokenizer (DeTok)
│   └── generator/
│       └── soke.py            # SOKE autoregressive generator
│
├── data/
│   └── sign_dataset.py        # Multi-language sign dataset loader
│
├── losses/
│   └── vq_loss.py             # VQ-VAE combined loss functions
│
├── metrics/
│   └── evaluation.py          # FID, diversity, multimodality, velocity
│
├── utils/
│   ├── pose_utils.py          # SMPL-X pose manipulation helpers
│   └── retrieval.py           # Sign dictionary retrieval utilities
│
├── configs/
│   ├── tokenizer.yaml         # DeTok hyperparameters
│   └── soke.yaml              # Generator hyperparameters
│
├── scripts/
│   ├── download_data.sh       # Dataset download helper
│   └── prepare_dict.py        # Build sign dictionary
│
├── train_tokenizer.py         # Stage 1 training script
├── train_soke.py              # Stage 2 training script
├── extract_codes.py           # Extract VQ codes from tokenizer
├── inference.py               # Text → 3D sign pose generation
└── visualize.py               # SMPL-X / skeleton rendering
```

---

## Citation

```bibtex
@inproceedings{zuo2025soke,
  title     = {Signs as Tokens: A Retrieval-Enhanced Multilingual Sign Language Generator},
  author    = {Zuo, Ronglai and others},
  booktitle = {Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV)},
  year      = {2025},
  url       = {https://arxiv.org/abs/2411.17799}
}
```

---

## Acknowledgements

This is an independent research reimplementation.  All credit for the original
ideas goes to the authors of the SOKE paper.  The official implementation is
available at [https://github.com/2000ZRL/SOKE](https://github.com/2000ZRL/SOKE).

Built with:
- [PyTorch](https://pytorch.org/)
- [HuggingFace Transformers](https://huggingface.co/transformers/)
- [SMPL-X](https://smpl-x.is.tue.mpg.de/)
- [einops](https://github.com/arogozhnikov/einops)
- [OmegaConf](https://omegaconf.readthedocs.io/)
