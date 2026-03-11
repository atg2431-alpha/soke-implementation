#!/usr/bin/env bash
# =============================================================================
# download_data.sh — SOKE Dataset Download Helper
# =============================================================================
# This script provides instructions and commands for downloading the three
# sign language datasets used in SOKE.
#
# Datasets:
#   1. How2Sign        — American Sign Language (RGB + pose)
#   2. CSL-Daily       — Chinese Sign Language
#   3. Phoenix-2014T   — German Sign Language
#
# IMPORTANT: You must accept the license for each dataset before downloading.
# Follow the links below to register and obtain download credentials.
# =============================================================================

set -euo pipefail

DATA_ROOT="${1:-data}"
mkdir -p "${DATA_ROOT}"

echo "============================================================"
echo "  SOKE Dataset Downloader"
echo "  Target directory: ${DATA_ROOT}"
echo "============================================================"
echo ""

# ---------------------------------------------------------------------------
# 1. How2Sign (American Sign Language)
# ---------------------------------------------------------------------------
echo "[1/3] How2Sign"
echo "  Homepage  : https://how2sign.github.io/"
echo "  Request access and download from the official form."
echo "  After downloading, place SMPL-X pose .npy files under:"
echo "    ${DATA_ROOT}/how2sign/train/"
echo "    ${DATA_ROOT}/how2sign/val/"
echo "    ${DATA_ROOT}/how2sign/test/"
echo "  And create annotation JSON files:"
echo "    ${DATA_ROOT}/how2sign/train.json"
echo "    ${DATA_ROOT}/how2sign/val.json"
echo "    ${DATA_ROOT}/how2sign/test.json"
echo ""
mkdir -p "${DATA_ROOT}/how2sign"

# ---------------------------------------------------------------------------
# 2. CSL-Daily (Chinese Sign Language)
# ---------------------------------------------------------------------------
echo "[2/3] CSL-Daily"
echo "  Homepage  : https://ustc-slr.github.io/datasets/2021_csl_daily/"
echo "  Download and pre-process following the README in the official repo."
echo "  Place files under:"
echo "    ${DATA_ROOT}/csl_daily/"
echo ""
mkdir -p "${DATA_ROOT}/csl_daily"

# ---------------------------------------------------------------------------
# 3. Phoenix-2014T (German Sign Language)
# ---------------------------------------------------------------------------
echo "[3/3] Phoenix-2014T"
echo "  Homepage  : https://www-i6.informatik.rwth-aachen.de/~koller/RWTH-PHOENIX/"
echo "  Download link (after accepting license):"
echo "    https://www-i6.informatik.rwth-aachen.de/~koller/RWTH-PHOENIX-2014-T/"
echo "  Extract to:"
echo "    ${DATA_ROOT}/phoenix/"
echo ""
mkdir -p "${DATA_ROOT}/phoenix"

# ---------------------------------------------------------------------------
# SMPL-X model (required for mesh rendering)
# ---------------------------------------------------------------------------
echo "============================================================"
echo "  SMPL-X Body Model"
echo "  Register and download from: https://smpl-x.is.tue.mpg.de/"
echo "  Place model files under: deps/smplx/"
echo "============================================================"
mkdir -p deps/smplx

# ---------------------------------------------------------------------------
# mBart weights
# ---------------------------------------------------------------------------
echo ""
echo "============================================================"
echo "  mBart Multilingual Weights"
echo "  The model will be auto-downloaded from HuggingFace Hub"
echo "  on first run if deps/mbart-h2s-csl-phoenix is absent."
echo "  To cache manually:"
echo "    python -c \"from transformers import MBartModel, MBartTokenizer;"
echo "       MBartTokenizer.from_pretrained('facebook/mbart-large-cc25').save_pretrained('deps/mbart-h2s-csl-phoenix');"
echo "       MBartModel.from_pretrained('facebook/mbart-large-cc25').save_pretrained('deps/mbart-h2s-csl-phoenix')\""
echo "============================================================"
mkdir -p deps

echo ""
echo "Done creating directory structure. Please download datasets manually"
echo "following the instructions above."
