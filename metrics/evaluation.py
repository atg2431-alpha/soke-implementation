"""
Evaluation metrics for SOKE-generated sign pose sequences.

Implements the four evaluation metrics used in the paper (Section 4.2):

1. **FID** (Fréchet Inception Distance adapted for poses):
   Measures perceptual quality of generated motions by comparing the
   distribution of generated features to real ones.

2. **Diversity**:
   Average pairwise L2 distance between randomly sampled generated poses,
   measuring how varied the generator's outputs are.

3. **Multimodality**:
   For the same input text, average diversity across multiple generated
   samples — measures the generator's ability to produce varied outputs.

4. **Average Velocity**:
   Mean frame-to-frame L2 distance, a proxy for motion smoothness.
"""

from __future__ import annotations

import random
from typing import List

import numpy as np
from scipy import linalg


def compute_fid(real_feats: np.ndarray, gen_feats: np.ndarray) -> float:
    """
    Compute Fréchet Distance between real and generated feature distributions.

    FID is borrowed from image generation (Heusel et al., 2017) and adapted
    here for sign language pose evaluation.  Instead of Inception features,
    we use learned motion features (e.g., from a pre-trained sign recognition
    model or the DeTok encoder).  A lower FID indicates that the generated
    motion distribution is closer to the real distribution.

    The Fréchet distance between two multivariate Gaussians N(μ₁, Σ₁) and
    N(μ₂, Σ₂) is:

        FD = ||μ₁ - μ₂||² + Tr(Σ₁ + Σ₂ - 2·sqrt(Σ₁·Σ₂))

    Paper: Section 4.2 — Evaluation Metrics.

    Args:
        real_feats: Feature matrix for real samples, shape ``(N_real, D)``.
        gen_feats:  Feature matrix for generated samples, shape ``(N_gen, D)``.

    Returns:
        Scalar FID score (lower is better).
    """
    mu_real = real_feats.mean(axis=0)
    mu_gen = gen_feats.mean(axis=0)
    sigma_real = np.cov(real_feats, rowvar=False)
    sigma_gen = np.cov(gen_feats, rowvar=False)

    diff = mu_real - mu_gen

    # Matrix square-root of the product of covariance matrices
    # Use scipy's sqrtm for numerical stability
    covmean, _ = linalg.sqrtm(sigma_real @ sigma_gen, disp=False)

    # Handle numerical errors (small imaginary parts may arise)
    if np.iscomplexobj(covmean):
        covmean = covmean.real

    fid = float(diff @ diff + np.trace(sigma_real + sigma_gen - 2.0 * covmean))
    return fid


def compute_diversity(poses: np.ndarray, num_samples: int = 300) -> float:
    """
    Compute pose diversity as average pairwise L2 distance.

    Randomly samples ``num_samples`` pairs and averages their L2 distance.
    A higher diversity score means the generator produces more varied outputs.

    Paper: Section 4.2 — Diversity.

    Args:
        poses:       Array of pose sequences, shape ``(N, T, D)`` or ``(N, D)``.
                     Flattened to ``(N, T*D)`` if 3-D.
        num_samples: Number of random pairs to average over. Default: 300.

    Returns:
        Scalar diversity score (higher is more diverse).
    """
    if poses.ndim == 3:
        N, T, D = poses.shape
        poses = poses.reshape(N, T * D)

    N = poses.shape[0]
    if N < 2:
        return 0.0

    num_pairs = min(num_samples, N * (N - 1) // 2)
    indices = [(random.randint(0, N - 1), random.randint(0, N - 1)) for _ in range(num_pairs)]
    indices = [(i, j) for i, j in indices if i != j]

    if not indices:
        return 0.0

    dists = [np.linalg.norm(poses[i] - poses[j]) for i, j in indices]
    return float(np.mean(dists))


def compute_multimodality(
    poses_per_text: List[np.ndarray],
    num_samples: int = 10,
) -> float:
    """
    Compute multimodality: diversity of outputs for the *same* input text.

    For each input text, ``num_samples`` generated sequences are drawn and
    their pairwise diversity is measured.  The score is averaged over all
    input texts.  Higher multimodality means the model generates more varied
    outputs for a given input.

    Paper: Section 4.2 — Multimodality.

    Args:
        poses_per_text: List of arrays.  Each entry is a set of generated
                        poses for one text, shape ``(K, T, D)`` or ``(K, D)``
                        where K ≥ 2.
        num_samples:    Number of pairs to sample per text input. Default: 10.

    Returns:
        Scalar multimodality score (higher is better).
    """
    mm_scores: List[float] = []
    for poses in poses_per_text:
        score = compute_diversity(poses, num_samples=num_samples)
        mm_scores.append(score)
    return float(np.mean(mm_scores)) if mm_scores else 0.0


def compute_average_velocity(poses: np.ndarray) -> float:
    """
    Compute mean frame-to-frame L2 velocity as a temporal smoothness metric.

    A lower velocity indicates smoother motion; excessively low velocity may
    indicate a failure mode (static output).  This metric complements FID and
    diversity for a complete picture of generation quality.

    Paper: Section 4.2 — Velocity (temporal smoothness).

    Args:
        poses: Array of shape ``(N, T, D)`` — N pose sequences, each T frames
               of D-dimensional parameters.

    Returns:
        Scalar average velocity (mean over all frames and samples).
    """
    if poses.ndim != 3:
        raise ValueError(f"Expected 3-D array (N, T, D), got shape {poses.shape}.")

    # Frame-to-frame differences along the time axis
    deltas = poses[:, 1:, :] - poses[:, :-1, :]  # (N, T-1, D)
    per_frame_vel = np.linalg.norm(deltas, axis=-1)  # (N, T-1)
    return float(per_frame_vel.mean())
