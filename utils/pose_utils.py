"""
SMPL-X Pose Manipulation Utilities.

SMPL-X uses axis-angle representation for 51 joints × 3 parameters = 153-dim
pose vector.  This module defines the joint index layout, splitting/merging
helpers, and normalisation functions used across the SOKE codebase.

Joint layout assumed in this codebase (following the SOKE paper):
  Joints  0–20  → upper body (torso + arms, 21 joints)
  Joints 21–35  → right hand (15 joints)
  Joints 36–50  → left  hand (15 joints)

In the *flat* 153-dim vector each joint occupies 3 consecutive values
(the axis-angle rotation vector).
"""

from __future__ import annotations

from typing import Dict, List

import torch
from torch import Tensor

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

UPPER_BODY_JOINTS: List[int] = list(range(0, 21))   # joints  0-20
RIGHT_HAND_JOINTS: List[int] = list(range(21, 36))  # joints 21-35
LEFT_HAND_JOINTS:  List[int] = list(range(36, 51))  # joints 36-50

TOTAL_JOINTS: int = 51
POSE_DIM: int = 153  # 51 joints × 3 axis-angle params per joint

# Pre-computed flat index ranges derived from the constants above
_UPPER_BODY_IDX: List[int] = [
    j * 3 + k for j in UPPER_BODY_JOINTS for k in range(3)
]
_RIGHT_HAND_IDX: List[int] = [
    j * 3 + k for j in RIGHT_HAND_JOINTS for k in range(3)
]
_LEFT_HAND_IDX: List[int] = [
    j * 3 + k for j in LEFT_HAND_JOINTS for k in range(3)
]


# ---------------------------------------------------------------------------
# Public helpers
# ---------------------------------------------------------------------------


def compute_joint_indices(joints: List[int]) -> List[int]:
    """
    Convert a list of joint indices to the corresponding flat axis-angle indices.

    Each joint contributes 3 consecutive values in the flat pose vector
    (x, y, z components of the axis-angle rotation).

    Args:
        joints: List of joint indices (0-based).

    Returns:
        Flat list of parameter indices into the 153-dim pose vector.

    Example:
        >>> compute_joint_indices([0, 1])
        [0, 1, 2, 3, 4, 5]
    """
    return [j * 3 + k for j in joints for k in range(3)]


def split_smplx_pose(pose: Tensor) -> Dict[str, Tensor]:
    """
    Split a flat SMPL-X pose tensor into three body-part tensors.

    Args:
        pose: Full pose tensor of shape ``(B, T, 153)`` or ``(T, 153)``.

    Returns:
        Dict with keys:
          * ``"upper_body"`` — ``(..., 63)``
          * ``"right_hand"`` — ``(..., 45)``
          * ``"left_hand"``  — ``(..., 45)``
    """
    ub_idx = torch.tensor(_UPPER_BODY_IDX, dtype=torch.long)
    rh_idx = torch.tensor(_RIGHT_HAND_IDX, dtype=torch.long)
    lh_idx = torch.tensor(_LEFT_HAND_IDX,  dtype=torch.long)
    return {
        "upper_body": pose[..., ub_idx],
        "right_hand": pose[..., rh_idx],
        "left_hand":  pose[..., lh_idx],
    }


def merge_smplx_pose(parts: Dict[str, Tensor]) -> Tensor:
    """
    Merge per-body-part pose tensors back into a single ``(..., 153)`` tensor.

    This is the inverse of :func:`split_smplx_pose`.

    Args:
        parts: Dict with keys ``"upper_body"``, ``"right_hand"``, ``"left_hand"``
               and respective shapes ``(..., 63)``, ``(..., 45)``, ``(..., 45)``.

    Returns:
        Full SMPL-X pose tensor of shape ``(..., 153)``.
    """
    # Infer leading shape from one part
    ref = next(iter(parts.values()))
    leading = ref.shape[:-1]
    out = torch.zeros(*leading, POSE_DIM, dtype=ref.dtype, device=ref.device)

    ub_idx = torch.tensor(_UPPER_BODY_IDX, dtype=torch.long, device=ref.device)
    rh_idx = torch.tensor(_RIGHT_HAND_IDX, dtype=torch.long, device=ref.device)
    lh_idx = torch.tensor(_LEFT_HAND_IDX,  dtype=torch.long, device=ref.device)

    out[..., ub_idx] = parts["upper_body"]
    out[..., rh_idx] = parts["right_hand"]
    out[..., lh_idx] = parts["left_hand"]
    return out


def normalize_pose(
    pose: Tensor,
    mean: Tensor,
    std: Tensor,
) -> Tensor:
    """
    Z-score normalise a pose tensor.

    Args:
        pose: ``(..., D)`` pose tensor.
        mean: Per-dimension mean ``(D,)``.
        std:  Per-dimension std  ``(D,)``.

    Returns:
        Normalised tensor with the same shape as ``pose``.
    """
    return (pose - mean) / (std + 1e-6)


def denormalize_pose(
    pose: Tensor,
    mean: Tensor,
    std: Tensor,
) -> Tensor:
    """
    Invert :func:`normalize_pose` to recover original scale.

    Args:
        pose: Normalised tensor ``(..., D)``.
        mean: Per-dimension mean ``(D,)``.
        std:  Per-dimension std  ``(D,)``.

    Returns:
        Denormalised tensor with the same shape as ``pose``.
    """
    return pose * (std + 1e-6) + mean
