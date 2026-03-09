"""
VQ-VAE Loss Functions for the Decoupled Tokenizer (DeTok).

Paper: Section 3.1 — Training Objective.

The overall tokenizer loss is:

    L_DeTok = L_recon + λ_vq · L_VQ

where:
    L_recon  = per-body-part MSE reconstruction loss (weighted sum)
    L_VQ     = sum of VQ losses from all three quantizers (codebook + commitment)
"""

from __future__ import annotations

from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


class VQLoss(nn.Module):
    """
    Combined reconstruction + VQ loss for a single body part.

    Args:
        recon_weight (float): Weight on the reconstruction (MSE) term. Default: 1.0.
        vq_weight    (float): Weight on the VQ (codebook + commitment) term.
                              Default: 1.0.
    """

    def __init__(
        self,
        recon_weight: float = 1.0,
        vq_weight: float = 1.0,
    ) -> None:
        super().__init__()
        self.recon_weight = recon_weight
        self.vq_weight = vq_weight

    def forward(
        self,
        recon: Tensor,
        target: Tensor,
        vq_loss: Tensor,
    ) -> Tensor:
        """
        Compute weighted combination of reconstruction and VQ losses.

        Args:
            recon:   Decoder output ``(B, T, D)`` — reconstructed poses.
            target:  Ground-truth poses ``(B, T, D)``.
            vq_loss: Scalar VQ loss from the VectorQuantizer.

        Returns:
            Scalar combined loss.
        """
        recon_loss = F.mse_loss(recon, target)
        return self.recon_weight * recon_loss + self.vq_weight * vq_loss


class TokenizerLoss(nn.Module):
    """
    Aggregated loss for the full Decoupled Tokenizer across all body parts.

    Iterates over all body parts, sums their reconstruction losses, and adds
    the total VQ loss.

    Args:
        parts          (List[str]): Body part names. Default: all three parts.
        recon_weight   (float):     Per-part reconstruction weight. Default: 1.0.
        vq_weight      (float):     VQ loss weight. Default: 1.0.
    """

    DEFAULT_PARTS: List[str] = ["right_hand", "left_hand", "upper_body"]

    def __init__(
        self,
        parts: List[str] | None = None,
        recon_weight: float = 1.0,
        vq_weight: float = 1.0,
    ) -> None:
        super().__init__()
        self.parts = parts or self.DEFAULT_PARTS
        self.vq_loss_fn = VQLoss(recon_weight=recon_weight, vq_weight=0.0)
        self.vq_weight = vq_weight

    def forward(
        self,
        recons_dict: Dict[str, Tensor],
        targets_dict: Dict[str, Tensor],
        total_vq_loss: Tensor,
    ) -> Tuple[Tensor, Dict[str, Tensor]]:
        """
        Compute total tokenizer loss.

        Args:
            recons_dict:    Dict mapping part name → reconstructed poses.
            targets_dict:   Dict mapping part name → ground-truth poses.
            total_vq_loss:  Scalar summed VQ loss from the DecoupledTokenizer.

        Returns:
            total_loss:  Scalar combined loss.
            loss_detail: Dict with individual loss components for logging.
        """
        total_recon = torch.tensor(0.0, device=total_vq_loss.device)
        loss_detail: Dict[str, Tensor] = {}

        for part in self.parts:
            recon = recons_dict[part]
            target = targets_dict[part]
            part_recon_loss = F.mse_loss(recon, target)
            total_recon = total_recon + part_recon_loss
            loss_detail[f"recon_{part}"] = part_recon_loss

        total_loss = total_recon + self.vq_weight * total_vq_loss
        loss_detail["total_vq"] = total_vq_loss
        loss_detail["total_recon"] = total_recon
        loss_detail["total"] = total_loss

        return total_loss, loss_detail
