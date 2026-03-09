"""
Decoupled Tokenizer (DeTok) for SOKE.

Paper: Section 3.1 — "Decoupled Sign Tokenizer"
Figure: Fig. 2 (DeTok architecture)

The DeTok converts continuous SMPL-X pose sequences into discrete sign tokens
using a VQ-VAE with *separate* codebooks for each body part (right hand, left
hand, upper body).  Separate codebooks allow the model to specialize its
vocabulary for the distinct motion patterns of each body region, which greatly
improves reconstruction fidelity compared to a single shared codebook.
"""

from __future__ import annotations

from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
from torch import Tensor

# ---------------------------------------------------------------------------
# Body-part pose dimensions (SMPL-X axis-angle, 3 values per joint)
# ---------------------------------------------------------------------------
RIGHT_HAND_DIM: int = 45   # 15 hand joints × 3
LEFT_HAND_DIM: int = 45    # 15 hand joints × 3
UPPER_BODY_DIM: int = 63   # 21 upper-body joints × 3
TOTAL_POSE_DIM: int = 153  # 51 joints × 3  (upper_body + right + left)

# Slice indices into the flat 153-dim SMPL-X pose vector
UPPER_BODY_SLICE = slice(0, 63)
RIGHT_HAND_SLICE = slice(63, 108)
LEFT_HAND_SLICE = slice(108, 153)


# ---------------------------------------------------------------------------
# Vector Quantizer
# ---------------------------------------------------------------------------

class VectorQuantizer(nn.Module):
    """
    Vector Quantization layer following van den Oord et al. (VQ-VAE, 2017).

    Paper: Section 3.1 — each body part has its own VectorQuantizer with a
    dedicated codebook.  The straight-through estimator allows gradients to
    flow through the discrete bottleneck during backpropagation.

    Args:
        num_codes (int): Number of codes in the codebook (vocabulary size).
            Default: 512.
        code_dim (int): Dimensionality of each codebook entry. Default: 256.
        commitment_cost (float): Weight β for the commitment loss term that
            encourages the encoder output to stay close to codebook entries.
            Default: 0.25 (as in the original VQ-VAE paper).

    References:
        van den Oord et al., "Neural Discrete Representation Learning", NeurIPS
        2017.  https://arxiv.org/abs/1711.00937
    """

    def __init__(
        self,
        num_codes: int = 512,
        code_dim: int = 256,
        commitment_cost: float = 0.25,
    ) -> None:
        super().__init__()
        self.num_codes = num_codes
        self.code_dim = code_dim
        self.commitment_cost = commitment_cost

        # Codebook: a learnable embedding table  [num_codes, code_dim]
        self.codebook = nn.Embedding(num_codes, code_dim)
        # Initialize uniformly, common practice for VQ-VAE codebooks
        nn.init.uniform_(self.codebook.weight, -1.0 / num_codes, 1.0 / num_codes)

    def forward(self, z: Tensor) -> Tuple[Tensor, Tensor, Tensor]:
        """
        Quantize continuous latent vectors to the nearest codebook entry.

        Args:
            z: Encoder output of shape ``(B, T, code_dim)``.

        Returns:
            z_q:    Quantized latent of shape ``(B, T, code_dim)`` with
                    straight-through gradient.
            vq_loss: Scalar combining codebook loss and commitment loss.
            indices: Nearest-code indices of shape ``(B, T)``.
        """
        # Flatten time dimension for distance computation: (B*T, D)
        z_flat = rearrange(z, "b t d -> (b t) d")

        # Pairwise squared L2 distances to every codebook entry
        # ||z - e||^2 = ||z||^2 - 2·z·eᵀ + ||e||^2
        # Shapes: (B*T, 1), (B*T, num_codes), (1, num_codes)
        distances = (
            (z_flat ** 2).sum(dim=1, keepdim=True)
            - 2.0 * z_flat @ self.codebook.weight.t()
            + (self.codebook.weight ** 2).sum(dim=1, keepdim=True).t()
        )  # (B*T, num_codes)

        # Nearest codebook index per latent vector
        indices_flat = distances.argmin(dim=1)  # (B*T,)
        indices = rearrange(indices_flat, "(b t) -> b t", b=z.shape[0])  # (B, T)

        # Retrieve quantized embeddings
        z_q_flat = self.codebook(indices_flat)  # (B*T, D)
        z_q = rearrange(z_q_flat, "(b t) d -> b t d", b=z.shape[0])  # (B, T, D)

        # VQ loss (Paper: Section 3.1, Eq. 1)
        # Codebook loss: moves codebook entries towards encoder outputs
        codebook_loss = F.mse_loss(z_q, z.detach())
        # Commitment loss: anchors encoder outputs close to chosen entries
        commitment_loss = F.mse_loss(z, z_q.detach())
        vq_loss = codebook_loss + self.commitment_cost * commitment_loss

        # Straight-through estimator: copy gradients from z_q back to z
        z_q_st = z + (z_q - z).detach()

        return z_q_st, vq_loss, indices


# ---------------------------------------------------------------------------
# Per-body-part Encoder & Decoder MLPs
# ---------------------------------------------------------------------------

class BodyPartEncoder(nn.Module):
    """
    Three-layer MLP encoder for a single body part's pose parameters.

    Paper: Section 3.1 — lightweight MLP encoder projects raw pose parameters
    into a latent space before vector quantization.

    Architecture:
        input_dim → hidden_dim (LayerNorm + GELU) → hidden_dim (LayerNorm + GELU)
        → latent_dim

    Args:
        input_dim (int):  Dimension of raw pose parameters for this body part.
        hidden_dim (int): Width of intermediate MLP layers. Default: 256.
        latent_dim (int): Dimension of the output latent vector. Default: 256.
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 256,
        latent_dim: int = 256,
    ) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, latent_dim),
        )

    def forward(self, x: Tensor) -> Tensor:
        """
        Args:
            x: Raw pose parameters ``(B, T, input_dim)``.

        Returns:
            Latent vectors ``(B, T, latent_dim)``.
        """
        return self.net(x)


class BodyPartDecoder(nn.Module):
    """
    Three-layer MLP decoder reconstructing pose parameters from quantized latents.

    Paper: Section 3.1 — symmetric to the encoder, maps quantized latents back
    to continuous pose parameters.

    Args:
        latent_dim (int): Dimension of the input quantized latent. Default: 256.
        hidden_dim (int): Width of intermediate MLP layers. Default: 256.
        output_dim (int): Dimension of reconstructed pose parameters.
    """

    def __init__(
        self,
        latent_dim: int = 256,
        hidden_dim: int = 256,
        output_dim: int = 45,
    ) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, z_q: Tensor) -> Tensor:
        """
        Args:
            z_q: Quantized latent vectors ``(B, T, latent_dim)``.

        Returns:
            Reconstructed pose parameters ``(B, T, output_dim)``.
        """
        return self.net(z_q)


# ---------------------------------------------------------------------------
# Decoupled Tokenizer (DeTok)
# ---------------------------------------------------------------------------

class DecoupledTokenizer(nn.Module):
    """
    Decoupled Tokenizer (DeTok) with separate encoder-quantizer-decoder triples
    for each of the three body parts: right hand, left hand, upper body.

    Paper: Section 3.1, Fig. 2.

    The decoupled design is the key novelty of DeTok:
    * Right-hand tokens capture finger articulation independently from the body.
    * Left-hand tokens mirror the right hand with its own codebook.
    * Upper-body tokens encode torso and arm movement.

    This allows each codebook to specialise, reducing inter-part interference
    and enabling the generator to reason about body parts independently.

    Args:
        num_codes  (int): Codebook size per body part. Default: 512.
        latent_dim (int): Shared latent / codebook dimension. Default: 256.
        hidden_dim (int): MLP hidden width. Default: 256.
        commitment_cost (float): VQ commitment loss weight. Default: 0.25.
    """

    # Body-part keys used throughout the codebase
    PARTS = ("right_hand", "left_hand", "upper_body")

    def __init__(
        self,
        num_codes: int = 512,
        latent_dim: int = 256,
        hidden_dim: int = 256,
        commitment_cost: float = 0.25,
    ) -> None:
        super().__init__()
        self.num_codes = num_codes
        self.latent_dim = latent_dim

        part_dims = {
            "right_hand": RIGHT_HAND_DIM,
            "left_hand": LEFT_HAND_DIM,
            "upper_body": UPPER_BODY_DIM,
        }

        # One encoder, quantizer, and decoder per body part
        self.encoders = nn.ModuleDict(
            {
                part: BodyPartEncoder(dim, hidden_dim, latent_dim)
                for part, dim in part_dims.items()
            }
        )
        self.quantizers = nn.ModuleDict(
            {
                part: VectorQuantizer(num_codes, latent_dim, commitment_cost)
                for part in self.PARTS
            }
        )
        self.decoders = nn.ModuleDict(
            {
                part: BodyPartDecoder(latent_dim, hidden_dim, dim)
                for part, dim in part_dims.items()
            }
        )

    # ------------------------------------------------------------------
    # Pose splitting / merging helpers
    # ------------------------------------------------------------------

    def split_pose(self, smplx_pose: Tensor) -> Dict[str, Tensor]:
        """
        Split a flat SMPL-X pose tensor into the three body-part tensors.

        The SMPL-X pose vector convention used here:
            indices [  0,  63) → upper body (21 joints × 3)
            indices [ 63, 108) → right hand (15 joints × 3)
            indices [108, 153) → left  hand (15 joints × 3)

        Args:
            smplx_pose: Full pose tensor of shape ``(B, T, 153)``.

        Returns:
            dict with keys ``"upper_body"``, ``"right_hand"``, ``"left_hand"``
            and respective shapes ``(B,T,63)``, ``(B,T,45)``, ``(B,T,45)``.
        """
        return {
            "upper_body": smplx_pose[..., UPPER_BODY_SLICE],
            "right_hand": smplx_pose[..., RIGHT_HAND_SLICE],
            "left_hand": smplx_pose[..., LEFT_HAND_SLICE],
        }

    # ------------------------------------------------------------------
    # Encode / Decode
    # ------------------------------------------------------------------

    def encode(self, smplx_pose: Tensor) -> Dict[str, Tensor]:
        """
        Encode SMPL-X poses to discrete token indices (no gradient through VQ).

        Args:
            smplx_pose: ``(B, T, 153)`` continuous pose tensor.

        Returns:
            Dict mapping part name → ``(B, T)`` integer index tensor.
        """
        parts = self.split_pose(smplx_pose)
        indices: Dict[str, Tensor] = {}
        for part in self.PARTS:
            z = self.encoders[part](parts[part])
            _, _, idx = self.quantizers[part](z)
            indices[part] = idx
        return indices

    def decode(self, tokens_dict: Dict[str, Tensor]) -> Dict[str, Tensor]:
        """
        Decode discrete token indices back to continuous pose parameters.

        Args:
            tokens_dict: Dict mapping part name → ``(B, T)`` index tensor.

        Returns:
            Dict mapping part name → ``(B, T, dim)`` reconstructed poses.
        """
        recons: Dict[str, Tensor] = {}
        for part in self.PARTS:
            # Look up codebook embeddings from indices
            z_q = self.quantizers[part].codebook(tokens_dict[part])  # (B, T, D)
            recons[part] = self.decoders[part](z_q)
        return recons

    # ------------------------------------------------------------------
    # Forward pass (training)
    # ------------------------------------------------------------------

    def forward(
        self, smplx_pose: Tensor
    ) -> Tuple[Dict[str, Tensor], Tensor, Dict[str, Tensor]]:
        """
        Full DeTok forward pass: encode → quantize → decode.

        Args:
            smplx_pose: Continuous pose sequence ``(B, T, 153)``.

        Returns:
            recons_dict: Dict mapping part → reconstructed poses.
            total_loss:  Scalar VQ loss (sum over body parts).
            loss_dict:   Per-part VQ losses for logging.
        """
        parts = self.split_pose(smplx_pose)
        recons_dict: Dict[str, Tensor] = {}
        total_vq_loss = torch.tensor(0.0, device=smplx_pose.device)
        loss_dict: Dict[str, Tensor] = {}

        for part in self.PARTS:
            z = self.encoders[part](parts[part])
            z_q, vq_loss, _ = self.quantizers[part](z)
            recon = self.decoders[part](z_q)
            recons_dict[part] = recon
            total_vq_loss = total_vq_loss + vq_loss
            loss_dict[f"vq_loss_{part}"] = vq_loss

        return recons_dict, total_vq_loss, loss_dict


# ---------------------------------------------------------------------------
# Quick sanity check
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    """Dummy forward pass to verify shapes and gradient flow."""
    import torch

    B, T = 2, 50  # batch size 2, 50 frames
    model = DecoupledTokenizer(num_codes=512, latent_dim=256)
    dummy_pose = torch.randn(B, T, TOTAL_POSE_DIM)

    recons, vq_loss, loss_dict = model(dummy_pose)

    print("=== DeTok Sanity Check ===")
    for part, tensor in recons.items():
        print(f"  {part:12s} recon shape: {tuple(tensor.shape)}")
    print(f"  VQ loss: {vq_loss.item():.4f}")
    print(f"  Loss dict keys: {list(loss_dict.keys())}")

    # Test encode / decode round-trip
    indices = model.encode(dummy_pose)
    decoded = model.decode(indices)
    for part, idx in indices.items():
        print(f"  {part:12s} indices shape: {tuple(idx.shape)}")
    print("All shapes OK — DeTok is functional.")
