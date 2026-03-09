"""
SOKE: Signs as Tokens — Autoregressive Generator.

Paper: Sections 3.2 and 3.3
  * Section 3.2 — Multi-Head Sign Decoder
  * Section 3.3 — Retrieval-Enhanced Generation

Overview
--------
The SOKE generator takes multilingual text (encoded by a frozen mBart model)
and autoregressively produces three parallel streams of sign tokens — one per
body part (right hand, left hand, upper body).  A Multi-Head Transformer
decoder predicts all three token streams *in parallel* at each time step,
which is 3× faster than a flat sequential approach and better models the
spatial synchrony of sign language.

Retrieval Enhancement (optional)
---------------------------------
If a sign dictionary is available, word-level sign tokens are looked up for
each content word in the input and injected as additional conditioning signals.
"""

from __future__ import annotations

import math
import pickle
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from transformers import MBartModel, MBartTokenizer

# ---------------------------------------------------------------------------
# Sign Dictionary
# ---------------------------------------------------------------------------


class SignDictionary:
    """
    Word-to-sign-token lookup table built from a sign language dictionary.

    Paper: Section 3.3 — "Retrieval-Enhanced Generation".  Each content word
    in the input sentence is looked up in a pre-built dictionary that maps
    words to per-body-part token sequences extracted by the trained DeTok.
    These retrieved tokens serve as soft guidance for the decoder.

    The dictionary is stored as a Python dict and serialised to a pickle file:
        {
            "hello": {
                "right_hand": Tensor[T_rh],
                "left_hand":  Tensor[T_lh],
                "upper_body": Tensor[T_ub],
            },
            ...
        }

    Args:
        data: Optional pre-loaded dict. If None, call ``load(path)`` later.
    """

    PARTS = ("right_hand", "left_hand", "upper_body")

    def __init__(self, data: Optional[Dict] = None) -> None:
        self._data: Dict[str, Dict[str, Tensor]] = data or {}

    # ------------------------------------------------------------------

    def load(self, path: str | Path) -> "SignDictionary":
        """
        Load sign dictionary from a pickle file.

        Args:
            path: Path to ``sign_dict.pkl`` produced by ``scripts/prepare_dict.py``.

        Returns:
            self (for chaining).
        """
        with open(Path(path), "rb") as f:
            self._data = pickle.load(f)
        return self

    def retrieve(self, words: List[str]) -> Dict[str, List[Tensor]]:
        """
        Look up sign tokens for a list of words.

        Unknown words are silently skipped so inference does not fail for
        out-of-vocabulary items.

        Args:
            words: List of words (typically content words from the input text).

        Returns:
            Dict mapping part name → list of token tensors for each matched word.
        """
        result: Dict[str, List[Tensor]] = {part: [] for part in self.PARTS}
        for word in words:
            entry = self._data.get(word.lower())
            if entry is None:
                continue  # skip OOV words gracefully
            for part in self.PARTS:
                if part in entry:
                    result[part].append(entry[part])
        return result

    def __len__(self) -> int:
        return len(self._data)


# ---------------------------------------------------------------------------
# Multi-Head Sign Decoder
# ---------------------------------------------------------------------------

# Special token IDs added on top of the num_codes vocabulary
# These are appended beyond the codebook (indices num_codes and num_codes+1)
_BOS_OFFSET = 0   # Begin-of-Sequence (also used as EOS)
_PAD_OFFSET = 1   # Padding token


class MultiHeadSignDecoder(nn.Module):
    """
    Transformer decoder that jointly predicts sign tokens for all body parts.

    Paper: Section 3.2, Fig. 3 — "Multi-Head Sign Decoder".

    Key design choices:
    * **Three separate input embedding tables** (one per body part) — each
      body region has a distinct token vocabulary that should remain separable
      in the embedding space.
    * **Shared Transformer decoder** — body parts are decoded together at each
      time step, enabling the model to learn cross-part synchrony without
      additional parameters.
    * **Three parallel output heads** (Linear layers) — one per body part,
      projecting the shared hidden state to logits over the codebook.
    * **Pre-norm Transformer** (``norm_first=True``) — training stability.

    Args:
        hidden_dim (int):    Model hidden dimensionality. Default: 1024.
        num_codes  (int):    Codebook size per body part. Default: 512.
        num_layers (int):    Number of Transformer decoder layers. Default: 6.
        num_heads  (int):    Number of attention heads. Default: 8.
        dropout    (float):  Dropout probability. Default: 0.1.
    """

    def __init__(
        self,
        hidden_dim: int = 1024,
        num_codes: int = 512,
        num_layers: int = 6,
        num_heads: int = 8,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_codes = num_codes

        # BOS / PAD ids are beyond the normal codebook range
        self.bos_id: int = num_codes      # also serves as EOS
        self.pad_id: int = num_codes + 1
        vocab_size: int = num_codes + 2   # codes + BOS/EOS + PAD

        # Separate embedding tables per body part
        self.embed_rh = nn.Embedding(vocab_size, hidden_dim, padding_idx=self.pad_id)
        self.embed_lh = nn.Embedding(vocab_size, hidden_dim, padding_idx=self.pad_id)
        self.embed_ub = nn.Embedding(vocab_size, hidden_dim, padding_idx=self.pad_id)

        # Learned positional encoding
        self.pos_embed = nn.Embedding(2048, hidden_dim)

        # Shared Transformer decoder (encoder side = mBart cross-attention source)
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim * 4,
            dropout=dropout,
            batch_first=True,  # (B, T, D) layout throughout
            norm_first=True,   # Pre-LN for training stability
        )
        self.transformer_decoder = nn.TransformerDecoder(
            decoder_layer=decoder_layer,
            num_layers=num_layers,
        )

        # Three parallel output projection heads — one per body part
        self.head_rh = nn.Linear(hidden_dim, num_codes, bias=False)
        self.head_lh = nn.Linear(hidden_dim, num_codes, bias=False)
        self.head_ub = nn.Linear(hidden_dim, num_codes, bias=False)

        self._init_weights()

    def _init_weights(self) -> None:
        """Xavier-uniform initialisation for projection heads."""
        for head in (self.head_rh, self.head_lh, self.head_ub):
            nn.init.xavier_uniform_(head.weight)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def combine_inputs(
        self,
        rh_ids: Tensor,
        lh_ids: Tensor,
        ub_ids: Tensor,
        retrieval_embeds: Optional[Tensor] = None,
    ) -> Tensor:
        """
        Sum per-part embeddings into a single combined input representation.

        Adding (rather than concatenating) part embeddings keeps the sequence
        length equal to the target sign length and lets each body part
        contribute equally to the decoder input.

        Args:
            rh_ids:            Right-hand token IDs ``(B, T)``.
            lh_ids:            Left-hand token IDs  ``(B, T)``.
            ub_ids:            Upper-body token IDs ``(B, T)``.
            retrieval_embeds:  Optional retrieved sign embeddings ``(B, T, D)``.

        Returns:
            Combined embedding ``(B, T, hidden_dim)``.
        """
        B, T = rh_ids.shape
        # Sum part-specific embeddings
        x = self.embed_rh(rh_ids) + self.embed_lh(lh_ids) + self.embed_ub(ub_ids)

        # Add positional encoding
        positions = torch.arange(T, device=rh_ids.device).unsqueeze(0)  # (1, T)
        x = x + self.pos_embed(positions)

        # Optionally fuse retrieved sign dictionary signals
        if retrieval_embeds is not None:
            x = x + retrieval_embeds

        return x

    @staticmethod
    def _make_causal_mask(sz: int, device: torch.device) -> Tensor:
        """
        Generate an upper-triangular causal mask for autoregressive decoding.

        Args:
            sz:     Sequence length.
            device: Target device.

        Returns:
            Boolean mask of shape ``(sz, sz)`` — True means *masked* (ignored).
        """
        mask = torch.triu(torch.ones(sz, sz, device=device, dtype=torch.bool), diagonal=1)
        return mask

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------

    def forward(
        self,
        rh_ids: Tensor,
        lh_ids: Tensor,
        ub_ids: Tensor,
        encoder_hidden: Tensor,
        encoder_mask: Optional[Tensor] = None,
        retrieval_embeds: Optional[Tensor] = None,
        causal_mask: Optional[Tensor] = None,
    ) -> Tuple[Tensor, Tensor, Tensor]:
        """
        Decode sign tokens conditioned on mBart encoder hidden states.

        Args:
            rh_ids:           Right-hand input IDs ``(B, T_dec)``.
            lh_ids:           Left-hand input IDs  ``(B, T_dec)``.
            ub_ids:           Upper-body input IDs ``(B, T_dec)``.
            encoder_hidden:   mBart encoder output ``(B, T_enc, hidden_dim)``.
            encoder_mask:     Key padding mask for encoder ``(B, T_enc)``
                              — True means *masked* (ignored). Optional.
            retrieval_embeds: Retrieved sign embeddings ``(B, T_dec, hidden_dim)``.
                              Optional.
            causal_mask:      Pre-computed causal mask ``(T_dec, T_dec)``.
                              Auto-generated if None.

        Returns:
            Tuple of logits tensors, each of shape ``(B, T_dec, num_codes)``:
            ``(logits_rh, logits_lh, logits_ub)``.
        """
        T_dec = rh_ids.shape[1]

        # Auto-generate causal mask when not provided
        if causal_mask is None:
            causal_mask = self._make_causal_mask(T_dec, device=rh_ids.device)

        # Build combined decoder input
        tgt = self.combine_inputs(rh_ids, lh_ids, ub_ids, retrieval_embeds)

        # Convert encoder padding mask (True=masked) to float mask for PyTorch
        # TransformerDecoder expects float memory_key_padding_mask where large
        # negative values indicate masked positions.
        mem_key_padding = encoder_mask  # (B, T_enc), bool

        # Run shared Transformer decoder
        hidden = self.transformer_decoder(
            tgt=tgt,
            memory=encoder_hidden,
            tgt_mask=causal_mask,
            memory_key_padding_mask=mem_key_padding,
        )  # (B, T_dec, hidden_dim)

        # Three parallel output heads
        logits_rh = self.head_rh(hidden)  # (B, T_dec, num_codes)
        logits_lh = self.head_lh(hidden)
        logits_ub = self.head_ub(hidden)

        return logits_rh, logits_lh, logits_ub


# ---------------------------------------------------------------------------
# SOKE Model (full pipeline)
# ---------------------------------------------------------------------------


class SOKEModel(nn.Module):
    """
    Full SOKE model: mBart text encoder + Multi-Head Sign Decoder.

    Paper: Figure 1 (overall pipeline) and Sections 3.2–3.3.

    Pipeline:
        text → MBartEncoder → encoder_hidden
        encoder_hidden + retrieved_sign_tokens → MultiHeadSignDecoder
        → (rh_tokens, lh_tokens, ub_tokens)

    The mBart encoder is shared across languages (en_XX, zh_CN, de_DE) making
    this a genuinely multilingual sign language generator.

    Args:
        mbart_path  (str): Path to a local mBart checkpoint directory or a
                           HuggingFace model hub identifier.
        num_codes   (int): Codebook size per body part. Default: 512.
        hidden_dim  (int): Decoder hidden dim (should match mBart d_model=1024).
        num_decoder_layers (int): Transformer decoder depth. Default: 6.
        num_heads   (int): Attention heads. Default: 8.
        dropout     (float): Dropout probability. Default: 0.1.
        sign_dict   (SignDictionary | None): Pre-loaded sign dictionary for
                    retrieval-enhanced generation.  None disables retrieval.
    """

    def __init__(
        self,
        mbart_path: str,
        num_codes: int = 512,
        hidden_dim: int = 1024,
        num_decoder_layers: int = 6,
        num_heads: int = 8,
        dropout: float = 0.1,
        sign_dict: Optional[SignDictionary] = None,
    ) -> None:
        super().__init__()
        self.num_codes = num_codes
        self.bos_id: int = num_codes       # BOS / EOS token id

        # mBart encoder (multilingual Seq2Seq pre-trained model)
        # We only use the *encoder* part; the decoder is our custom MultiHead one.
        mbart = MBartModel.from_pretrained(mbart_path)
        self.text_encoder = mbart.encoder  # type: ignore[attr-defined]

        # Project mBart hidden size to our decoder hidden size if they differ.
        # mBart-large hidden size = 1024 which matches the default hidden_dim.
        mbart_hidden = self.text_encoder.config.d_model
        if mbart_hidden != hidden_dim:
            self.enc_proj: Optional[nn.Linear] = nn.Linear(mbart_hidden, hidden_dim)
        else:
            self.enc_proj = None

        # Multi-head sign token decoder
        self.decoder = MultiHeadSignDecoder(
            hidden_dim=hidden_dim,
            num_codes=num_codes,
            num_layers=num_decoder_layers,
            num_heads=num_heads,
            dropout=dropout,
        )

        # Optional sign dictionary for retrieval-enhanced generation
        self.sign_dict = sign_dict

        # Codebook embeddings reused for retrieval signal projection
        # Shape: (num_codes, hidden_dim)
        self.retrieval_proj = nn.Linear(hidden_dim * 3, hidden_dim)

    # ------------------------------------------------------------------
    # Text encoding
    # ------------------------------------------------------------------

    def encode_text(
        self,
        input_ids: Tensor,
        attention_mask: Optional[Tensor] = None,
    ) -> Tensor:
        """
        Encode tokenised text through the mBart encoder.

        Args:
            input_ids:      Token IDs ``(B, S)`` from MBartTokenizer.
            attention_mask: Boolean mask ``(B, S)`` — 1 = real token.

        Returns:
            Encoder last hidden states ``(B, S, hidden_dim)``.
        """
        encoder_output = self.text_encoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
        )
        hidden = encoder_output.last_hidden_state  # (B, S, mbart_hidden)
        if self.enc_proj is not None:
            hidden = self.enc_proj(hidden)
        return hidden  # (B, S, hidden_dim)

    # ------------------------------------------------------------------
    # Retrieval augmentation
    # ------------------------------------------------------------------

    def get_retrieval_embeds(
        self,
        words: Optional[List[str]],
        tgt_len: int,
        device: torch.device,
    ) -> Optional[Tensor]:
        """
        Fetch and aggregate sign embeddings from the dictionary.

        If no words are provided or no sign dictionary is loaded, returns None.

        The retrieved token sequences from all matched words are averaged into a
        single embedding per body part, then the three parts are concatenated
        and projected down to ``hidden_dim``.  The result is broadcast to a
        sequence of length ``tgt_len`` to match the decoder input.

        Args:
            words:   Content words to retrieve signs for.
            tgt_len: Target sequence length (decoder input length).
            device:  Computation device.

        Returns:
            Retrieval embedding ``(1, tgt_len, hidden_dim)`` or None.
        """
        if self.sign_dict is None or not words:
            return None

        retrieved = self.sign_dict.retrieve(words)

        # Check whether any word was found in the dictionary
        has_any = any(len(retrieved[p]) > 0 for p in SignDictionary.PARTS)
        if not has_any:
            return None

        # Average codebook embeddings across retrieved tokens per part
        part_embeds: List[Tensor] = []
        for part in SignDictionary.PARTS:
            tensors = retrieved[part]
            if tensors:
                # Stack tokens and average
                combined = torch.cat(tensors, dim=0).to(device)  # (N_tokens,)
                # Look up codebook embeddings from the relevant quantizer
                # We use the decoder's right-hand embed as a proxy codebook
                # (all share num_codes vocabulary; each is projected to hidden_dim)
                embed_table = getattr(self.decoder, f"embed_{part[:2]}", self.decoder.embed_rh)
                avg_emb = embed_table(combined).mean(dim=0)  # (hidden_dim,)
            else:
                avg_emb = torch.zeros(self.decoder.hidden_dim, device=device)
            part_embeds.append(avg_emb)

        # Concatenate [rh_emb; lh_emb; ub_emb] and project to hidden_dim
        concat = torch.cat(part_embeds, dim=0).unsqueeze(0)  # (1, 3*hidden_dim)
        projected = self.retrieval_proj(concat)             # (1, hidden_dim)

        # Broadcast to all decoder time steps: (1, tgt_len, hidden_dim)
        retrieval_embeds = projected.unsqueeze(1).expand(1, tgt_len, -1)
        return retrieval_embeds

    # ------------------------------------------------------------------
    # Loss computation (training)
    # ------------------------------------------------------------------

    def compute_loss(
        self,
        rh_ids: Tensor,
        lh_ids: Tensor,
        ub_ids: Tensor,
        enc_hidden: Tensor,
        enc_mask: Optional[Tensor] = None,
        retrieval_embeds: Optional[Tensor] = None,
    ) -> Tensor:
        """
        Teacher-forced cross-entropy loss across all three body-part heads.

        The input to the decoder is the target token sequence shifted right
        (prepend BOS), and the target is the original token sequence.

        Args:
            rh_ids:          Right-hand token IDs ``(B, T)``.
            lh_ids:          Left-hand token IDs  ``(B, T)``.
            ub_ids:          Upper-body token IDs ``(B, T)``.
            enc_hidden:      mBart encoder output ``(B, S, hidden_dim)``.
            enc_mask:        Encoder padding mask ``(B, S)`` (bool). Optional.
            retrieval_embeds: Retrieved embeddings ``(B, T-1, hidden_dim)``.
                             Optional.

        Returns:
            Scalar average cross-entropy loss across the three heads.
        """
        B, T = rh_ids.shape
        bos = torch.full((B, 1), self.bos_id, dtype=torch.long, device=rh_ids.device)

        # Shift right: decoder input = [BOS, token_0, ..., token_{T-2}]
        rh_in = torch.cat([bos, rh_ids[:, :-1]], dim=1)  # (B, T)
        lh_in = torch.cat([bos, lh_ids[:, :-1]], dim=1)
        ub_in = torch.cat([bos, ub_ids[:, :-1]], dim=1)

        # Forward through decoder
        logits_rh, logits_lh, logits_ub = self.decoder(
            rh_in, lh_in, ub_in,
            encoder_hidden=enc_hidden,
            encoder_mask=enc_mask,
            retrieval_embeds=retrieval_embeds,
        )  # each (B, T, num_codes)

        # Cross-entropy targets are the original (non-shifted) token sequences
        def _ce(logits: Tensor, targets: Tensor) -> Tensor:
            # logits: (B, T, C), targets: (B, T)
            return F.cross_entropy(
                logits.reshape(-1, self.num_codes),
                targets.reshape(-1),
            )

        loss_rh = _ce(logits_rh, rh_ids)
        loss_lh = _ce(logits_lh, lh_ids)
        loss_ub = _ce(logits_ub, ub_ids)

        return (loss_rh + loss_lh + loss_ub) / 3.0

    # ------------------------------------------------------------------
    # Inference (autoregressive generation)
    # ------------------------------------------------------------------

    @torch.no_grad()
    def generate(
        self,
        input_ids: Tensor,
        attention_mask: Optional[Tensor] = None,
        words: Optional[List[str]] = None,
        max_len: int = 200,
    ) -> Dict[str, Tensor]:
        """
        Greedy autoregressive decoding for all three body-part token streams.

        Decoding continues until all three heads predict the EOS token (same id
        as BOS) or ``max_len`` steps are reached.

        Args:
            input_ids:       Tokenised text ``(1, S)`` (single sample).
            attention_mask:  Text token mask ``(1, S)``.
            words:           Optional word list for retrieval augmentation.
            max_len:         Maximum number of generated frames. Default: 200.

        Returns:
            Dict with keys ``"right_hand"``, ``"left_hand"``, ``"upper_body"``
            mapping to 1-D integer tensors of the generated token indices
            (BOS/EOS stripped from the output).
        """
        device = input_ids.device

        # Encode input text once
        enc_hidden = self.encode_text(input_ids, attention_mask)  # (1, S, D)

        # Encoder padding mask: True where tokens are *padding*
        enc_key_padding = (
            (attention_mask == 0) if attention_mask is not None else None
        )

        # Initialise decoder sequences with BOS
        rh_seq = [self.bos_id]
        lh_seq = [self.bos_id]
        ub_seq = [self.bos_id]

        for step in range(max_len):
            rh_in = torch.tensor([rh_seq], dtype=torch.long, device=device)
            lh_in = torch.tensor([lh_seq], dtype=torch.long, device=device)
            ub_in = torch.tensor([ub_seq], dtype=torch.long, device=device)

            T = rh_in.shape[1]

            # Optionally project retrieval embeddings to current target length
            ret_emb = self.get_retrieval_embeds(words, T, device)

            logits_rh, logits_lh, logits_ub = self.decoder(
                rh_in, lh_in, ub_in,
                encoder_hidden=enc_hidden,
                encoder_mask=enc_key_padding,
                retrieval_embeds=ret_emb,
            )

            # Greedy: take the argmax at the *last* position
            next_rh = int(logits_rh[0, -1].argmax())
            next_lh = int(logits_lh[0, -1].argmax())
            next_ub = int(logits_ub[0, -1].argmax())

            # Stop when all heads predict EOS
            if next_rh == self.bos_id and next_lh == self.bos_id and next_ub == self.bos_id:
                break

            rh_seq.append(next_rh)
            lh_seq.append(next_lh)
            ub_seq.append(next_ub)

        # Strip the leading BOS from each sequence before returning
        return {
            "right_hand": torch.tensor(rh_seq[1:], dtype=torch.long, device=device),
            "left_hand":  torch.tensor(lh_seq[1:], dtype=torch.long, device=device),
            "upper_body": torch.tensor(ub_seq[1:], dtype=torch.long, device=device),
        }


# ---------------------------------------------------------------------------
# Quick sanity check (no real model weights required)
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    """
    Lightweight sanity check using random tensors.
    Does NOT require real mBart weights — only validates shapes and forward pass.
    """
    import torch

    print("=== SOKE Sanity Check (random tensors, no real weights) ===")

    # Mock the Multi-Head Decoder in isolation (no mBart needed)
    decoder = MultiHeadSignDecoder(
        hidden_dim=64,   # tiny for speed
        num_codes=16,
        num_layers=2,
        num_heads=4,
        dropout=0.0,
    )
    decoder.eval()

    B, T_enc, T_dec = 2, 10, 8
    enc_hidden = torch.randn(B, T_enc, 64)
    rh_ids = torch.randint(0, 16, (B, T_dec))
    lh_ids = torch.randint(0, 16, (B, T_dec))
    ub_ids = torch.randint(0, 16, (B, T_dec))

    with torch.no_grad():
        logits_rh, logits_lh, logits_ub = decoder(rh_ids, lh_ids, ub_ids, enc_hidden)

    print(f"  logits_rh shape: {tuple(logits_rh.shape)}")  # (B, T_dec, num_codes)
    print(f"  logits_lh shape: {tuple(logits_lh.shape)}")
    print(f"  logits_ub shape: {tuple(logits_ub.shape)}")
    print("MultiHeadSignDecoder shapes OK.")
    print(
        "NOTE: Full SOKEModel requires mBart weights at runtime "
        "(load via 'mbart_path' argument)."
    )
