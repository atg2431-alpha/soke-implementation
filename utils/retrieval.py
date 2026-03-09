"""
Sign Dictionary Retrieval Utilities.

Paper: Section 3.3 — "Retrieval-Enhanced Generation".

Concept
-------
SOKE optionally conditions generation on word-level sign tokens retrieved from
a pre-built sign dictionary.  For each content word in the input sentence, the
dictionary returns the corresponding sign token sequence (extracted by the
trained DeTok tokenizer from a word-level sign video clip).  These retrieved
tokens act as soft guidance, anchoring the generated sign to known reference
motions and improving lexical faithfulness.

The sign dictionary is built once (offline) using ``scripts/prepare_dict.py``
and stored as a pickle file.  At inference time, it is loaded into the
:class:`SignDictionary` (defined in ``models/generator/soke.py``) or used
via the :class:`RetrievalAugmentor` wrapper below.
"""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Dict, List, Optional

import torch
from torch import Tensor


# ---------------------------------------------------------------------------
# Build sign dictionary from video data
# ---------------------------------------------------------------------------


def build_sign_dictionary(
    video_dir: str,
    tokenizer_model,
    output_path: str,
) -> None:
    """
    Build a sign dictionary by encoding word-level sign videos with DeTok.

    The dictionary maps each word to a dict of per-body-part token sequences.
    The sign dictionary is the backbone of retrieval-enhanced generation:
    during training and inference, content words in the input text are looked
    up and their token sequences are used to condition the generator.

    Expected ``video_dir`` layout::

        video_dir/
            hello/
                clip_001.npy     # (T, 153) SMPL-X pose of the sign "hello"
                clip_002.npy
            goodbye/
                clip_001.npy
            ...

    For each word, all available clips are encoded and averaged to produce a
    single representative token sequence.

    Args:
        video_dir:        Path to directory with word-level sign video clips
                          (as ``.npy`` SMPL-X pose files).
        tokenizer_model:  Trained :class:`DecoupledTokenizer` instance (eval mode).
        output_path:      Where to save the resulting ``sign_dict.pkl``.
    """
    import numpy as np

    video_dir_path = Path(video_dir)
    output_path_p = Path(output_path)
    output_path_p.parent.mkdir(parents=True, exist_ok=True)

    sign_dict: Dict[str, Dict[str, Tensor]] = {}

    word_dirs = sorted([d for d in video_dir_path.iterdir() if d.is_dir()])
    print(f"Found {len(word_dirs)} word directories in {video_dir_path}")

    tokenizer_model.eval()
    with torch.no_grad():
        for word_dir in word_dirs:
            word = word_dir.name.lower()
            clip_files = sorted(word_dir.glob("*.npy"))
            if not clip_files:
                continue

            all_indices: Dict[str, List[Tensor]] = {
                "right_hand": [],
                "left_hand": [],
                "upper_body": [],
            }

            for clip_file in clip_files:
                pose_np = np.load(str(clip_file)).astype(np.float32)  # (T, 153)
                pose_t = torch.from_numpy(pose_np).unsqueeze(0)       # (1, T, 153)

                # Encode to discrete token indices
                indices = tokenizer_model.encode(pose_t)  # {part: (1, T)}
                for part, idx in indices.items():
                    all_indices[part].append(idx.squeeze(0))  # (T,)

            # Use the first clip's token sequence as the representative entry
            sign_dict[word] = {
                part: all_indices[part][0]
                for part in all_indices
                if all_indices[part]
            }

    with open(output_path_p, "wb") as f:
        pickle.dump(sign_dict, f)

    print(f"Sign dictionary with {len(sign_dict)} entries saved to {output_path_p}")


# ---------------------------------------------------------------------------
# Retrieval Augmentor
# ---------------------------------------------------------------------------


class RetrievalAugmentor:
    """
    High-level wrapper around a :class:`SignDictionary` for batched retrieval.

    At inference time, content words from the input text are retrieved and
    their codebook embeddings are looked up and projected to a conditioning
    signal that is added to the decoder input.

    Args:
        sign_dict_path (str | Path): Path to ``sign_dict.pkl``.
    """

    def __init__(self, sign_dict_path: str | Path) -> None:
        from models.generator.soke import SignDictionary  # local import avoids circular

        self.sign_dict = SignDictionary().load(sign_dict_path)

    def augment(
        self,
        words: List[str],
        codebook_embeddings: Dict[str, Tensor],
        device: torch.device,
    ) -> Optional[Tensor]:
        """
        Build a retrieval conditioning embedding from matched words.

        For each matched word the per-part token sequences are converted to
        codebook embeddings and summed.  The resulting embedding is the mean
        over all matched words and serves as an additive conditioning signal
        for the decoder.

        Args:
            words:               Content words from the input text.
            codebook_embeddings: Dict mapping part name → codebook weight
                                 tensor ``(num_codes, hidden_dim)`` from the
                                 trained DeTok quantizers.
            device:              Computation device.

        Returns:
            Conditioning tensor ``(1, hidden_dim)`` or None if no words found.
        """
        retrieved = self.sign_dict.retrieve(words)
        parts = list(codebook_embeddings.keys())

        part_embeds: List[Tensor] = []
        found_any = False

        for part in parts:
            tokens_list = retrieved.get(part, [])
            if not tokens_list or part not in codebook_embeddings:
                # Use zero embedding for this part
                hidden_dim = codebook_embeddings[part].shape[1]
                part_embeds.append(torch.zeros(hidden_dim, device=device))
                continue

            found_any = True
            cb = codebook_embeddings[part].to(device)  # (num_codes, hidden_dim)
            # Average embeddings over all retrieved tokens for this part
            token_embeds = [cb[tok.to(device)].mean(dim=0) for tok in tokens_list]
            part_embeds.append(torch.stack(token_embeds).mean(dim=0))

        if not found_any:
            return None

        # Concatenate all part embeddings into a single vector
        combined = torch.cat(part_embeds, dim=0).unsqueeze(0)  # (1, D*num_parts)
        return combined
