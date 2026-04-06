"""Tensor manipulation utilities for ComfyUI-CES.

This module provides helper functions for padding tensors, handling conditioning
metadata, and other tensor operations commonly needed by conditioning manipulation nodes.
"""

import torch
import torch.nn.functional as F


def pad_tensor(t: torch.Tensor | None, target_len: int) -> torch.Tensor | None:
    """Pad tensor to target length along sequence dimension (dim 1).

    Used to align conditioning tensors of different sequence lengths before
    performing mathematical operations on them.

    Args:
        t: Input tensor of shape [B, L, D] where L is sequence length, or None
        target_len: Target sequence length to pad to

    Returns:
        Padded tensor of shape [B, target_len, D], or None if input was None

    Example:
        >>> t = torch.randn(1, 77, 768)  # CLIP embedding
        >>> padded = pad_tensor(t, 154)  # Pad to T5 length
        >>> padded.shape
        torch.Size([1, 154, 768])
    """
    if t is None:
        return None

    current_len = t.shape[1]
    if current_len < target_len:
        diff = target_len - current_len
        # F.pad pads from last dimension backwards
        # For (B, L, D): (0, 0, 0, diff) pads L dimension at the end
        return F.pad(t, (0, 0, 0, diff), "constant", 0)

    return t


def pad_mask(mask: torch.Tensor | None, target_len: int) -> torch.Tensor | None:
    """Pad attention mask to target length.

    Attention masks indicate which tokens are real vs padding. When combining
    conditionings of different lengths, masks must be padded to match.

    Args:
        mask: Attention mask tensor, or None
        target_len: Target length to pad to

    Returns:
        Padded mask, or None if input was None
    """
    if mask is None:
        return None

    current_len = mask.shape[-1]
    if current_len < target_len:
        diff = target_len - current_len
        # Pad at the end with zeros
        return F.pad(mask, (0, diff), "constant", 0)

    return mask


def get_metadata_tensor(
    conditioning_dict: dict | None, key: str
) -> torch.Tensor | None:
    """Safely extract a tensor from conditioning metadata dict.

    Conditioning metadata dicts may contain:
    - "pooled_output": Pooled CLIP representation
    - "attention_mask": Token attention mask
    - "conditioning_lyrics": Additional conditioning (e.g., from T5)

    Args:
        conditioning_dict: Metadata dictionary from a conditioning entry
        key: Key to extract (e.g., "pooled_output", "attention_mask")

    Returns:
        The tensor value if found, otherwise None
    """
    if conditioning_dict is None or not isinstance(conditioning_dict, dict):
        return None

    return conditioning_dict.get(key, None)


def copy_metadata_with_updates(
    src_dict: dict,
    pooled_result: torch.Tensor | None = None,
    mask_result: torch.Tensor | None = None,
    lyrics_result: torch.Tensor | None = None,
) -> dict:
    """Copy metadata dict and update with new tensor values.

    When modifying conditioning tensors, the corresponding metadata must also
    be updated (e.g., pooled_output should reflect the operation applied to
    the main conditioning tensor).

    Args:
        src_dict: Source metadata dictionary to copy
        pooled_result: New pooled_output tensor, or None to keep original
        mask_result: New attention_mask tensor, or None to keep original
        lyrics_result: New conditioning_lyrics tensor, or None to keep original

    Returns:
        New metadata dict with updates applied
    """
    if not isinstance(src_dict, dict):
        src_dict = {}

    out_dict = src_dict.copy()

    if pooled_result is not None:
        out_dict["pooled_output"] = pooled_result

    if mask_result is not None:
        out_dict["attention_mask"] = mask_result

    if lyrics_result is not None:
        out_dict["conditioning_lyrics"] = lyrics_result

    return out_dict
