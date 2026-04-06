"""ConditioningSVDEnhancer node for ComfyUI-CES.

Enhance conditioning using Singular Value Decomposition to merge features
from multiple conditioning sources with fine-grained control.
"""

import torch
from comfy_api.latest import io
from typing_extensions import override

from ..common import (
    pad_tensor,
    pad_mask,
    get_metadata_tensor,
    copy_metadata_with_updates,
)


class ConditioningSVDEnhancer(io.ComfyNode):
    """
    Enhance conditioning using Singular Value Decomposition (SVD).

    This node performs advanced conditioning enhancement by decomposing the
    differences between three conditioning inputs and selectively merging their
    characteristics:

    - conditioning_a: Base conditioning to enhance
    - conditioning_b: Source of additional features to inject
    - conditioning_c: Neutral/reference conditioning

    Mathematical approach:
    1. Compute deltas: delta_a = A - C, delta_b = B - C
    2. Apply SVD to both deltas: U, S, Vh = svd(delta)
    3. Merge singular values: S_merged = S_a + (S_b * strength_s)
    4. Merge right singular vectors: Vh_merged = Vh_a + Vh_b * strength_v
    5. Reconstruct: result = C + U_a @ diag(S_merged) @ Vh_merged

    Parameters:
    - strength_s: Controls how much of B's magnitude (singular values) is added
    - strength_v: Controls how much of B's semantic structure (Vh vectors) is added

    This allows precise control over which aspects of conditioning_b are merged
    into conditioning_a, enabling sophisticated conditioning manipulation.
    """

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="CES_ConditioningSVDEnhancer",
            display_name="CES Conditioning SVD Enhancer",
            category="CES/conditioning",
            description="Enhance conditioning using Singular Value Decomposition to merge features from multiple sources",
            inputs=[
                io.Conditioning.Input(
                    "conditioning_a",
                    tooltip="Base conditioning to enhance (A in the SVD merge)",
                ),
                io.Conditioning.Input(
                    "conditioning_b",
                    tooltip="Source of additional features (B in the SVD merge)",
                ),
                io.Conditioning.Input(
                    "conditioning_c",
                    tooltip="Neutral/reference conditioning (C in the SVD merge)",
                ),
                io.Float.Input(
                    "strength_s",
                    default=0.0,
                    min=-10.0,
                    max=10.0,
                    step=0.01,
                    tooltip="Strength for singular value (magnitude) perturbation. Higher = more of B's magnitude.",
                ),
                io.Float.Input(
                    "strength_v",
                    default=1.0,
                    min=-10.0,
                    max=10.0,
                    step=0.01,
                    tooltip="Strength for semantic vector (Vh) perturbation. Higher = more of B's structure.",
                ),
            ],
            outputs=[
                io.Conditioning.Output(tooltip="Enhanced conditioning result"),
            ],
        )

    @classmethod
    def execute(
        cls,
        conditioning_a: list,
        conditioning_b: list,
        conditioning_c: list,
        strength_s: float,
        strength_v: float,
    ) -> io.NodeOutput:
        """
        Execute SVD-based conditioning enhancement.

        Args:
            conditioning_a: Base conditioning to enhance
            conditioning_b: Source of additional features
            conditioning_c: Neutral/reference conditioning
            strength_s: Strength for singular value perturbation (magnitude)
            strength_v: Strength for semantic vector (Vh) perturbation

        Returns:
            Enhanced conditioning after SVD merge
        """
        out = []

        # Iterate over conditioning entries (batch processing support)
        for i, (t_a, d_a) in enumerate(conditioning_a):
            t_b = None
            t_c = None
            d_b = None
            d_c = None

            # Get corresponding entries from conditioning_b
            if i < len(conditioning_b):
                t_b = conditioning_b[i][0]
                d_b = conditioning_b[i][1]
            else:
                t_b = conditioning_b[-1][0]
                d_b = conditioning_b[-1][1]

            # Get corresponding entries from conditioning_c
            if i < len(conditioning_c):
                t_c = conditioning_c[i][0]
                d_c = conditioning_c[i][1]
            else:
                t_c = conditioning_c[-1][0]
                d_c = conditioning_c[-1][1]

            # Determine max sequence length and pad all tensors
            max_len = max(t_a.shape[1], t_b.shape[1], t_c.shape[1])

            t_a_padded = pad_tensor(t_a, max_len)
            t_b_padded = pad_tensor(t_b, max_len)
            t_c_padded = pad_tensor(t_c, max_len)

            # Compute deltas from conditioning_c
            delta_a = t_a_padded - t_c_padded
            delta_b = t_b_padded - t_c_padded

            # SVD generally requires float32 or float64 for numerical stability
            orig_dtype = delta_a.dtype
            delta_a_f32 = delta_a.to(torch.float32)
            delta_b_f32 = delta_b.to(torch.float32)

            result_tensor = None

            try:
                # Calculate SVD for both deltas
                # full_matrices=False returns compact decomposition
                U_a, S_a, Vh_a = torch.linalg.svd(delta_a_f32, full_matrices=False)
                U_b, S_b, Vh_b = torch.linalg.svd(delta_b_f32, full_matrices=False)

                # Merge A's singular values with B's
                # strength_s controls how much of B's magnitude is added
                S_merged = S_a + (S_b * strength_s)

                # Merge A's semantic vectors (Vh_a) with B's semantics (Vh_b)
                # strength_v controls how much of B's structure is added
                Vh_merged = Vh_a + Vh_b * strength_v

                # Reconstruct merged delta using A's U vectors, merged S, and merged Vh
                S_diag = torch.diag_embed(S_merged)
                merged = U_a @ S_diag @ Vh_merged

                # Convert back to original dtype and add to C
                merged = merged.to(orig_dtype)
                result_tensor = t_c_padded + merged

            except Exception as e:
                # Fallback to simple weighted addition if SVD fails
                print(f"[ConditioningSVDEnhancer] SVD Error: {e}")
                print(f"[ConditioningSVDEnhancer] Falling back to simple addition")
                result_tensor = t_a_padded + (delta_b * strength_s)

            # Handle pooled_output - apply simplified SVD-inspired operation
            pooled_a = get_metadata_tensor(d_a, "pooled_output")
            pooled_b = get_metadata_tensor(d_b, "pooled_output")
            pooled_c = get_metadata_tensor(d_c, "pooled_output")
            pooled_result = None

            if pooled_a is not None and pooled_c is not None:
                # Simplified operation: delta_a + delta_b * strength_s + c
                delta_pooled_a = pooled_a - pooled_c
                if pooled_b is not None:
                    delta_pooled_b = pooled_b - pooled_c
                    pooled_result = (
                        pooled_c + delta_pooled_a + (delta_pooled_b * strength_s)
                    )
                else:
                    pooled_result = pooled_a
            elif pooled_a is not None:
                pooled_result = pooled_a

            # Handle attention_mask - pad to match new sequence length
            mask_a = get_metadata_tensor(d_a, "attention_mask")
            mask_result = pad_mask(mask_a, max_len)

            # Handle conditioning_lyrics - apply simplified operation
            lyrics_a = get_metadata_tensor(d_a, "conditioning_lyrics")
            lyrics_b = get_metadata_tensor(d_b, "conditioning_lyrics")
            lyrics_c = get_metadata_tensor(d_c, "conditioning_lyrics")
            lyrics_result = None

            if lyrics_a is not None and lyrics_c is not None:
                delta_lyrics_a = lyrics_a - lyrics_c
                if lyrics_b is not None:
                    delta_lyrics_b = lyrics_b - lyrics_c
                    lyrics_result = (
                        lyrics_c + delta_lyrics_a + (delta_lyrics_b * strength_s)
                    )
                else:
                    lyrics_result = lyrics_a
            elif lyrics_a is not None:
                lyrics_result = lyrics_a

            # Build output with updated metadata
            out_dict = copy_metadata_with_updates(
                d_a, pooled_result, mask_result, lyrics_result
            )
            out.append([result_tensor, out_dict])

        return io.NodeOutput(out)
