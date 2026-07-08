"""ConditioningConsensusBlend node for ComfyUI-CES."""

import torch
import comfy
from comfy_api.latest import io

from ..common import (
    evaluate_conditioning_consensus_blend,
    pad_mask,
    get_metadata_tensor,
    copy_metadata_with_updates,
)


class ConditioningConsensusBlend(io.ComfyNode):
    """
    Apply Consensus-Weighted Blending to merge multiple conditioning passes.

    Consensus blending aligns sequence elements in embedding space dynamically,
    filters random high-dimensional noise, and uses norm rescaling to preserve
    prompt activation energy.
    """

    @classmethod
    def define_schema(cls) -> io.Schema:
        autogrow_template = io.Autogrow.TemplatePrefix(
            io.Conditioning.Input("conditioning", optional=True),
            prefix="conditioning_",
            min=1,
            max=16
        )
        return io.Schema(
            node_id="CES_ConditioningConsensusBlend",
            display_name="CES Conditioning Consensus Blend",
            category="CES/conditioning",
            description="Align and blend multiple conditioning vectors using consensus-weighted calculations",
            inputs=[
                io.Combo.Input(
                    "blend_preset",
                    options=["custom", "baseline", "high_clarity", "smooth", "varied_merge", "diverse_concept", "high_diversity_concept"],
                    default="baseline",
                    tooltip="Preset configuration for Consensus-Weighted Blending. Set to 'custom' to use the manual parameter overrides below."
                ),
                io.Combo.Input(
                    "blend_method",
                    options=["linear", "consensus"],
                    default="consensus",
                    tooltip="Consensus aligns inputs dynamically and filters noise; linear performs simple averaging."
                ),
                io.Combo.Input(
                    "consensus_type",
                    options=["mean", "median"],
                    default="median",
                    tooltip="Median completely rejects up to 50% outlier passes. Mean provides smooth blending."
                ),
                io.Combo.Input(
                    "alignment_method",
                    options=["index", "similarity"],
                    default="similarity",
                    tooltip="Similarity matches tokens in the embedding space via cosine similarity. Index aligns dimensions sequentially."
                ),
                io.Float.Input("alignment_threshold", default=0.4, min=0.0, max=1.0, step=0.01, tooltip="Minimum similarity required to match two tokens under similarity alignment."),
                io.Float.Input("similarity_threshold", default=0.0, min=-1.0, max=1.0, step=0.01, tooltip="Prunes tokens from individual passes if similarity to the consensus representation falls below this limit."),
                io.Float.Input("power_alpha", default=2.0, min=0.0, max=10.0, step=0.1, tooltip="Soft-masking exponent. Higher values penalize outlying elements heavily."),
                io.Float.Input("diversity_beta", default=0.0, min=0.0, max=10.0, step=0.1, tooltip="Diversity exponent. Values > 0.0 damp overfitted features and boost unique details."),
                io.Boolean.Input("rescale_norm", default=True, tooltip="Rescales vector magnitudes to maintain prompt activation and prevent energy collapse."),
                io.Float.Input("global_scale", default=1.0, min=0.0, max=10.0, step=0.01, tooltip="Scaling factor applied to the final merged outputs."),
                io.Autogrow.Input("conditioning_inputs", template=autogrow_template),
            ],
            outputs=[
                io.Conditioning.Output(tooltip="Consolidated conditioning output")
            ]
        )

    @classmethod
    def execute(
        cls,
        blend_preset: str,
        blend_method: str,
        consensus_type: str,
        alignment_method: str,
        alignment_threshold: float,
        similarity_threshold: float,
        power_alpha: float,
        diversity_beta: float,
        rescale_norm: bool,
        global_scale: float,
        conditioning_inputs: dict | None = None,
    ) -> io.NodeOutput:

        if conditioning_inputs is None:
            conditioning_inputs = {}

        # Sort dynamic conditioning inputs by their integer suffix (conditioning_1, conditioning_2, etc.)
        def get_key_num(k: str) -> int:
            try:
                return int(k.split("_")[-1])
            except ValueError:
                return 0

        active_keys = sorted(
            [k for k, v in conditioning_inputs.items() if v is not None],
            key=get_key_num
        )
        active_conds = [conditioning_inputs[k] for k in active_keys]

        if not active_conds:
            raise ValueError("[ConditioningConsensusBlend] At least one conditioning input must be connected.")

        device = comfy.model_management.get_torch_device()
        out = []

        # Iterate over conditioning entries (handling batch dimension configurations)
        max_entries = max(len(c) for c in active_conds)
        for i in range(max_entries):
            sequence_tensors = []
            pooled_tensors = []
            last_metadata = None

            for cond in active_conds:
                entry_idx = min(i, len(cond) - 1)
                t_x, d_x = cond[entry_idx]

                sequence_tensors.append(t_x)
                pooled_tensors.append(get_metadata_tensor(d_x, "pooled_output"))
                last_metadata = d_x

            # Perform the consensus blending
            C_blended, P_blended = evaluate_conditioning_consensus_blend(
                sequence_tensors=sequence_tensors,
                pooled_tensors=pooled_tensors,
                blend_preset=blend_preset,
                blend_method=blend_method,
                consensus_type=consensus_type,
                alignment_method=alignment_method,
                alignment_threshold=alignment_threshold,
                similarity_threshold=similarity_threshold,
                power_alpha=power_alpha,
                diversity_beta=diversity_beta,
                rescale_norm=rescale_norm,
                global_scale=global_scale,
                device=device
            )

            # Keep attention masks padded correctly
            max_len = C_blended.shape[1]
            mask_a = get_metadata_tensor(last_metadata, "attention_mask")
            mask_result = pad_mask(mask_a, max_len)

            out_dict = copy_metadata_with_updates(
                last_metadata,
                pooled_result=P_blended,
                mask_result=mask_result
            )
            out.append([C_blended, out_dict])

        return io.NodeOutput(out)
