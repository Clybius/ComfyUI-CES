"""ConditioningFormula node for ComfyUI-CES.

Apply mathematical formulas to combine and manipulate conditioning embeddings.
Supports formulas with variables a, b, c referencing up to 3 input conditionings.
"""

import torch
from comfy_api.latest import io
from typing_extensions import override

from ..common import (
    pad_tensor,
    pad_mask,
    get_metadata_tensor,
    copy_metadata_with_updates,
    execute_formula_on_pooled,
    safe_eval_formula,
)


class ConditioningFormula(io.ComfyNode):
    """
    Apply mathematical formulas to combine conditioning embeddings.

    This node allows you to write mathematical expressions that combine multiple
    conditioning inputs. Use variable names 'a', 'b', and 'c' to reference the
    three input conditionings in your formula.

    Supported operations and functions:
    - Arithmetic: +, -, *, /, //, %, **
    - Functions: min, max, abs, pow, sqrt, ceil, floor

    Common formulas:
    - "2 * a - b" - Extrapolate from conditioning_a away from conditioning_b
    - "(a + b) / 2" - Average two conditionings
    - "a + 0.5 * (b - c)" - Blend difference between b and c into a
    - "3 * a - b - c" - Emphasize a while subtracting b and c
    - "sqrt(abs(a - b))" - Square root of the absolute difference

    The formula is applied to:
    1. Main conditioning tensor
    2. pooled_output metadata (if present)
    3. conditioning_lyrics metadata (if present)

    All tensors are automatically padded to the same sequence length before
    operations are performed.
    """

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="CES_ConditioningFormula",
            display_name="CES Conditioning Formula",
            category="CES/conditioning",
            description="Apply mathematical formulas to combine conditioning embeddings",
            inputs=[
                io.Conditioning.Input(
                    "conditioning_a",
                    tooltip="Base conditioning (referenced as variable 'a' in formula)",
                ),
                io.String.Input(
                    "formula",
                    default="2 * a - b",
                    multiline=False,
                    tooltip="Formula using variables a, b, c. Supports standard operators and functions like abs, min, max, sqrt, pow, ceil, floor. Examples: '2*a-b', 'sqrt(abs(a-b))'",
                ),
                io.Conditioning.Input(
                    "conditioning_b",
                    optional=True,
                    tooltip="Optional conditioning (referenced as variable 'b' in formula)",
                ),
                io.Conditioning.Input(
                    "conditioning_c",
                    optional=True,
                    tooltip="Optional conditioning (referenced as variable 'c' in formula)",
                ),
            ],
            outputs=[
                io.Conditioning.Output(
                    tooltip="Modified conditioning result from formula evaluation"
                ),
            ],
        )

    @classmethod
    def execute(
        cls,
        conditioning_a: list,
        formula: str,
        conditioning_b: list | None = None,
        conditioning_c: list | None = None,
    ) -> io.NodeOutput:
        """
        Execute formula on conditioning inputs.

        Args:
            conditioning_a: Primary conditioning (variable 'a')
            formula: Mathematical expression using variables a, b, c
            conditioning_b: Optional second conditioning (variable 'b')
            conditioning_c: Optional third conditioning (variable 'c')

        Returns:
            Modified conditioning after applying formula
        """
        out = []

        # Iterate over conditioning entries (batch processing support)
        for i, (t_a, d_a) in enumerate(conditioning_a):
            t_b = None
            t_c = None
            d_b = None
            d_c = None

            # Get corresponding entry from conditioning_b
            if conditioning_b is not None:
                if i < len(conditioning_b):
                    t_b = conditioning_b[i][0]
                    d_b = conditioning_b[i][1]
                else:
                    # Use last entry if index exceeds length
                    t_b = conditioning_b[-1][0]
                    d_b = conditioning_b[-1][1]

            # Get corresponding entry from conditioning_c
            if conditioning_c is not None:
                if i < len(conditioning_c):
                    t_c = conditioning_c[i][0]
                    d_c = conditioning_c[i][1]
                else:
                    t_c = conditioning_c[-1][0]
                    d_c = conditioning_c[-1][1]

            # Determine max sequence length across all tensors
            max_len = t_a.shape[1]
            if t_b is not None:
                max_len = max(max_len, t_b.shape[1])
            if t_c is not None:
                max_len = max(max_len, t_c.shape[1])

            # Pad all tensors to match max length
            t_a = pad_tensor(t_a, max_len)
            t_b = pad_tensor(t_b, max_len)
            t_c = pad_tensor(t_c, max_len)

            # Prepare variables for formula evaluation
            local_vars = {"a": t_a, "b": t_b, "c": t_c}

            # Execute formula on main conditioning tensor
            try:
                result_tensor = safe_eval_formula(
                    formula, local_vars, t_a.device, t_a.dtype
                )
            except Exception as e:
                raise RuntimeError(
                    f"[ConditioningFormula] Error evaluating formula '{formula}': {e}"
                ) from e

            # Handle pooled_output - apply same formula
            pooled_a = get_metadata_tensor(d_a, "pooled_output")
            pooled_b = get_metadata_tensor(d_b, "pooled_output")
            pooled_c = get_metadata_tensor(d_c, "pooled_output")
            pooled_result = None

            if pooled_a is not None:
                local_vars_pooled = {
                    "a": pooled_a,
                    "b": pooled_b if pooled_b is not None else None,
                    "c": pooled_c if pooled_c is not None else None,
                }
                pooled_result = execute_formula_on_pooled(
                    formula, local_vars_pooled, pooled_a.device, pooled_a.dtype
                )

            # Handle attention_mask - pad to match new sequence length
            mask_a = get_metadata_tensor(d_a, "attention_mask")
            mask_result = pad_mask(mask_a, max_len)

            # Handle conditioning_lyrics - apply same formula
            lyrics_a = get_metadata_tensor(d_a, "conditioning_lyrics")
            lyrics_b = get_metadata_tensor(d_b, "conditioning_lyrics")
            lyrics_c = get_metadata_tensor(d_c, "conditioning_lyrics")
            lyrics_result = None

            if lyrics_a is not None:
                local_vars_lyrics = {
                    "a": lyrics_a,
                    "b": lyrics_b if lyrics_b is not None else None,
                    "c": lyrics_c if lyrics_c is not None else None,
                }
                lyrics_result = execute_formula_on_pooled(
                    formula, local_vars_lyrics, lyrics_a.device, lyrics_a.dtype
                )

            # Build output with updated metadata
            out_dict = copy_metadata_with_updates(
                d_a, pooled_result, mask_result, lyrics_result
            )
            out.append([result_tensor, out_dict])

        return io.NodeOutput(out)
