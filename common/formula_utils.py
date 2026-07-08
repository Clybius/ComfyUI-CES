"""Safe formula evaluation utilities for ComfyUI-CES.

This module provides utilities for safely evaluating mathematical formulas
on conditioning tensors. Formulas use restricted Python eval with only
basic arithmetic operations and tensor variables.
"""

import torch


def safe_eval_formula(
    formula: str,
    local_vars: dict[str, torch.Tensor],
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Execute a mathematical formula with restricted builtins.

    Uses Python's eval() with __builtins__ disabled for safety. Only allows
    basic arithmetic operations on the provided tensor variables.

    Supported operations:
    - Arithmetic: +, -, *, /, //, %, **
    - Functions: abs, min, max (when used as methods)
    - Variables: a, b, c (conditioning tensors)

    Args:
        formula: Mathematical expression as string (e.g., "2 * a - b")
        local_vars: Dictionary mapping variable names to tensors
        device: Target device for creating new tensors
        dtype: Target dtype for creating new tensors

    Returns:
        Result tensor from evaluating the formula

    Raises:
        ValueError: If formula contains invalid syntax or operations
        RuntimeError: If evaluation fails (e.g., shape mismatch)

    Example:
        >>> a = torch.randn(1, 77, 768)
        >>> b = torch.randn(1, 77, 768)
        >>> result = safe_eval_formula("2 * a - b", {"a": a, "b": b}, a.device, a.dtype)
    """
    try:
        allowed_builtins = {
            "min": torch.minimum,
            "max": torch.maximum,
            "abs": torch.abs,
            "pow": torch.pow,
            "sqrt": torch.sqrt,
            "ceil": torch.ceil,
            "floor": torch.floor,
        }
        result = eval(formula, {"__builtins__": allowed_builtins}, local_vars)

        # Convert to tensor if result is a scalar
        if not isinstance(result, torch.Tensor):
            result = torch.tensor(result, device=device, dtype=dtype)

        return result

    except SyntaxError as e:
        raise ValueError(f"Invalid formula syntax: {formula}") from e
    except NameError as e:
        raise ValueError(f"Unknown variable in formula: {formula}") from e
    except Exception as e:
        raise RuntimeError(f"Error evaluating formula '{formula}': {e}") from e


def execute_formula_on_pooled(
    formula: str,
    local_vars: dict[str, torch.Tensor],
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Execute a formula on pooled_output tensors with safe eval.

    Specialized version for pooled_output metadata. Substitutes None values
    with zeros of appropriate shape to ensure formula can be evaluated.

    Args:
        formula: Mathematical expression as string
        local_vars: Dictionary mapping variable names to tensors or None
        device: Target device
        dtype: Target dtype

    Returns:
        Result tensor from evaluating the formula

    Note:
        Variables that are None will be replaced with zero tensors matching
        the shape and device of the first non-None tensor in local_vars.
    """
    # Find a reference tensor for shape/device
    ref_tensor = None
    for v in local_vars.values():
        if v is not None:
            ref_tensor = v
            break

    if ref_tensor is None:
        raise ValueError("Cannot execute formula: all variables are None")

    # Substitute None values with zeros
    safe_vars = {}
    for key, value in local_vars.items():
        if value is None:
            safe_vars[key] = torch.zeros_like(ref_tensor)
        else:
            safe_vars[key] = value

    return safe_eval_formula(formula, safe_vars, device, dtype)
