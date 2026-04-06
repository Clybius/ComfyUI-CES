# ComfyUI-CES (Conditioning Enhancement Suite)

Advanced conditioning manipulation nodes for ComfyUI using the V3 API.

## Overview

ComfyUI-CES provides sophisticated conditioning manipulation nodes that operate on embeddings **before** inference. Unlike guidance-based methods that modify model behavior during sampling, CES nodes directly manipulate the conditioning tensors that feed into the model.

## Nodes

### CES Conditioning Formula

Apply mathematical formulas to combine and manipulate conditioning embeddings.

**Inputs:**
- `conditioning_a` (required): Base conditioning (referenced as 'a' in formula)
- `formula` (required): Mathematical expression using variables a, b, c
- `conditioning_b` (optional): Second conditioning (referenced as 'b')
- `conditioning_c` (optional): Third conditioning (referenced as 'c')

**Formula Examples:**
- `"2 * a - b"` - Extrapolate from a away from b
- `"(a + b) / 2"` - Average two conditionings
- `"a + 0.5 * (b - c)"` - Blend difference between b and c into a
- `"3 * a - b - c"` - Emphasize a while subtracting b and c
- Also supports PyTorch tensor operations (.norm, .clamp, .std, .mean, etc.)

**Output:** Modified conditioning result

### CES Conditioning SVD Enhancer

Enhance conditioning using Singular Value Decomposition to merge features from multiple conditioning sources.

**Inputs:**
- `conditioning_a` (required): Base conditioning to enhance
- `conditioning_b` (required): Source of additional features
- `conditioning_c` (required): Neutral/reference conditioning
- `strength_s` (default 0.0): Strength for singular value (magnitude) perturbation
- `strength_v` (default 1.0): Strength for semantic vector perturbation

**How it works:**
1. Computes deltas from the neutral conditioning (C)
2. Performs SVD on both deltas to decompose into magnitude and structure
3. Merges singular values (strength_s controls magnitude blending) (Magnitude)
4. Merges right singular vectors (strength_v controls structure blending) (Semantic)
5. Reconstructs enhanced conditioning

**Output:** Enhanced conditioning result

## Installation

1. Clone this repository into your ComfyUI custom_nodes folder:
   ```bash
   cd ComfyUI/custom_nodes
   git clone https://github.com/username/ComfyUI-CES.git
   ```

2. Restart ComfyUI

3. The nodes will appear under the `CES/conditioning` category in the node menu

## Usage Examples

### Simple Formula

```
[CLIP Text Encode] --+--> [CES Conditioning Formula] --> [KSampler]
                     |         formula: "2*a - b"
[CLIP Text Encode] --+
```

Use this to extrapolate from the first prompt away from the second.

### SVD Enhancement

```
[Base Text Conditioning] -------------> [CES Conditioning SVD Enhancer] --> [KSampler]
[Direction Conditioning] ------------->+
[Opposite-Direction Conditioning] ---->+
```

Use this to inject style characteristics from one prompt into another.

## Requirements

- ComfyUI with V3 API support
- Python >= 3.10
- PyTorch (included with ComfyUI)

## Architecture

CES uses a modular architecture similar to ComfyUI-GES:

- `common/`: Shared utilities for tensor padding, metadata handling, and formula evaluation
- `nodes/`: Individual node implementations
- V3 API: Modern `io.ComfyNode` base class with `define_schema()`

## License

MIT License

## Credits

Based on conditioning manipulation concepts from ClybsEmbeddingEditor, reimplemented using the ComfyUI V3 API with a clean, modular architecture inspired by ComfyUI-GES.
