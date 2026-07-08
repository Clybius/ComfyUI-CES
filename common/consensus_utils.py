"""Consensus-weighted blending utilities for ComfyUI-CES."""

import torch

def evaluate_conditioning_consensus_blend(
    sequence_tensors: list[torch.Tensor],
    pooled_tensors: list[torch.Tensor | None],
    blend_preset: str = "custom",
    blend_method: str = "consensus",
    consensus_type: str = "median",
    alignment_method: str = "similarity",
    alignment_threshold: float = 0.4,
    similarity_threshold: float = 0.0,
    power_alpha: float = 2.0,
    diversity_beta: float = 0.0,
    rescale_norm: bool = True,
    global_scale: float = 1.0,
    device: str = "cpu"
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """
    Performs consensus-weighted blending over a list of conditioning tensors.
    """
    if not sequence_tensors:
        raise ValueError("Sequence tensors list cannot be empty.")

    presets = {
        "baseline": {"method": "consensus", "type": "median", "align": "similarity", "alpha": 2.0, "thresh": 0.0, "beta": 0.0, "scale": 1.0, "norm": False},
        "high_clarity": {"method": "consensus", "type": "median", "align": "similarity", "alpha": 3.0, "thresh": 0.3, "beta": 0.0, "scale": 1.0, "norm": False},
        "smooth": {"method": "consensus", "type": "mean", "align": "similarity", "alpha": 1.5, "thresh": 0.0, "beta": 0.0, "scale": 1.0, "norm": False},
        "varied_merge": {"method": "consensus", "type": "median", "align": "similarity", "alpha": 2.0, "thresh": 0.0, "beta": 0.0, "scale": 0.7, "norm": True},
        "diverse_concept": {"method": "consensus", "type": "median", "align": "similarity", "alpha": 2.0, "thresh": 0.0, "beta": 1.0, "scale": 0.7, "norm": True},
        "high_diversity_concept": {"method": "consensus", "type": "median", "align": "similarity", "alpha": 2.0, "thresh": 0.0, "beta": 2.0, "scale": 0.7, "norm": True}
    }

    if blend_preset != "custom" and blend_preset in presets:
        p = presets[blend_preset]
        blend_method = p["method"]
        consensus_type = p["type"]
        alignment_method = p["align"]
        power_alpha = p["alpha"]
        similarity_threshold = p["thresh"]
        diversity_beta = p["beta"]
        rescale_norm = p["norm"]
        if global_scale == 1.0:
            global_scale = p["scale"]

    B = sequence_tensors[0].shape[0]
    D = sequence_tensors[0].shape[2]

    C_blended_list = []

    # Process batch dimension independently to support batch-size > 1
    for b in range(B):
        batch_tensors = [t[b].to(device=device, dtype=torch.float32) for t in sequence_tensors]

        if blend_method == "linear":
            max_len = max(t.shape[0] for t in batch_tensors)
            padded = []
            for t in batch_tensors:
                if t.shape[0] < max_len:
                    padding = torch.zeros((max_len - t.shape[0], D), device=device, dtype=t.dtype)
                    t = torch.cat([t, padding], dim=0)
                padded.append(t)
            stacked = torch.stack(padded, dim=0)
            merged_seq = torch.mean(stacked, dim=0)
            if global_scale != 1.0:
                merged_seq *= global_scale
            C_blended_list.append(merged_seq)
            continue

        if alignment_method == "similarity":
            # Reference tensor is the longest sequence
            ref_idx = max(range(len(batch_tensors)), key=lambda idx: batch_tensors[idx].shape[0])
            ref_tensor = batch_tensors[ref_idx]
            N_ref = ref_tensor.shape[0]

            ref_norm = torch.nn.functional.normalize(ref_tensor, p=2, dim=1)
            aligned_groups = [[] for _ in range(N_ref)]

            for idx, t in enumerate(batch_tensors):
                N_k = t.shape[0]
                if idx == ref_idx:
                    for i in range(N_ref):
                        aligned_groups[i].append(t[i])
                    continue

                t_norm = torch.nn.functional.normalize(t, p=2, dim=1)
                sim_matrix = torch.mm(ref_norm, t_norm.t())

                matched_tk_idx = [-1] * N_ref
                sim_matrix_tmp = sim_matrix.clone()

                # Vectorized bipartite greedy alignment
                for _ in range(min(N_ref, N_k)):
                    flat_idx = torch.argmax(sim_matrix_tmp)
                    max_val = sim_matrix_tmp.flatten()[flat_idx].item()

                    if max_val < alignment_threshold:
                        break

                    r_idx = flat_idx // N_k
                    c_idx = flat_idx % N_k

                    matched_tk_idx[r_idx.item()] = c_idx.item()

                    sim_matrix_tmp[r_idx, :] = -100.0
                    sim_matrix_tmp[:, c_idx] = -100.0

                for r_idx in range(N_ref):
                    matched_c = matched_tk_idx[r_idx]
                    if matched_c != -1:
                        aligned_groups[r_idx].append(t[matched_c])

            merged_seq = torch.zeros((N_ref, D), dtype=torch.float32, device=device)
            for r_idx in range(N_ref):
                row_tensors = aligned_groups[r_idx]
                if not row_tensors:
                    continue
                stacked = torch.stack(row_tensors, dim=0)

                if consensus_type == "median":
                    consensus = torch.median(stacked, dim=0).values
                else:
                    consensus = torch.mean(stacked, dim=0)

                stacked_norm = torch.nn.functional.normalize(stacked, p=2, dim=1)
                consensus_norm = torch.nn.functional.normalize(consensus, p=2, dim=0)
                similarities = torch.mv(stacked_norm, consensus_norm)

                row_weights = torch.zeros_like(similarities)
                mask = similarities >= similarity_threshold

                if mask.any():
                    if diversity_beta > 0.0:
                        row_weights[mask] = torch.pow(similarities[mask], power_alpha) * torch.pow(1.001 - similarities[mask], diversity_beta)
                    else:
                        row_weights[mask] = torch.pow(similarities[mask], power_alpha)
                    w_sum = row_weights.sum()
                    if w_sum > 0:
                        row_weights /= w_sum
                    else:
                        row_weights = torch.ones_like(similarities) / len(similarities)
                else:
                    row_weights = torch.ones_like(similarities) / len(similarities)

                merged_vec = (stacked * row_weights.unsqueeze(1)).sum(dim=0)

                if rescale_norm:
                    avg_norm = torch.norm(stacked, p=2, dim=1).mean()
                    merged_norm = torch.norm(merged_vec, p=2)
                    if merged_norm > 0:
                        merged_vec = (merged_vec / merged_norm) * avg_norm

                if global_scale != 1.0:
                    merged_vec *= global_scale
                merged_seq[r_idx] = merged_vec
            C_blended_list.append(merged_seq)
        else:
            # Index-based matching
            max_len = max(t.shape[0] for t in batch_tensors)
            merged_seq = torch.zeros((max_len, D), dtype=torch.float32, device=device)
            for i in range(max_len):
                row_tensors = []
                for t in batch_tensors:
                    if t.shape[0] > i:
                        row_tensors.append(t[i])
                if not row_tensors:
                    continue
                stacked = torch.stack(row_tensors, dim=0)

                if consensus_type == "median":
                    consensus = torch.median(stacked, dim=0).values
                else:
                    consensus = torch.mean(stacked, dim=0)

                stacked_norm = torch.nn.functional.normalize(stacked, p=2, dim=1)
                consensus_norm = torch.nn.functional.normalize(consensus, p=2, dim=0)
                similarities = torch.mv(stacked_norm, consensus_norm)

                row_weights = torch.zeros_like(similarities)
                mask = similarities >= similarity_threshold

                if mask.any():
                    if diversity_beta > 0.0:
                        row_weights[mask] = torch.pow(similarities[mask], power_alpha) * torch.pow(1.001 - similarities[mask], diversity_beta)
                    else:
                        row_weights[mask] = torch.pow(similarities[mask], power_alpha)
                    w_sum = row_weights.sum()
                    if w_sum > 0:
                        row_weights /= w_sum
                    else:
                        row_weights = torch.ones_like(similarities) / len(similarities)
                else:
                    row_weights = torch.ones_like(similarities) / len(similarities)

                merged_vec = (stacked * row_weights.unsqueeze(1)).sum(dim=0)

                if rescale_norm:
                    avg_norm = torch.norm(stacked, p=2, dim=1).mean()
                    merged_norm = torch.norm(merged_vec, p=2)
                    if merged_norm > 0:
                        merged_vec = (merged_vec / merged_norm) * avg_norm

                if global_scale != 1.0:
                    merged_vec *= global_scale
                merged_seq[i] = merged_vec
            C_blended_list.append(merged_seq)

    C_blended = torch.stack(C_blended_list, dim=0).to(dtype=sequence_tensors[0].dtype, device=sequence_tensors[0].device)

    # Blend pooled tensors
    P_blended = None
    valid_pooled = [p for p in pooled_tensors if p is not None]
    if valid_pooled:
        stacked_pooled = torch.stack(valid_pooled, dim=1)  # [B, K, D]
        P_blended_batches = []
        for b in range(B):
            stacked_p = stacked_pooled[b]  # [K, D]
            if consensus_type == "median":
                consensus_p = torch.median(stacked_p, dim=0).values
            else:
                consensus_p = torch.mean(stacked_p, dim=0)

            stacked_p_norm = torch.nn.functional.normalize(stacked_p, p=2, dim=1)
            consensus_p_norm = torch.nn.functional.normalize(consensus_p, p=2, dim=0)
            similarities_p = torch.mv(stacked_p_norm, consensus_p_norm)

            weights_p = torch.zeros_like(similarities_p)
            mask_p = similarities_p >= similarity_threshold

            if mask_p.any():
                if diversity_beta > 0.0:
                    weights_p[mask_p] = torch.pow(similarities_p[mask_p], power_alpha) * torch.pow(1.001 - similarities_p[mask_p], diversity_beta)
                else:
                    weights_p[mask_p] = torch.pow(similarities_p[mask_p], power_alpha)
                w_sum_p = weights_p.sum()
                if w_sum_p > 0:
                    weights_p /= w_sum_p
                else:
                    weights_p = torch.ones_like(similarities_p) / len(similarities_p)
            else:
                weights_p = torch.ones_like(similarities_p) / len(similarities_p)

            merged_p = (stacked_p * weights_p.unsqueeze(1)).sum(dim=0)
            if rescale_norm:
                avg_norm_p = torch.norm(stacked_p, p=2, dim=1).mean()
                merged_p_norm = torch.norm(merged_p, p=2)
                if merged_p_norm > 0:
                    merged_p = (merged_p / merged_p_norm) * avg_norm_p
            if global_scale != 1.0:
                merged_p *= global_scale
            P_blended_batches.append(merged_p)
        P_blended = torch.stack(P_blended_batches, dim=0).to(dtype=sequence_tensors[0].dtype, device=sequence_tensors[0].device)

    return C_blended, P_blended
