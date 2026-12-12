"""
Hidden-state & activation tensor statistics across transformer layers.
Computes real mean, std, min, max, L2 norm, histogram, and sampled neuron channels.
"""

from typing import List, Dict, Any, Tuple
import numpy as np
import torch


def summarize_hidden_state_tensor(
    tensor: torch.Tensor,
    layer_index: int,
    name: str,
    token_pos: int = -1,
    num_bins: int = 20,
    sample_dims: int = 32,
) -> Dict[str, Any]:
    """
    Summarize a hidden state tensor [batch, seq_len, hidden_size] at `token_pos`.
    """
    arr = tensor[0, token_pos, :].detach().float().cpu().numpy()
    shape = list(tensor.shape)

    mean_val = float(np.mean(arr))
    std_val = float(np.std(arr))
    min_val = float(np.min(arr))
    max_val = float(np.max(arr))
    l2_val = float(np.linalg.norm(arr))

    counts, edges = np.histogram(arr, bins=num_bins)
    # Bin centers for convenient plotting
    centers = [round(float((edges[i] + edges[i + 1]) / 2.0), 4) for i in range(len(counts))]

    # Deterministic stride sample across hidden dimensions
    stride = max(1, len(arr) // sample_dims)
    samples = [round(float(x), 4) for x in arr[::stride][:sample_dims]]

    # Deterministic top-5 dimensions by |activation| (tie-broken by smaller index)
    abs_arr = np.abs(arr)
    top_indices = sorted(
        np.argsort(abs_arr)[-5:].tolist(),
        key=lambda i: (-float(abs_arr[i]), int(i)),
    )
    top_dims = [
        {"index": int(i), "value": round(float(arr[i]), 4)}
        for i in top_indices
    ]

    return {
        "layer_index": layer_index,
        "name": name,
        "shape": shape,
        "mean": round(mean_val, 5),
        "std": round(std_val, 5),
        "min": round(min_val, 5),
        "max": round(max_val, 5),
        "l2_norm": round(l2_val, 4),
        "histogram_bins": centers,
        "histogram_counts": [int(c) for c in counts.tolist()],
        "sample_values": samples,
        "top_dims": top_dims,
    }


def extract_all_layer_summaries(
    hidden_states: Tuple[torch.Tensor, ...],
    token_pos: int = -1,
) -> List[Dict[str, Any]]:
    """
    hidden_states[0] is the embedding output; hidden_states[1..L] are transformer block outputs.
    """
    summaries: List[Dict[str, Any]] = []
    for idx, hs in enumerate(hidden_states):
        name = "Embedding Output" if idx == 0 else f"Transformer Block {idx}"
        summaries.append(summarize_hidden_state_tensor(hs, idx, name, token_pos=token_pos))
    return summaries
