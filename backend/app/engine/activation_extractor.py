"""
Activation Extractor: captures hidden states per layer and provides
on-demand per-layer neuron distributions and summary statistics.
"""

from typing import Tuple, Dict, Any, List
import numpy as np
import torch

from app.analysis.layer_analysis import extract_all_layer_summaries


class ActivationExtractor:
    @staticmethod
    def extract_session_activations(
        hidden_states: Tuple[torch.Tensor, ...],
        token_pos: int = -1,
    ) -> Dict[str, Any]:
        """
        Convert tuple of [1, seq, hidden_size] tensors into:
        - summaries: JSON-serializable per-layer summary dicts
        - vectors: compact float16 numpy array [num_layers_plus_emb, hidden_size] at token_pos
        """
        summaries = extract_all_layer_summaries(hidden_states, token_pos=token_pos)
        # Keep only the inspected token slice across layers to bound memory (~100 KB per session)
        layer_vecs = np.stack(
            [hs[0, token_pos, :].detach().float().cpu().numpy().astype(np.float16) for hs in hidden_states],
            axis=0,
        )
        return {
            "summaries": summaries,
            "layer_vectors": layer_vecs,
        }

    @staticmethod
    def get_layer_detail(
        layer_vectors: np.ndarray,
        summaries: List[Dict[str, Any]],
        layer_index: int,
    ) -> Dict[str, Any]:
        if layer_index < 0 or layer_index >= len(summaries):
            raise IndexError(f"Layer index {layer_index} out of range (0..{len(summaries) - 1})")
        summary = dict(summaries[layer_index])
        vec = layer_vectors[layer_index].astype(np.float32)
        # Top positive & negative magnitude neurons for deeper inspection
        top_pos_idx = np.argsort(vec)[-8:][::-1]
        top_neg_idx = np.argsort(vec)[:8]
        summary["top_positive_neurons"] = [
            {"dimension": int(i), "value": round(float(vec[i]), 5)} for i in top_pos_idx
        ]
        summary["top_negative_neurons"] = [
            {"dimension": int(i), "value": round(float(vec[i]), 5)} for i in top_neg_idx
        ]
        return summary
