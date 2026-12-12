"""
Attention Extractor: captures attention matrices across transformer layers and heads,
stores them compactly as float16 numpy arrays, and serves interactive heatmaps.
"""

from typing import Tuple, Dict, Any, List, Optional
import numpy as np
import torch


MAX_ATTN_SEQ = 128


class AttentionExtractor:
    @staticmethod
    def extract_attention_store(
        attentions: Optional[Tuple[torch.Tensor, ...]],
        tokens: List[str],
    ) -> Optional[Dict[str, Any]]:
        """
        attentions is a tuple of length num_layers, each [1, num_heads, seq_len, seq_len].
        Store compactly in float16, capping sequence view to last MAX_ATTN_SEQ tokens if longer.
        """
        if not attentions or attentions[0] is None:
            return None

        seq_len = attentions[0].shape[-1]
        start = max(0, seq_len - MAX_ATTN_SEQ)
        sliced_tokens = tokens[start:]

        # Shape: [num_layers, num_heads, q_len, k_len]
        layers_np = np.stack(
            [
                attn[0, :, start:, start:].detach().float().cpu().numpy().astype(np.float16)
                for attn in attentions
            ],
            axis=0,
        )
        return {
            "tokens": sliced_tokens,
            "num_layers": int(layers_np.shape[0]),
            "num_heads": int(layers_np.shape[1]),
            "seq_len": int(layers_np.shape[2]),
            "truncated": start > 0,
            "matrices": layers_np,
        }

    @staticmethod
    def get_attention_heatmap(
        attn_store: Dict[str, Any],
        layer_index: int,
        head_index: int = 0,
    ) -> Dict[str, Any]:
        num_layers = attn_store["num_layers"]
        num_heads = attn_store["num_heads"]
        if layer_index < 0 or layer_index >= num_layers:
            raise IndexError(f"Layer index {layer_index} out of range (0..{num_layers - 1})")

        if head_index == -1:
            # Mean across all heads in the selected transformer layer
            mat = attn_store["matrices"][layer_index].astype(np.float32).mean(axis=0)
            head_label = "Mean across all heads"
        else:
            if head_index < 0 or head_index >= num_heads:
                raise IndexError(f"Head index {head_index} out of range (0..{num_heads - 1})")
            mat = attn_store["matrices"][layer_index, head_index].astype(np.float32)
            head_label = f"Head {head_index}"

        # Round to 4 decimals for compact JSON transfer
        rounded = np.round(mat, 4).tolist()
        return {
            "layer_index": layer_index,
            "head_index": head_index,
            "head_label": head_label,
            "num_layers": num_layers,
            "num_heads": num_heads,
            "tokens": attn_store["tokens"],
            "truncated": attn_store["truncated"],
            "matrix": rounded,
            "max_weight": round(float(mat.max()), 4),
            "note": "Attention weights reflect token-to-token weighting inside this block, not a complete causal explanation of model reasoning.",
        }
