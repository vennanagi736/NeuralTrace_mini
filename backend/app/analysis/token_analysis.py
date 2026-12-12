"""
Tokenization and embedding representation inspection.
"""

from typing import List, Dict, Any
import numpy as np
import torch


def inspect_tokens_and_embeddings(
    input_ids: torch.Tensor,
    embedding_tensor: torch.Tensor,
    tokenizer: Any,
    max_preview_dims: int = 16,
) -> Dict[str, Any]:
    """
    Return token strings, token IDs, and per-token embedding norms + preview dimensions
    from actual embedding layer output [1, seq_len, hidden_size].
    """
    ids_list = [int(x) for x in input_ids[0].tolist()]
    tokens = [tokenizer.decode([tid]) for tid in ids_list]

    emb_np = embedding_tensor[0].detach().float().cpu().numpy()  # [seq_len, hidden_size]
    token_details: List[Dict[str, Any]] = []
    for idx, (tid, tok) in enumerate(zip(ids_list, tokens)):
        vec = emb_np[idx]
        token_details.append({
            "position": idx,
            "token_id": tid,
            "token": tok,
            "l2_norm": round(float(np.linalg.norm(vec)), 4),
            "mean": round(float(np.mean(vec)), 5),
            "std": round(float(np.std(vec)), 5),
            "preview_dims": [round(float(v), 4) for v in vec[:max_preview_dims]],
        })

    return {
        "tokens": tokens,
        "token_ids": ids_list,
        "embedding_shape": list(embedding_tensor.shape),
        "token_details": token_details,
    }
