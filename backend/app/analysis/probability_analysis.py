"""
Probability & logit analysis for next-token prediction steps.
All metrics are computed strictly from real model logits tensors.
"""

from typing import List, Dict, Any
import math
import torch
import torch.nn.functional as F


def analyze_step_logits(
    logits_1d: torch.Tensor,
    selected_token_id: int,
    tokenizer: Any,
    top_k: int = 10,
) -> Dict[str, Any]:
    """
    Given raw 1D logits [vocab_size] at a generation step and the actually selected token ID,
    compute exact softmax probabilities, entropy, margin, and top-K candidates.
    """
    logits_f32 = logits_1d.detach().float().cpu()
    probs = F.softmax(logits_f32, dim=-1)

    # Top-K candidates
    k = min(top_k, probs.shape[-1])
    top_probs, top_ids = torch.topk(probs, k=k)
    candidates: List[Dict[str, Any]] = []
    for p, tid in zip(top_probs.tolist(), top_ids.tolist()):
        candidates.append({
            "token_id": int(tid),
            "token": tokenizer.decode([int(tid)]),
            "probability": round(float(p), 6),
            "logit": round(float(logits_f32[int(tid)].item()), 4),
        })

    # Shannon entropy H = -sum(p * log2(p))
    # Clamp tiny probabilities to avoid log(0)
    nz_probs = probs[probs > 1e-12]
    entropy_bits = float(-(nz_probs * torch.log2(nz_probs)).sum().item())

    selected_prob = float(probs[selected_token_id].item())
    selected_logit = float(logits_f32[selected_token_id].item())

    # Confidence margin: difference between top-1 and top-2 probability
    top2_vals = top_probs[:2].tolist()
    margin = float(top2_vals[0] - top2_vals[1]) if len(top2_vals) >= 2 else float(top2_vals[0])

    return {
        "selected_token_id": int(selected_token_id),
        "selected_token": tokenizer.decode([int(selected_token_id)]),
        "selected_probability": round(selected_prob, 6),
        "selected_logit": round(selected_logit, 4),
        "entropy": round(entropy_bits, 4),
        "confidence_margin": round(margin, 4),
        "candidates": candidates,
    }
