"""
Evidence-based explainability engine using observable model behavior:
1. Batched Leave-One-Out Embedding Ablation: measures the exact change in target
   next-token logit and probability when each user input token (or grouped span)
   is masked at the embedding layer.
2. Controlled Input Perturbation: executes a real forward pass on a modified prompt
   to measure exact distribution shifts (JS divergence, TV distance, top-token change).

Explicitly documents methodological limitations and never claims complete causal reasoning.
"""

from typing import List, Dict, Any, Optional
import torch
import torch.nn.functional as F


LIMITATIONS_TEXT = [
    "Leave-one-out embedding ablation measures local sensitivity of the first generated token's logit when a single token embedding is zeroed, not global multi-step reasoning.",
    "Zeroing an embedding moves the input out of the model's normal token distribution and ignores higher-order multi-token interactions.",
    "Chat template and system prefix tokens carry structural framing and are held constant during user-token ablation.",
]


def compute_input_attribution(
    model: Any,
    tokenizer: Any,
    input_ids: torch.Tensor,
    target_token_id: int,
    user_token_start: int = 0,
    user_token_end: Optional[int] = None,
    baseline_logits: Optional[torch.Tensor] = None,
) -> Dict[str, Any]:
    """
    Compute real batched leave-one-out embedding ablation for `target_token_id`
    across user prompt tokens (grouping into <=10 spans if prompt is long to bound CPU latency).
    """
    ids_list = [int(x) for x in input_ids[0].tolist()]
    tokens = [tokenizer.decode([tid]) for tid in ids_list]
    end_idx = user_token_end if user_token_end is not None else len(ids_list)
    user_indices = list(range(max(0, user_token_start), min(len(ids_list), end_idx)))

    if not user_indices:
        user_indices = list(range(len(ids_list)))

    embed_layer = model.get_input_embeddings()
    with torch.no_grad():
        base_emb = embed_layer(input_ids)  # [1, seq_len, hidden]
        if baseline_logits is None:
            base_out = model(inputs_embeds=base_emb, use_cache=False)
            base_logits_1d = base_out.logits[0, -1, :].detach().float().cpu()
        else:
            base_logits_1d = baseline_logits.detach().float().cpu()

        base_probs = F.softmax(base_logits_1d, dim=-1)
        base_target_logit = float(base_logits_1d[target_token_id].item())
        base_target_prob = float(base_probs[target_token_id].item())

        # Group user token indices into at most 10 contiguous spans to keep CPU runtime < 5s
        max_groups = 10
        if len(user_indices) <= max_groups:
            groups = [[idx] for idx in user_indices]
        else:
            chunk = (len(user_indices) + max_groups - 1) // max_groups
            groups = [user_indices[i : i + chunk] for i in range(0, len(user_indices), chunk)]

        batch_emb = base_emb.repeat(len(groups), 1, 1)
        for g_idx, grp in enumerate(groups):
            for pos in grp:
                batch_emb[g_idx, pos, :].zero_()

        ablated_out = model(inputs_embeds=batch_emb, use_cache=False)
        ablated_logits = ablated_out.logits[:, -1, :].detach().float().cpu()

    # Map group delta_logit back to each token in the group
    pos_scores: Dict[int, float] = {}
    for g_idx, grp in enumerate(groups):
        ablated_logit = float(ablated_logits[g_idx, target_token_id].item())
        delta = abs(base_target_logit - ablated_logit)
        per_tok = delta / max(1, len(grp))
        for pos in grp:
            pos_scores[pos] = per_tok

    raw_scores = [pos_scores.get(i, 0.0) for i in range(len(ids_list))]
    total_score = sum(raw_scores) or 1.0
    max_score = max(raw_scores) or 1.0
    user_sum = sum(raw_scores[i] for i in user_indices) or 1.0

    token_attributions: List[Dict[str, Any]] = []
    for idx, (tid, tok, raw) in enumerate(zip(ids_list, tokens, raw_scores)):
        is_user = idx in user_indices
        token_attributions.append({
            "position": idx,
            "token_id": tid,
            "token": tok,
            "is_user_token": is_user,
            "raw_saliency": round(float(raw), 5),
            "normalized_score": round(float(raw / total_score), 5),
            "relative_to_max": round(float(raw / max_score), 4),
            "user_share": round(float(raw / user_sum), 5) if is_user else 0.0,
        })

    top_user_tokens = sorted(
        [t for t in token_attributions if t["is_user_token"] and t["token"].strip()],
        key=lambda x: x["raw_saliency"],
        reverse=True,
    )[:8]

    return {
        "method": "Leave-One-Out Embedding Ablation (|ΔLogit|)",
        "target_token_id": int(target_token_id),
        "target_token": tokenizer.decode([int(target_token_id)]),
        "target_logit": round(base_target_logit, 4),
        "target_prob": round(base_target_prob, 5),
        "tokens": token_attributions,
        "top_influential_tokens": top_user_tokens,
        "limitations": LIMITATIONS_TEXT,
    }


def evaluate_controlled_perturbation(
    model: Any,
    tokenizer: Any,
    original_prompt: str,
    modified_prompt: str,
    history: List[Dict[str, str]],
    top_k: int = 8,
) -> Dict[str, Any]:
    """
    Run real forward passes on original vs modified prompt to observe exact next-token
    distribution shifts under controlled input variation.
    """
    def _next_token_dist(prompt_text: str):
        msgs = list(history) + [{"role": "user", "content": prompt_text}]
        if hasattr(tokenizer, "apply_chat_template") and tokenizer.chat_template:
            formatted = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        else:
            formatted = prompt_text
        enc = tokenizer(formatted, return_tensors="pt").to(model.device)
        with torch.no_grad():
            out = model(**enc, use_cache=False)
            logits = out.logits[0, -1, :].detach().float().cpu()
            probs = F.softmax(logits, dim=-1)
        return logits, probs, int(enc["input_ids"].shape[1])

    orig_logits, orig_probs, orig_len = _next_token_dist(original_prompt)
    mod_logits, mod_probs, mod_len = _next_token_dist(modified_prompt)

    m = 0.5 * (orig_probs + mod_probs)
    eps = 1e-12
    kl_orig_m = float((orig_probs * torch.log2((orig_probs + eps) / (m + eps))).sum().item())
    kl_mod_m = float((mod_probs * torch.log2((mod_probs + eps) / (m + eps))).sum().item())
    js_divergence = max(0.0, 0.5 * (kl_orig_m + kl_mod_m))
    l1_distance = float(0.5 * torch.abs(orig_probs - mod_probs).sum().item())

    _, orig_top_ids = torch.topk(orig_probs, k=top_k)
    _, mod_top_ids = torch.topk(mod_probs, k=top_k)
    union_ids = list(dict.fromkeys(orig_top_ids.tolist() + mod_top_ids.tolist()))

    comparisons = []
    for tid in union_ids:
        p0 = float(orig_probs[tid].item())
        p1 = float(mod_probs[tid].item())
        comparisons.append({
            "token_id": int(tid),
            "token": tokenizer.decode([int(tid)]),
            "original_prob": round(p0, 5),
            "modified_prob": round(p1, 5),
            "delta_prob": round(p1 - p0, 5),
            "original_logit": round(float(orig_logits[tid].item()), 4),
            "modified_logit": round(float(mod_logits[tid].item()), 4),
        })
    comparisons.sort(key=lambda x: abs(x["delta_prob"]), reverse=True)

    orig_best_id = int(orig_top_ids[0].item())
    mod_best_id = int(mod_top_ids[0].item())

    return {
        "original_prompt": original_prompt,
        "modified_prompt": modified_prompt,
        "original_input_tokens": orig_len,
        "modified_input_tokens": mod_len,
        "original_top_token": {
            "token_id": orig_best_id,
            "token": tokenizer.decode([orig_best_id]),
            "probability": round(float(orig_probs[orig_best_id].item()), 5),
        },
        "modified_top_token": {
            "token_id": mod_best_id,
            "token": tokenizer.decode([mod_best_id]),
            "probability": round(float(mod_probs[mod_best_id].item()), 5),
        },
        "top_token_changed": orig_best_id != mod_best_id,
        "js_divergence_bits": round(js_divergence, 5),
        "total_variation_distance": round(l1_distance, 5),
        "token_shifts": comparisons[:12],
    }
