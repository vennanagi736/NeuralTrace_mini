"""
Model Comparison Engine.
Executes the same prompt across multiple locally available models,
captures outputs, timings, token counts, memory, and next-token distributions,
and explicitly separates comparable vs architecture-incompatible metrics.
"""

import time
import difflib
from typing import List, Dict, Any
import torch
import torch.nn.functional as F

from app.schemas.chat_schema import InferenceConfig
from app.engine.model_manager import ModelManager
from app.engine.tokenizer_engine import prepare_chat_inputs
from app.engine.prediction_engine import sample_next_token
from app.analysis.probability_analysis import analyze_step_logits
from app.utils.memory_monitor import get_memory_snapshot


def _text_similarity(a: str, b: str) -> Dict[str, float]:
    seq_ratio = difflib.SequenceMatcher(None, a, b).ratio()
    words_a = set(a.lower().split())
    words_b = set(b.lower().split())
    union = words_a | words_b
    jaccard = len(words_a & words_b) / len(union) if union else 1.0
    return {
        "sequence_similarity": round(seq_ratio, 4),
        "word_jaccard": round(jaccard, 4),
    }


class ComparisonEngine:
    def __init__(self, model_manager: ModelManager) -> None:
        self.model_manager = model_manager

    def compare_models(
        self,
        prompt: str,
        model_ids: List[str],
        inf_cfg: InferenceConfig,
    ) -> Dict[str, Any]:
        results: List[Dict[str, Any]] = []
        raw_step0_probs: Dict[str, torch.Tensor] = {}

        # Preserve original active model to restore afterwards if convenient
        original_model_id = self.model_manager.current_model_id

        for mid in model_ids:
            mem_before = get_memory_snapshot()
            t_load_start = time.perf_counter()
            self.model_manager.load_model(mid)
            load_ms = (time.perf_counter() - t_load_start) * 1000.0

            if self.model_manager.current_provider != "transformers":
                results.append({
                    "model_id": mid,
                    "provider": self.model_manager.current_provider,
                    "error": "Comparison engine detailed logit inspection currently requires a Transformers model.",
                })
                continue

            model = self.model_manager.model
            tokenizer = self.model_manager.tokenizer
            arch = self.model_manager.current_architecture
            device = arch.get("device", "cpu")

            encoded, token_info = prepare_chat_inputs(tokenizer, prompt, [], device=device)
            input_ids = encoded["input_ids"]
            attention_mask = encoded["attention_mask"]

            eos_ids = set()
            if tokenizer.eos_token_id is not None:
                eos_ids.add(int(tokenizer.eos_token_id))
            if hasattr(model.config, "eos_token_id") and model.config.eos_token_id is not None:
                cfg_eos = model.config.eos_token_id
                if isinstance(cfg_eos, list):
                    eos_ids.update(int(x) for x in cfg_eos)
                else:
                    eos_ids.add(int(cfg_eos))

            generator = None
            if inf_cfg.seed is not None:
                generator = torch.Generator(device="cpu")
                generator.manual_seed(int(inf_cfg.seed))

            t_gen_start = time.perf_counter()
            ttft_ms = 0.0
            generated_ids: List[int] = []
            step0_analysis = None

            with torch.no_grad():
                out = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=True)
                past = out.past_key_values
                cur_logits = out.logits[0, -1, :]

                step0_probs = F.softmax(cur_logits.detach().float().cpu(), dim=-1)
                raw_step0_probs[mid] = step0_probs

                for step_idx in range(inf_cfg.max_new_tokens):
                    sel_id = sample_next_token(cur_logits, inf_cfg, generator=generator)
                    if step_idx == 0:
                        ttft_ms = (time.perf_counter() - t_gen_start) * 1000.0
                        step0_analysis = analyze_step_logits(cur_logits, sel_id, tokenizer, top_k=8)
                    if sel_id in eos_ids:
                        break
                    generated_ids.append(sel_id)
                    if step_idx + 1 < inf_cfg.max_new_tokens:
                        next_in = torch.tensor([[sel_id]], dtype=torch.long, device=device)
                        attention_mask = torch.cat(
                            [attention_mask, torch.ones((1, 1), dtype=attention_mask.dtype, device=device)],
                            dim=-1,
                        )
                        out = model(
                            input_ids=next_in,
                            attention_mask=attention_mask,
                            past_key_values=past,
                            use_cache=True,
                        )
                        past = out.past_key_values
                        cur_logits = out.logits[0, -1, :]

            total_ms = (time.perf_counter() - t_gen_start) * 1000.0
            mem_after = get_memory_snapshot()
            response_text = tokenizer.decode(generated_ids, skip_special_tokens=True)
            output_tokens = [tokenizer.decode([tid]) for tid in generated_ids]

            results.append({
                "model_id": mid,
                "provider": "transformers",
                "architecture": arch,
                "response": response_text,
                "input_token_count": int(input_ids.shape[1]),
                "output_token_count": len(generated_ids),
                "output_tokens": output_tokens[:24],
                "step0_prediction": step0_analysis,
                "metrics": {
                    "load_time_ms": round(load_ms, 1),
                    "ttft_ms": round(ttft_ms or total_ms, 2),
                    "total_time_ms": round(total_ms, 2),
                    "tokens_per_second": round(len(generated_ids) / max(total_ms / 1000.0, 1e-6), 2),
                    "process_rss_gb": mem_after.get("process_rss_gb"),
                    "parameter_count": arch["parameter_count"],
                },
            })

        # Pairwise analysis (explicitly separating comparable vs incompatible metrics)
        pairwise: List[Dict[str, Any]] = []
        valid = [r for r in results if "error" not in r]
        for i in range(len(valid)):
            for j in range(i + 1, len(valid)):
                a = valid[i]
                b = valid[j]
                sim = _text_similarity(a["response"], b["response"])

                arch_a = a["architecture"]
                arch_b = b["architecture"]
                same_vocab = (
                    arch_a["vocab_size"] == arch_b["vocab_size"]
                    and arch_a["model_type"] == arch_b["model_type"]
                )

                dist_comparison: Dict[str, Any] = {
                    "distributions_comparable": same_vocab,
                }

                if same_vocab and a["model_id"] in raw_step0_probs and b["model_id"] in raw_step0_probs:
                    p = raw_step0_probs[a["model_id"]]
                    q = raw_step0_probs[b["model_id"]]
                    m = 0.5 * (p + q)
                    eps = 1e-12
                    js = max(
                        0.0,
                        0.5 * float((p * torch.log2((p + eps) / (m + eps))).sum().item())
                        + 0.5 * float((q * torch.log2((q + eps) / (m + eps))).sum().item()),
                    )
                    top_a = {c["token_id"] for c in a["step0_prediction"]["candidates"]}
                    top_b = {c["token_id"] for c in b["step0_prediction"]["candidates"]}
                    dist_comparison.update({
                        "step0_js_divergence_bits": round(js, 5),
                        "step0_top_k_overlap": len(top_a & top_b),
                        "first_token_match": (
                            a["step0_prediction"]["selected_token_id"]
                            == b["step0_prediction"]["selected_token_id"]
                        ),
                    })
                else:
                    dist_comparison["reason"] = (
                        f"Models differ in vocabulary or architecture ({arch_a['model_type']}/{arch_a['vocab_size']} vs "
                        f"{arch_b['model_type']}/{arch_b['vocab_size']}); token-level logit distributions are not directly comparable."
                    )

                pairwise.append({
                    "model_a": a["model_id"],
                    "model_b": b["model_id"],
                    "surface_similarity": sim,
                    "speed_ratio_a_over_b": round(
                        a["metrics"]["tokens_per_second"] / max(b["metrics"]["tokens_per_second"], 1e-6), 2
                    ),
                    "token_count_diff": a["output_token_count"] - b["output_token_count"],
                    "distribution_comparison": dist_comparison,
                })

        # Restore original model if needed
        if original_model_id and original_model_id != self.model_manager.current_model_id:
            try:
                self.model_manager.load_model(original_model_id)
            except Exception:
                pass

        return {
            "prompt": prompt,
            "models": results,
            "pairwise": pairwise,
            "comparability_note": (
                "Response times, surface text similarity, and parameter counts are always comparable. "
                "Next-token probability divergence and token ID selection are only comparable when models share the same tokenizer and vocabulary."
            ),
        }
