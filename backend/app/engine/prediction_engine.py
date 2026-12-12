"""
Token-by-Token Prediction Engine for Transformers models.
Executes real autoregressive decoding with KV caching, configurable sampling,
and captures logits, probabilities, hidden states, and attention weights.
"""

import time
import threading
from typing import Dict, Any, Generator, Optional, List
import torch
import torch.nn.functional as F

from app.config import settings
from app.schemas.chat_schema import InferenceConfig, AnalysisConfig
from app.engine.tokenizer_engine import prepare_chat_inputs
from app.engine.activation_extractor import ActivationExtractor
from app.engine.attention_extractor import AttentionExtractor
from app.analysis.probability_analysis import analyze_step_logits
from app.analysis.token_analysis import inspect_tokens_and_embeddings
from app.analysis.layer_analysis import extract_all_layer_summaries
from app.analysis.explanation_engine import compute_input_attribution
from app.analysis.metrics import compute_generation_metrics
from app.utils.memory_monitor import get_memory_snapshot


def sample_next_token(
    logits_1d: torch.Tensor,
    cfg: InferenceConfig,
    generator: Optional[torch.Generator] = None,
) -> int:
    """Apply configured sampling strategy to raw 1D logits and return selected token ID."""
    logits = logits_1d.detach().float().cpu()

    if cfg.sampling_strategy == "greedy" or cfg.temperature <= 0.0:
        return int(torch.argmax(logits).item())

    scaled = logits / max(cfg.temperature, 1e-5)

    # Apply Top-K filtering
    if cfg.sampling_strategy in ("top_k", "sampling") and cfg.top_k > 0:
        k = min(cfg.top_k, scaled.shape[-1])
        top_vals, _ = torch.topk(scaled, k)
        threshold = top_vals[-1]
        scaled = torch.where(scaled < threshold, torch.full_like(scaled, float("-inf")), scaled)

    # Apply Top-P (nucleus) filtering
    if cfg.sampling_strategy in ("top_p", "sampling") and 0.0 < cfg.top_p < 1.0:
        sorted_logits, sorted_indices = torch.sort(scaled, descending=True)
        cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
        # Remove tokens with cumulative probability above threshold (keep at least 1 token)
        sorted_remove = cumulative_probs > cfg.top_p
        sorted_remove[1:] = sorted_remove[:-1].clone()
        sorted_remove[0] = False
        indices_to_remove = sorted_indices[sorted_remove]
        scaled[indices_to_remove] = float("-inf")

    probs = F.softmax(scaled, dim=-1)
    if torch.isnan(probs).any() or probs.sum() <= 0:
        return int(torch.argmax(logits).item())

    next_id = torch.multinomial(probs, num_samples=1, generator=generator)
    return int(next_id.item())


class PredictionEngine:
    @staticmethod
    def stream_generate(
        session_id: str,
        model: Any,
        tokenizer: Any,
        model_id: str,
        architecture: Dict[str, Any],
        prompt: str,
        history: List[Dict[str, str]],
        inf_cfg: InferenceConfig,
        ana_cfg: AnalysisConfig,
        stop_event: threading.Event,
        system_instruction: Optional[str] = None,
        emit_init: bool = True,
    ) -> Generator[Dict[str, Any], None, None]:
        """
        Yield structured events throughout the inference lifecycle:
        - pipeline: stage progression
        - init: input tokens, embedding summary, architecture
        - token: streamed token text + step prediction distribution
        - final: session analysis payload (layers, attention, attribution, metrics)
        """
        mem_before = get_memory_snapshot()
        t_start = time.perf_counter()

        yield {"event": "pipeline", "data": {"stage": "input", "status": "active"}}
        yield {"event": "pipeline", "data": {"stage": "tokenization", "status": "active"}}

        device = architecture.get("device", "cpu")
        encoded, token_info = prepare_chat_inputs(
            tokenizer,
            prompt,
            history,
            device=device,
            system_instruction=system_instruction,
        )
        input_ids = encoded["input_ids"]
        attention_mask = encoded["attention_mask"]
        input_len = int(input_ids.shape[1])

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

        yield {"event": "pipeline", "data": {"stage": "embedding", "status": "active"}}

        # Step 0: Prefill forward pass (captures input embeddings, initial hidden states, and attention weights)
        past_key_values = None
        generated_ids: List[int] = []
        generation_steps: List[Dict[str, Any]] = []
        last_hidden_states = None
        attention_store = None
        token_embedding_info = None
        ttft_ms = 0.0
        stop_reason = "max_tokens"

        with torch.no_grad():
            yield {"event": "pipeline", "data": {"stage": "transformer", "status": "active"}}
            step0_t0 = time.perf_counter()
            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                past_key_values=None,
                use_cache=True,
                output_hidden_states=True,
                output_attentions=ana_cfg.inspect_attentions,
            )
            step0_ms = (time.perf_counter() - step0_t0) * 1000.0
            past_key_values = outputs.past_key_values
            last_hidden_states = outputs.hidden_states

            # Extract real input embedding vectors from hidden_states[0]
            token_embedding_info = inspect_tokens_and_embeddings(
                input_ids=input_ids,
                embedding_tensor=outputs.hidden_states[0],
                tokenizer=tokenizer,
            )

            # Extract prompt-level attention matrices across all layers & heads
            if ana_cfg.inspect_attentions and getattr(outputs, "attentions", None) is not None:
                attention_store = AttentionExtractor.extract_attention_store(
                    outputs.attentions,
                    token_info["tokens"],
                )

            # Extract prefill layer summaries so the Hidden Layer diagram updates immediately
            prefill_layer_summaries = (
                extract_all_layer_summaries(outputs.hidden_states, token_pos=-1)
                if ana_cfg.inspect_hidden_states and outputs.hidden_states is not None
                else []
            )

            if emit_init:
                yield {
                    "event": "init",
                    "data": {
                        "session_id": session_id,
                        "model_id": model_id,
                        "provider": "transformers",
                        "architecture": architecture,
                        "input_tokens": token_info["tokens"],
                        "input_token_ids": token_info["input_ids"],
                        "embedding_info": token_embedding_info,
                        "layer_summaries": prefill_layer_summaries,
                        "attention_available": attention_store is not None,
                        "user_token_span": [token_info["user_token_start"], token_info["user_token_end"]],
                    },
                }

            # Decode Loop
            step0_logits = outputs.logits[0, -1, :].detach().clone()
            current_logits = step0_logits
            prev_decoded = ""

            for step_idx in range(inf_cfg.max_new_tokens):
                if stop_event.is_set():
                    stop_reason = "stopped_by_user"
                    break

                step_t0 = time.perf_counter()
                yield {"event": "pipeline", "data": {"stage": "logits", "status": "active", "step": step_idx}}
                yield {"event": "pipeline", "data": {"stage": "sampling", "status": "active", "step": step_idx}}

                selected_id = sample_next_token(current_logits, inf_cfg, generator=generator)

                if step_idx == 0:
                    ttft_ms = (time.perf_counter() - t_start) * 1000.0
                    step_elapsed = step0_ms
                else:
                    step_elapsed = (time.perf_counter() - step_t0) * 1000.0

                step_analysis = analyze_step_logits(
                    logits_1d=current_logits,
                    selected_token_id=selected_id,
                    tokenizer=tokenizer,
                    top_k=settings.TOP_CANDIDATES_PER_STEP,
                )
                step_analysis["step"] = step_idx
                step_analysis["elapsed_ms"] = round(step_elapsed, 2)

                if selected_id in eos_ids:
                    stop_reason = "eos_token"
                    # Still record EOS decision if it's the first or informative step
                    if step_idx == 0:
                        generation_steps.append(step_analysis)
                    break

                generated_ids.append(selected_id)
                generation_steps.append(step_analysis)

                full_decoded = tokenizer.decode(generated_ids, skip_special_tokens=True)
                text_delta = full_decoded[len(prev_decoded):]
                prev_decoded = full_decoded

                yield {"event": "pipeline", "data": {"stage": "output", "status": "active", "step": step_idx}}
                yield {
                    "event": "token",
                    "data": {
                        "step": step_idx,
                        "token_id": selected_id,
                        "token_text": text_delta,
                        "raw_token": step_analysis["selected_token"],
                        "full_text": full_decoded,
                        "step_analysis": step_analysis,
                    },
                }

                # Prepare next forward pass with KV cache if more tokens remain
                if step_idx + 1 < inf_cfg.max_new_tokens and not stop_event.is_set():
                    next_input = torch.tensor([[selected_id]], dtype=torch.long, device=device)
                    attention_mask = torch.cat(
                        [attention_mask, torch.ones((1, 1), dtype=attention_mask.dtype, device=device)],
                        dim=-1,
                    )
                    outputs = model(
                        input_ids=next_input,
                        attention_mask=attention_mask,
                        past_key_values=past_key_values,
                        use_cache=True,
                        output_hidden_states=ana_cfg.inspect_hidden_states,
                        output_attentions=False,
                    )
                    past_key_values = outputs.past_key_values
                    if ana_cfg.inspect_hidden_states and outputs.hidden_states is not None:
                        last_hidden_states = outputs.hidden_states
                    current_logits = outputs.logits[0, -1, :]

        total_time_ms = (time.perf_counter() - t_start) * 1000.0
        final_response = tokenizer.decode(generated_ids, skip_special_tokens=True)
        output_tokens = [tokenizer.decode([tid]) for tid in generated_ids]

        # Extract layer summaries & compact vectors from real hidden states
        layer_bundle = None
        if ana_cfg.inspect_hidden_states and last_hidden_states is not None:
            layer_bundle = ActivationExtractor.extract_session_activations(last_hidden_states, token_pos=-1)

        # Compute gradient-based input attribution for the first predicted token
        attribution = None
        if generated_ids and input_len <= 256:
            try:
                attribution = compute_input_attribution(
                    model=model,
                    tokenizer=tokenizer,
                    input_ids=input_ids,
                    target_token_id=generated_ids[0],
                    user_token_start=token_info["user_token_start"],
                    user_token_end=token_info["user_token_end"],
                    baseline_logits=step0_logits,
                )
            except Exception as attr_err:
                attribution = {
                    "method": "Gradient × Input Embedding Saliency",
                    "error": str(attr_err),
                    "tokens": [],
                    "top_influential_tokens": [],
                    "limitations": [],
                }

        mem_after = get_memory_snapshot()
        metrics = compute_generation_metrics(
            input_token_count=input_len,
            output_token_count=len(generated_ids),
            ttft_ms=ttft_ms or total_time_ms,
            total_time_ms=total_time_ms,
            mem_before=mem_before,
            mem_after=mem_after,
            stop_reason=stop_reason,
        )

        unavailable_notes: List[str] = []
        if not ana_cfg.inspect_hidden_states:
            unavailable_notes.append("Hidden-state inspection was disabled in Analysis Configuration.")
        if not ana_cfg.inspect_attentions:
            unavailable_notes.append("Attention inspection was disabled in Analysis Configuration.")
        elif attention_store is None:
            unavailable_notes.append("Attention weights were not returned by this model configuration.")

        yield {
            "event": "final",
            "data": {
                "session_id": session_id,
                "model_id": model_id,
                "provider": "transformers",
                "prompt": prompt,
                "response": final_response,
                "input_tokens": token_info["tokens"],
                "input_token_ids": token_info["input_ids"],
                "user_token_span": [token_info["user_token_start"], token_info["user_token_end"]],
                "output_tokens": output_tokens,
                "output_token_ids": generated_ids,
                "embedding_info": token_embedding_info,
                "generation_steps": generation_steps,
                "layer_summaries": layer_bundle["summaries"] if layer_bundle else [],
                "_layer_vectors": layer_bundle["layer_vectors"] if layer_bundle else None,
                "_attention_store": attention_store,
                "attribution": attribution,
                "metrics": metrics,
                "capabilities": {
                    "hidden_states": True,
                    "attentions": attention_store is not None,
                    "logits": True,
                    "streaming": True,
                    "seed": True,
                },
                "unavailable_notes": unavailable_notes,
            },
        }
