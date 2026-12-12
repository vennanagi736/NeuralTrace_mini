"""
Unified Inference Engine & Session Store.
Routes requests to Transformers PredictionEngine (full internal inspection)
or Ollama streaming API (honestly marking unavailable tensor inspections).
"""

import time
import uuid
import json
import threading
from collections import OrderedDict
from typing import Dict, Any, Generator, Optional, List
import httpx
import torch

from app.config import settings
from app.schemas.chat_schema import ChatRequest, InferenceConfig, AnalysisConfig
from app.engine.model_manager import ModelManager
from app.engine.prediction_engine import PredictionEngine
from app.engine.tokenizer_engine import prepare_chat_inputs
from app.engine.activation_extractor import ActivationExtractor
from app.engine.attention_extractor import AttentionExtractor
from app.analysis.token_analysis import inspect_tokens_and_embeddings
from app.analysis.layer_analysis import extract_all_layer_summaries
from app.analysis.explanation_engine import evaluate_controlled_perturbation
from app.analysis.entity_comparison import (
    extract_entity_trace,
    extract_core_answer_stage1,
    generate_peer_candidates,
    generate_answer_candidates_before_reply,
    score_candidates_teacher_forced,
    reply_mentions_candidate,
    merge_subword_tokens,
    build_hidden_contract,
    get_cached_core,
    save_cached_core,
    build_why_this_answer,
    _normalize_key,
)
from app.analysis.metrics import compute_generation_metrics
from app.utils.memory_monitor import get_memory_snapshot


class InferenceEngine:
    def __init__(self, model_manager: ModelManager) -> None:
        self.model_manager = model_manager
        self._sessions: OrderedDict[str, Dict[str, Any]] = OrderedDict()
        self._stop_events: Dict[str, threading.Event] = {}
        self._entity_jobs: OrderedDict[str, Dict[str, Any]] = OrderedDict()
        self._entity_job_events: Dict[str, threading.Event] = {}
        self._lock = threading.RLock()
        self._model_infer_lock = threading.Lock()

    def _save_session(self, session_id: str, payload: Dict[str, Any]) -> None:
        with self._lock:
            self._sessions[session_id] = payload
            self._sessions.move_to_end(session_id)
            while len(self._sessions) > settings.MAX_STORED_SESSIONS:
                self._sessions.popitem(last=False)

    def get_session(self, session_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            return self._sessions.get(session_id)

    def get_latest_session(self) -> Optional[Dict[str, Any]]:
        with self._lock:
            if not self._sessions:
                return None
            last_key = next(reversed(self._sessions))
            return self._sessions[last_key]

    def clear_sessions(self) -> None:
        self.cancel_all_entity_jobs()
        with self._lock:
            self._sessions.clear()

    def cancel_all_entity_jobs(self) -> int:
        with self._lock:
            count = 0
            for jid, ev in list(self._entity_job_events.items()):
                ev.set()
                job = self._entity_jobs.get(jid)
                if job and job.get("status") == "running":
                    job["status"] = "cancelled"
                    job["stage_label"] = "Cancelled"
                count += 1
            return count

    def cancel_entity_job(self, job_id: str) -> bool:
        with self._lock:
            ev = self._entity_job_events.get(job_id)
            if not ev:
                return False
            ev.set()
            job = self._entity_jobs.get(job_id)
            if job and job.get("status") == "running":
                job["status"] = "cancelled"
                job["stage_label"] = "Cancelled"
            return True

    def _public_job_snapshot(self, job: Dict[str, Any], sess: Optional[Dict[str, Any]], block: Optional[int]) -> Dict[str, Any]:
        snap = dict(job)
        if sess is not None and block is not None:
            snap["hidden"] = build_hidden_contract(sess, block)
        return snap

    def get_entity_job(self, job_id: str, block: Optional[int] = None) -> Dict[str, Any]:
        with self._lock:
            job = self._entity_jobs.get(job_id)
            if not job:
                raise KeyError(f"Entity job '{job_id}' not found")
            sess = self._sessions.get(job.get("session_id", ""))
            return self._public_job_snapshot(job, sess, block)

    def start_entity_job(
        self,
        session_id: str,
        request_id: Optional[str] = None,
        block: int = 1,
        stage_timeout_sec: float = 60.0,
        simulate_fail_stage: Optional[int] = None,
    ) -> Dict[str, Any]:
        sess = self.get_session(session_id)
        if not sess:
            raise KeyError(f"Session '{session_id}' not found")

        # Cancel any prior running background entity job so stale runs never overwrite
        self.cancel_all_entity_jobs()

        job_id = str(uuid.uuid4())
        req_id = request_id or job_id
        cancel_ev = threading.Event()

        model_id = str(sess.get("model_id") or "")
        prompt = str(sess.get("prompt") or "")
        answer = str(sess.get("response") or "")

        input_words, extra_count = merge_subword_tokens(
            sess.get("input_tokens") or [],
            sess.get("user_token_span"),
            max_words=6,
        )
        hidden_contract = build_hidden_contract(sess, block)

        use_llm = (
            self.model_manager.current_provider == "transformers"
            and self.model_manager.model is not None
            and self.model_manager.tokenizer is not None
        )

        # Serve instantly from cache unless simulating failure/timeout
        cached = None if simulate_fail_stage else get_cached_core(model_id, prompt, answer)
        if cached is not None:
            lower_chosen = bool(
                cached["candidates"]
                and cached["selected_entity"]
                and _normalize_key(cached["candidates"][0]["name"]) != _normalize_key(cached["selected_entity"])
            )
            done_job = {
                "job_id": job_id,
                "request_id": req_id,
                "session_id": session_id,
                "stage": 3,
                "status": "done",
                "stage_label": "Complete",
                "selected": cached["selected_entity"],
                "selected_entity": cached["selected_entity"],
                "selected_model": cached.get("selected_model"),
                "entity_category": cached.get("entity_category"),
                "candidates": [c["name"] for c in cached["candidates"]],
                "probs": cached["candidates"],
                "no_discrete_entity": bool(cached.get("no_discrete_entity")),
                "trace_mode": "natural",
                "selection_mode": sess.get("selection_mode") or "most_likely",
                "selected_before_reply": False,
                "lower_scoring_chosen": lower_chosen,
                "error": None,
                "timed_out": False,
                "stage_timings_ms": {},
                "input_words": input_words,
                "input_words_extra_count": extra_count,
                "hidden": hidden_contract,
                "provenance": {
                    "candidate_scores": "verified" if cached.get("scores_verified") else "unavailable",
                    "hidden_activations": "verified" if hidden_contract is not None else "unavailable",
                    "edges_input_hidden": "illustrative",
                    "edges_hidden_output": "derived_from_candidate_prob" if cached["candidates"] else "illustrative",
                },
                "answer": answer,
            }
            with self._lock:
                self._entity_jobs[job_id] = done_job
                self._entity_job_events[job_id] = cancel_ev
                sess["entity_analysis"] = {
                    **done_job,
                    "candidates": cached["candidates"],
                    "alternatives": cached["alternatives"],
                    "extraction_method": cached.get("extraction_method", ""),
                    "grounded_in_response": cached.get("grounded_in_response", False),
                }
            return dict(done_job)

        job: Dict[str, Any] = {
            "job_id": job_id,
            "request_id": req_id,
            "session_id": session_id,
            "stage": 1,
            "status": "running",
            "stage_label": "Identifying answer…",
            "selected": None,
            "selected_entity": None,
            "selected_model": None,
            "entity_category": None,
            "candidates": [],
            "probs": [],
            "no_discrete_entity": False,
            "error": None,
            "timed_out": False,
            "stage_timings_ms": {},
            "input_words": input_words,
            "input_words_extra_count": extra_count,
            "hidden": hidden_contract,
            "provenance": {
                "candidate_scores": "pending",
                "hidden_activations": "verified" if hidden_contract is not None else "unavailable",
                "edges_input_hidden": "illustrative",
                "edges_hidden_output": "illustrative",
            },
            "answer": answer,
        }

        with self._lock:
            self._entity_jobs[job_id] = job
            self._entity_job_events[job_id] = cancel_ev
            while len(self._entity_jobs) > 40:
                old_jid, _ = self._entity_jobs.popitem(last=False)
                self._entity_job_events.pop(old_jid, None)

        model_ref = self.model_manager.model if use_llm else None
        tok_ref = self.model_manager.tokenizer if use_llm else None
        history_ref = sess.get("history")

        def _worker():
            timings: Dict[str, float] = {}
            try:
                # ---- STAGE 1: Core answer entity extraction (~8-10 tokens) ----
                t1 = time.monotonic()
                if cancel_ev.is_set():
                    return
                if simulate_fail_stage == 1:
                    raise TimeoutError("Stage 1 timed out")

                with self._model_infer_lock:
                    if cancel_ev.is_set():
                        return
                    ext = extract_core_answer_stage1(
                        prompt=prompt,
                        response=answer,
                        model=model_ref,
                        tokenizer=tok_ref,
                    )
                timings["stage1"] = round((time.monotonic() - t1) * 1000.0, 1)

                if cancel_ev.is_set():
                    return

                sel_entity = ext.get("selected_entity")
                no_ent = bool(ext.get("no_discrete_entity")) or not sel_entity

                with self._lock:
                    job["stage_timings_ms"] = dict(timings)
                    job["selected"] = sel_entity
                    job["selected_entity"] = sel_entity
                    job["entity_category"] = ext.get("entity_category")
                    job["no_discrete_entity"] = no_ent
                    if no_ent:
                        job["stage"] = 3
                        job["status"] = "done"
                        job["stage_label"] = "Complete"
                        job["candidates"] = []
                        job["probs"] = []
                        job["provenance"]["candidate_scores"] = "unavailable"
                        save_cached_core(
                            model_id,
                            prompt,
                            answer,
                            {
                                "selected_entity": None,
                                "selected_model": None,
                                "entity_category": ext.get("entity_category"),
                                "alternatives": [],
                                "candidates": [],
                                "scores_verified": False,
                                "extraction_method": ext.get("extraction_method", ""),
                                "grounded_in_response": bool(ext.get("grounded_in_response")),
                                "no_discrete_entity": True,
                            },
                        )
                        return

                    # Immediately surface Stage 1 selected neuron while Stage 2 begins!
                    job["candidates"] = [sel_entity]
                    job["stage"] = 2
                    job["stage_label"] = "Finding alternatives…"
                    sess["entity_analysis"] = {
                        **job,
                        "candidates": [{"name": sel_entity, "score_logprob": 0.0, "prob": 1.0, "selected": True}],
                        "alternatives": [],
                        "extraction_method": ext.get("extraction_method", ""),
                        "grounded_in_response": bool(ext.get("grounded_in_response")),
                    }

                # ---- STAGE 2: Generate peer alternatives ----
                t2 = time.monotonic()
                if cancel_ev.is_set():
                    return
                if simulate_fail_stage == 2:
                    raise TimeoutError("Alternatives generation timed out")

                with self._model_infer_lock:
                    if cancel_ev.is_set():
                        return
                    cand_names = generate_peer_candidates(
                        prompt=prompt,
                        selected_entity=sel_entity,
                        entity_category=ext.get("entity_category"),
                        model=model_ref,
                        tokenizer=tok_ref,
                    )
                if (time.monotonic() - t2) > stage_timeout_sec:
                    raise TimeoutError("Stage 2 exceeded timeout")
                timings["stage2"] = round((time.monotonic() - t2) * 1000.0, 1)

                if cancel_ev.is_set():
                    return

                with self._lock:
                    job["stage_timings_ms"] = dict(timings)
                    job["candidates"] = cand_names
                    job["stage"] = 3
                    job["stage_label"] = "Scoring candidates…"

                # ---- STAGE 3: Progressive teacher-forced log-prob scoring ----
                t3 = time.monotonic()
                if cancel_ev.is_set():
                    return
                if simulate_fail_stage == 3:
                    raise TimeoutError("Candidate scoring timed out")

                def _on_partial(partial_probs: List[Dict[str, Any]]) -> None:
                    if cancel_ev.is_set():
                        return
                    with self._lock:
                        job["probs"] = partial_probs

                with self._model_infer_lock:
                    if cancel_ev.is_set():
                        return
                    scored_cands, scores_verified = score_candidates_teacher_forced(
                        prompt=prompt,
                        candidates=cand_names,
                        selected_entity=sel_entity,
                        model=model_ref,
                        tokenizer=tok_ref,
                        history=history_ref,
                        progress_cb=_on_partial,
                        cancel_event=cancel_ev,
                        deadline=t3 + stage_timeout_sec,
                    )
                timings["stage3"] = round((time.monotonic() - t3) * 1000.0, 1)

                if cancel_ev.is_set():
                    return

                alts = [c["name"] for c in scored_cands if not c["selected"]]
                lower_chosen = bool(
                    scored_cands
                    and sel_entity
                    and _normalize_key(scored_cands[0]["name"]) != _normalize_key(sel_entity)
                )
                with self._lock:
                    job["stage_timings_ms"] = dict(timings)
                    job["candidates"] = [c["name"] for c in scored_cands]
                    job["probs"] = scored_cands
                    job["status"] = "done"
                    job["stage_label"] = "Complete"
                    job["trace_mode"] = "natural"
                    job["selection_mode"] = sess.get("selection_mode") or "most_likely"
                    job["selected_before_reply"] = False
                    job["lower_scoring_chosen"] = lower_chosen
                    job["provenance"]["candidate_scores"] = "verified" if scores_verified else "unavailable"
                    job["provenance"]["edges_hidden_output"] = (
                        "derived_from_candidate_prob" if scored_cands else "illustrative"
                    )
                    save_cached_core(
                        model_id,
                        prompt,
                        answer,
                        {
                            "selected_entity": sel_entity,
                            "selected_model": None,
                            "entity_category": ext.get("entity_category"),
                            "alternatives": alts,
                            "candidates": scored_cands,
                            "scores_verified": scores_verified,
                            "extraction_method": ext.get("extraction_method", ""),
                            "grounded_in_response": bool(ext.get("grounded_in_response")),
                            "no_discrete_entity": False,
                        },
                    )
                    sess["entity_analysis"] = {
                        **job,
                        "candidates": scored_cands,
                        "alternatives": alts,
                        "extraction_method": ext.get("extraction_method", ""),
                        "grounded_in_response": bool(ext.get("grounded_in_response")),
                    }

            except InterruptedError:
                return
            except TimeoutError as exc:
                if cancel_ev.is_set():
                    return
                with self._lock:
                    job["timed_out"] = True
                    job["status"] = "partial_error"
                    job["stage_label"] = "Timed out"
                    job["provenance"]["candidate_scores"] = "unavailable"
                    job["error"] = (
                        "Alternatives unavailable — showing the selected answer only"
                        if len(job.get("candidates") or []) <= 1
                        else f"Candidate scoring timed out ({exc}) — showing identified names only"
                    )
            except Exception as exc:
                if cancel_ev.is_set():
                    return
                with self._lock:
                    job["status"] = "partial_error"
                    job["stage_label"] = "Unavailable"
                    job["provenance"]["candidate_scores"] = "unavailable"
                    job["error"] = (
                        "Alternatives unavailable — showing the selected answer only"
                        if len(job.get("candidates") or []) <= 1
                        else f"Candidate scoring error: {exc}"
                    )

        threading.Thread(target=_worker, daemon=True).start()
        return dict(job)

    def request_stop(self, session_id: Optional[str] = None) -> bool:
        with self._lock:
            if session_id and session_id in self._stop_events:
                self._stop_events[session_id].set()
                return True
            if not session_id:
                for ev in self._stop_events.values():
                    ev.set()
                return len(self._stop_events) > 0
            return False

    def get_layer_detail(self, session_id: str, layer_index: int) -> Dict[str, Any]:
        sess = self.get_session(session_id)
        if not sess:
            raise KeyError(f"Session '{session_id}' not found")
        vecs = sess.get("_layer_vectors")
        summaries = sess.get("layer_summaries") or []
        if vecs is None or not summaries:
            raise ValueError("Hidden-state vectors are unavailable for this session")
        return ActivationExtractor.get_layer_detail(vecs, summaries, layer_index)

    def get_attention_heatmap(self, session_id: str, layer_index: int, head_index: int = 0) -> Dict[str, Any]:
        sess = self.get_session(session_id)
        if not sess:
            raise KeyError(f"Session '{session_id}' not found")
        attn_store = sess.get("_attention_store")
        if attn_store is None:
            raise ValueError("Attention matrices are unavailable for this session")
        return AttentionExtractor.get_attention_heatmap(attn_store, layer_index, head_index)

    def run_perturbation(
        self,
        session_id: str,
        modified_prompt: str,
    ) -> Dict[str, Any]:
        sess = self.get_session(session_id)
        if not sess:
            raise KeyError(f"Session '{session_id}' not found")
        self.model_manager.ensure_loaded(sess["model_id"])
        if self.model_manager.current_provider != "transformers":
            raise ValueError("Controlled input perturbation requires a Transformers model with logit access.")
        return evaluate_controlled_perturbation(
            model=self.model_manager.model,
            tokenizer=self.model_manager.tokenizer,
            original_prompt=sess["prompt"],
            modified_prompt=modified_prompt,
            history=sess.get("history", []),
        )

    def get_entity_analysis(self, session_id: str, block: int = 1) -> Dict[str, Any]:
        sess = self.get_session(session_id)
        if not sess:
            raise KeyError(f"Session '{session_id}' not found")

        use_llm = (
            self.model_manager.current_provider == "transformers"
            and self.model_manager.model is not None
            and self.model_manager.tokenizer is not None
        )
        result = extract_entity_trace(
            session=sess,
            model=self.model_manager.model if use_llm else None,
            tokenizer=self.model_manager.tokenizer if use_llm else None,
            block=block,
        )
        with self._lock:
            sess["entity_analysis"] = result
        return result

    def get_why_this_answer(self, session_id: str) -> Dict[str, Any]:
        sess = self.get_session(session_id)
        if not sess:
            raise KeyError(f"Session '{session_id}' not found")
        if sess.get("why_answer"):
            return sess["why_answer"]

        entity_analysis = self.get_entity_analysis(session_id)
        why_payload = build_why_this_answer(sess, entity_analysis)
        with self._lock:
            sess["why_answer"] = why_payload
        return why_payload

    def _stream_ollama(
        self,
        session_id: str,
        model_id: str,
        prompt: str,
        history: List[Dict[str, str]],
        inf_cfg: InferenceConfig,
        stop_event: threading.Event,
    ) -> Generator[Dict[str, Any], None, None]:
        """Fallback streaming for local Ollama daemon; explicitly flags unavailable internals."""
        ollama_name = model_id.replace("ollama:", "", 1)
        mem_before = get_memory_snapshot()
        t_start = time.perf_counter()

        yield {"event": "pipeline", "data": {"stage": "input", "status": "active"}}
        yield {
            "event": "init",
            "data": {
                "session_id": session_id,
                "model_id": model_id,
                "provider": "ollama",
                "architecture": None,
                "input_tokens": [],
                "input_token_ids": [],
                "embedding_info": None,
                "attention_available": False,
            },
        }

        messages = list(history) + [{"role": "user", "content": prompt}]
        payload = {
            "model": ollama_name,
            "messages": messages,
            "stream": True,
            "options": {
                "temperature": 0.0 if inf_cfg.sampling_strategy == "greedy" else inf_cfg.temperature,
                "top_k": inf_cfg.top_k,
                "top_p": inf_cfg.top_p,
                "num_predict": inf_cfg.max_new_tokens,
            },
        }
        if inf_cfg.seed is not None:
            payload["options"]["seed"] = inf_cfg.seed

        full_text = ""
        ttft_ms = 0.0
        step = 0
        eval_count = 0
        prompt_eval_count = 0

        with httpx.Client(timeout=120.0) as client:
            with client.stream("POST", f"{settings.OLLAMA_BASE_URL}/api/chat", json=payload) as resp:
                resp.raise_for_status()
                for line in resp.iter_lines():
                    if stop_event.is_set():
                        break
                    if not line:
                        continue
                    chunk = json.loads(line)
                    delta = (chunk.get("message") or {}).get("content", "")
                    if delta:
                        if step == 0:
                            ttft_ms = (time.perf_counter() - t_start) * 1000.0
                        full_text += delta
                        yield {"event": "pipeline", "data": {"stage": "output", "status": "active", "step": step}}
                        yield {
                            "event": "token",
                            "data": {
                                "step": step,
                                "token_id": None,
                                "token_text": delta,
                                "raw_token": delta,
                                "full_text": full_text,
                                "step_analysis": None,
                            },
                        }
                        step += 1
                    if chunk.get("done"):
                        eval_count = int(chunk.get("eval_count", step))
                        prompt_eval_count = int(chunk.get("prompt_eval_count", 0))

        total_ms = (time.perf_counter() - t_start) * 1000.0
        mem_after = get_memory_snapshot()
        metrics = compute_generation_metrics(
            input_token_count=prompt_eval_count,
            output_token_count=eval_count or step,
            ttft_ms=ttft_ms or total_ms,
            total_time_ms=total_ms,
            mem_before=mem_before,
            mem_after=mem_after,
            stop_reason="stopped_by_user" if stop_event.is_set() else "completed",
        )

        yield {
            "event": "final",
            "data": {
                "session_id": session_id,
                "model_id": model_id,
                "provider": "ollama",
                "prompt": prompt,
                "response": full_text,
                "input_tokens": [],
                "input_token_ids": [],
                "output_tokens": [],
                "output_token_ids": [],
                "embedding_info": None,
                "generation_steps": [],
                "layer_summaries": [],
                "_layer_vectors": None,
                "_attention_store": None,
                "attribution": None,
                "metrics": metrics,
                "capabilities": {
                    "hidden_states": False,
                    "attentions": False,
                    "logits": False,
                    "streaming": True,
                    "seed": True,
                },
                "unavailable_notes": [
                    "Ollama's standard /api/chat does not expose hidden states, attention matrices, or per-step vocab logits.",
                    "Select a PyTorch/Transformers model to inspect internal layers, attention heads, and token probability distributions.",
                ],
            },
        }

    def _stream_answer_first(
        self,
        session_id: str,
        request_id: str,
        req: ChatRequest,
        history_dicts: List[Dict[str, str]],
        stop_event: threading.Event,
    ) -> Generator[Dict[str, Any], None, None]:
        """
        Answer-first trace pipeline:
        1. Prefill original prompt -> emit init (Input & Hidden layers immediately).
        2. Run ONE short greedy helper call for JSON {"alternatives": [...]} candidates.
        3. Score every candidate in ONE batched forward pass reusing the cached prompt
           (ranked by mean per-token log-probability).
        4. Select the winning candidate BEFORE any chat text is generated.
        5. Stream the reply conditioned on the selected candidate.
        6. Verify the reply names the selected candidate (regenerate once if missed).
        """
        t_send = time.perf_counter()
        model = self.model_manager.model
        tokenizer = self.model_manager.tokenizer
        model_id = self.model_manager.current_model_id
        architecture = self.model_manager.current_architecture or {}
        device = architecture.get("device", "cpu")
        ana_cfg = req.analysis_config
        inf_cfg = req.inference_config

        yield {"event": "pipeline", "data": {"request_id": request_id, "stage": "input", "status": "active"}}
        yield {"event": "pipeline", "data": {"request_id": request_id, "stage": "tokenization", "status": "active"}}

        encoded, token_info = prepare_chat_inputs(tokenizer, req.prompt, history_dicts, device=device)
        input_ids = encoded["input_ids"]
        attention_mask = encoded["attention_mask"]
        input_len = int(input_ids.shape[1])

        yield {"event": "pipeline", "data": {"request_id": request_id, "stage": "embedding", "status": "active"}}
        yield {"event": "pipeline", "data": {"request_id": request_id, "stage": "transformer", "status": "active"}}

        with torch.no_grad():
            pre_out = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                past_key_values=None,
                use_cache=True,
                output_hidden_states=True,
                output_attentions=ana_cfg.inspect_attentions,
            )

        prefill_kv = pre_out.past_key_values
        prefill_first_logits = pre_out.logits[0, -1, :].detach().clone()
        token_embedding_info = inspect_tokens_and_embeddings(
            input_ids=input_ids,
            embedding_tensor=pre_out.hidden_states[0],
            tokenizer=tokenizer,
        )
        attention_store = (
            AttentionExtractor.extract_attention_store(pre_out.attentions, token_info["tokens"])
            if ana_cfg.inspect_attentions and getattr(pre_out, "attentions", None) is not None
            else None
        )
        prefill_layer_summaries = (
            extract_all_layer_summaries(pre_out.hidden_states, token_pos=-1)
            if ana_cfg.inspect_hidden_states and pre_out.hidden_states is not None
            else []
        )

        yield {
            "event": "init",
            "data": {
                "session_id": session_id,
                "request_id": request_id,
                "model_id": model_id,
                "provider": "transformers",
                "architecture": architecture,
                "input_tokens": token_info["tokens"],
                "input_token_ids": token_info["input_ids"],
                "embedding_info": token_embedding_info,
                "layer_summaries": prefill_layer_summaries,
                "attention_available": attention_store is not None,
                "user_token_span": [token_info["user_token_start"], token_info["user_token_end"]],
                "trace_mode": "answer_first",
                "selection_mode": ana_cfg.selection_mode,
            },
        }

        if stop_event.is_set():
            return

        input_words, extra_count = merge_subword_tokens(
            token_info["tokens"],
            [token_info["user_token_start"], token_info["user_token_end"]],
            max_words=6,
        )
        hidden_contract = build_hidden_contract({"layer_summaries": prefill_layer_summaries}, ana_cfg.selected_layer)

        # ---- STEP 2: Candidate helper call ----
        yield {
            "event": "entity_update",
            "data": {
                "request_id": request_id,
                "session_id": session_id,
                "stage": 1,
                "status": "running",
                "stage_label": "Finding candidates…",
                "input_words": input_words,
                "input_words_extra_count": extra_count,
                "hidden": hidden_contract,
                "trace_mode": "answer_first",
                "selection_mode": ana_cfg.selection_mode,
            },
        }

        t_cand0 = time.perf_counter()
        cand_names: List[str] = []
        no_discrete_entity = False
        candidate_note: Optional[str] = None
        fallback_note: Optional[str] = None
        helper_failed = False

        try:
            if ana_cfg.simulate_helper_failure:
                raise RuntimeError("Simulated candidate helper failure")
            cand_res = generate_answer_candidates_before_reply(
                prompt=req.prompt,
                model=model,
                tokenizer=tokenizer,
                history=history_dicts,
                cancel_event=stop_event,
                deadline=time.monotonic() + 45.0,
            )
            cand_names = cand_res.get("candidates") or []
            no_discrete_entity = bool(cand_res.get("no_discrete_entity"))
            candidate_note = cand_res.get("candidate_note")
        except InterruptedError:
            return
        except Exception as exc:
            helper_failed = True
            fallback_note = f"Candidate trace unavailable ({exc}) — answered naturally."

        candidates_ms = round((time.perf_counter() - t_cand0) * 1000.0, 1)
        if stop_event.is_set():
            return

        # Graceful fallback (helper failed/timed out OR open-ended question with no discrete entity)
        if helper_failed or no_discrete_entity or not cand_names:
            if not helper_failed and (no_discrete_entity or not cand_names):
                no_discrete_entity = True
                fallback_note = "No single discrete entity for this question — answering naturally."
                yield {
                    "event": "entity_update",
                    "data": {
                        "request_id": request_id,
                        "session_id": session_id,
                        "stage": 3,
                        "status": "done",
                        "stage_label": "Open-ended response",
                        "no_discrete_entity": True,
                        "candidates": [],
                        "probs": [],
                        "selected": None,
                        "fallback_note": fallback_note,
                        "trace_mode": "answer_first",
                        "timings_ms": {"candidates_ms": candidates_ms},
                    },
                }
            else:
                yield {
                    "event": "entity_update",
                    "data": {
                        "request_id": request_id,
                        "session_id": session_id,
                        "stage": 0,
                        "status": "partial_error",
                        "stage_label": "Natural fallback",
                        "error": fallback_note,
                        "fallback_note": fallback_note,
                        "trace_mode": "natural",
                        "timings_ms": {"candidates_ms": candidates_ms},
                    },
                }

            first_tok_ms: Optional[float] = None
            final_data: Optional[Dict[str, Any]] = None
            for evt in PredictionEngine.stream_generate(
                session_id=session_id,
                model=model,
                tokenizer=tokenizer,
                model_id=model_id,
                architecture=architecture,
                prompt=req.prompt,
                history=history_dicts,
                inf_cfg=inf_cfg,
                ana_cfg=ana_cfg,
                stop_event=stop_event,
                emit_init=False,
            ):
                if evt["event"] == "token":
                    if first_tok_ms is None:
                        first_tok_ms = round((time.perf_counter() - t_send) * 1000.0, 1)
                    yield {"event": "token", "data": {**evt["data"], "request_id": request_id}}
                elif evt["event"] == "pipeline":
                    yield {"event": "pipeline", "data": {**evt["data"], "request_id": request_id}}
                elif evt["event"] == "final":
                    final_data = dict(evt["data"])

            if final_data is not None:
                timings = {
                    "candidates_ms": candidates_ms,
                    "send_to_first_token_ms": first_tok_ms or round((time.perf_counter() - t_send) * 1000.0, 1),
                }
                effective_mode = "natural" if helper_failed else "answer_first"
                final_data["request_id"] = request_id
                final_data["trace_mode"] = effective_mode
                final_data["selection_mode"] = ana_cfg.selection_mode
                final_data["fallback_note"] = fallback_note
                final_data["timings_ms"] = timings
                final_data["needs_post_trace"] = bool(helper_failed)
                if no_discrete_entity and not helper_failed:
                    final_data["entity_analysis"] = {
                        "input_words": input_words,
                        "input_words_extra_count": extra_count,
                        "hidden": hidden_contract,
                        "candidates": [],
                        "probs": [],
                        "alternatives": [],
                        "selected_entity": None,
                        "selected": None,
                        "no_discrete_entity": True,
                        "trace_mode": "answer_first",
                        "selection_mode": ana_cfg.selection_mode,
                        "selected_before_reply": False,
                        "fallback_note": fallback_note,
                        "timings_ms": timings,
                        "extraction_method": "Answer-first helper (no discrete entity)",
                        "grounded_in_response": False,
                        "provenance": {
                            "candidate_scores": "unavailable",
                            "hidden_activations": "verified" if hidden_contract is not None else "unavailable",
                            "edges_input_hidden": "illustrative",
                            "edges_hidden_output": "illustrative",
                        },
                    }
                yield {"event": "final", "data": final_data}
            return

        # ---- STEP 2b: Surface candidate names immediately ----
        yield {
            "event": "entity_update",
            "data": {
                "request_id": request_id,
                "session_id": session_id,
                "stage": 2,
                "status": "running",
                "stage_label": "Scoring candidates…",
                "candidates": cand_names,
                "probs": [],
                "selected": None,
                "candidate_note": candidate_note,
                "trace_mode": "answer_first",
                "selection_mode": ana_cfg.selection_mode,
                "timings_ms": {"candidates_ms": candidates_ms},
            },
        }

        if stop_event.is_set():
            return

        # ---- STEP 3 & 4: Batched KV-cache scoring + selection BEFORE reply ----
        t_score0 = time.perf_counter()
        try:
            scored_cands, scores_verified = score_candidates_teacher_forced(
                prompt=req.prompt,
                candidates=cand_names,
                selected_entity=None,
                model=model,
                tokenizer=tokenizer,
                history=history_dicts,
                cancel_event=stop_event,
                deadline=time.monotonic() + 30.0,
                selection_mode=ana_cfg.selection_mode,
                temperature=inf_cfg.temperature,
                sampling_strategy=inf_cfg.sampling_strategy,
                seed=inf_cfg.seed,
                prefill_cache=prefill_kv,
                prefill_first_logits=prefill_first_logits,
                prefill_len=input_len,
            )
        except InterruptedError:
            return
        except Exception as exc:
            # Fallback cleanly if scoring raises
            fallback_note = f"Candidate scoring failed ({exc}) — answered naturally."
            yield {
                "event": "entity_update",
                "data": {
                    "request_id": request_id,
                    "session_id": session_id,
                    "stage": 0,
                    "status": "partial_error",
                    "stage_label": "Natural fallback",
                    "error": fallback_note,
                    "fallback_note": fallback_note,
                    "trace_mode": "natural",
                },
            }
            for evt in PredictionEngine.stream_generate(
                session_id=session_id,
                model=model,
                tokenizer=tokenizer,
                model_id=model_id,
                architecture=architecture,
                prompt=req.prompt,
                history=history_dicts,
                inf_cfg=inf_cfg,
                ana_cfg=ana_cfg,
                stop_event=stop_event,
                emit_init=False,
            ):
                if evt["event"] == "final":
                    d = dict(evt["data"])
                    d["request_id"] = request_id
                    d["trace_mode"] = "natural"
                    d["fallback_note"] = fallback_note
                    d["needs_post_trace"] = True
                    yield {"event": "final", "data": d}
                elif evt["event"] in ("token", "pipeline"):
                    yield {"event": evt["event"], "data": {**evt["data"], "request_id": request_id}}
            return

        scoring_ms = round((time.perf_counter() - t_score0) * 1000.0, 1)
        send_to_selected_ms = round((time.perf_counter() - t_send) * 1000.0, 1)

        chosen_item = next((c for c in scored_cands if c.get("selected")), scored_cands[0])
        chosen_name = chosen_item["name"]
        lower_scoring_chosen = bool(
            scored_cands and _normalize_key(scored_cands[0]["name"]) != _normalize_key(chosen_name)
        )
        timings_ms: Dict[str, float] = {
            "candidates_ms": candidates_ms,
            "scoring_ms": scoring_ms,
            "send_to_selected_ms": send_to_selected_ms,
        }

        yield {
            "event": "entity_update",
            "data": {
                "request_id": request_id,
                "session_id": session_id,
                "stage": 3,
                "status": "done",
                "stage_label": "Writing the reply…",
                "selected": chosen_name,
                "selected_entity": chosen_name,
                "candidates": [c["name"] for c in scored_cands],
                "probs": scored_cands,
                "no_discrete_entity": False,
                "trace_mode": "answer_first",
                "selection_mode": ana_cfg.selection_mode,
                "selected_before_reply": True,
                "lower_scoring_chosen": lower_scoring_chosen,
                "candidate_note": candidate_note,
                "timings_ms": dict(timings_ms),
                "provenance": {
                    "candidate_scores": "verified" if scores_verified else "unavailable",
                    "hidden_activations": "verified" if hidden_contract is not None else "unavailable",
                    "edges_input_hidden": "illustrative",
                    "edges_hidden_output": "derived_from_candidate_prob" if scored_cands else "illustrative",
                },
            },
        }

        if stop_event.is_set():
            return

        # ---- STEP 5: Generate reply conditioned on selected candidate ----
        cond_instr = (
            f"The answer to the user's question is: {chosen_name}. "
            "Write a short natural reply that states this answer first and then briefly explains."
        )
        first_tok_ms: Optional[float] = None
        final_data: Optional[Dict[str, Any]] = None

        for evt in PredictionEngine.stream_generate(
            session_id=session_id,
            model=model,
            tokenizer=tokenizer,
            model_id=model_id,
            architecture=architecture,
            prompt=req.prompt,
            history=history_dicts,
            inf_cfg=inf_cfg,
            ana_cfg=ana_cfg,
            stop_event=stop_event,
            system_instruction=cond_instr,
            emit_init=False,
        ):
            if evt["event"] == "token":
                if first_tok_ms is None:
                    first_tok_ms = round((time.perf_counter() - t_send) * 1000.0, 1)
                yield {"event": "token", "data": {**evt["data"], "request_id": request_id}}
            elif evt["event"] == "pipeline":
                yield {"event": "pipeline", "data": {**evt["data"], "request_id": request_id}}
            elif evt["event"] == "final":
                final_data = dict(evt["data"])

        if final_data is None:
            return

        # ---- STEP 6: Verify reply mentions selected candidate (regenerate once if not) ----
        verification_status = "stopped" if stop_event.is_set() else "verified"
        if not stop_event.is_set():
            if not reply_mentions_candidate(final_data.get("response", ""), chosen_name):
                yield {
                    "event": "reply_reset",
                    "data": {
                        "request_id": request_id,
                        "session_id": session_id,
                        "reason": "Regenerating reply to name the selected candidate…",
                    },
                }
                strict_instr = (
                    f"CRITICAL: You MUST explicitly name \"{chosen_name}\" as the answer in your very first sentence. "
                    f"Begin your reply directly with {chosen_name}, then briefly explain."
                )
                retry_final: Optional[Dict[str, Any]] = None
                for evt in PredictionEngine.stream_generate(
                    session_id=session_id,
                    model=model,
                    tokenizer=tokenizer,
                    model_id=model_id,
                    architecture=architecture,
                    prompt=req.prompt,
                    history=history_dicts,
                    inf_cfg=inf_cfg,
                    ana_cfg=ana_cfg,
                    stop_event=stop_event,
                    system_instruction=strict_instr,
                    emit_init=False,
                ):
                    if evt["event"] == "token":
                        yield {"event": "token", "data": {**evt["data"], "request_id": request_id}}
                    elif evt["event"] == "pipeline":
                        yield {"event": "pipeline", "data": {**evt["data"], "request_id": request_id}}
                    elif evt["event"] == "final":
                        retry_final = dict(evt["data"])

                if retry_final is not None:
                    final_data = retry_final
                if stop_event.is_set():
                    verification_status = "stopped"
                elif reply_mentions_candidate(final_data.get("response", ""), chosen_name):
                    verification_status = "regenerated_verified"
                else:
                    verification_status = "mismatch"

        timings_ms["send_to_first_token_ms"] = first_tok_ms or round((time.perf_counter() - t_send) * 1000.0, 1)
        timings_ms["total_ms"] = round((time.perf_counter() - t_send) * 1000.0, 1)

        # Preserve original user prompt tokens, embedding info & attention store in session
        final_data["prompt"] = req.prompt
        final_data["input_tokens"] = token_info["tokens"]
        final_data["input_token_ids"] = token_info["input_ids"]
        final_data["user_token_span"] = [token_info["user_token_start"], token_info["user_token_end"]]
        final_data["embedding_info"] = token_embedding_info
        final_data["_attention_store"] = attention_store
        final_data["request_id"] = request_id
        final_data["trace_mode"] = "answer_first"
        final_data["selection_mode"] = ana_cfg.selection_mode
        final_data["selected_before_reply"] = True
        final_data["verification_status"] = verification_status
        final_data["candidate_note"] = candidate_note
        final_data["timings_ms"] = timings_ms

        alts = [c["name"] for c in scored_cands if not c.get("selected")]
        final_data["entity_analysis"] = {
            "request_id": request_id,
            "session_id": session_id,
            "stage": 3,
            "status": "done",
            "stage_label": "Complete",
            "selected": chosen_name,
            "selected_entity": chosen_name,
            "selected_model": None,
            "entity_category": "Answer Entity",
            "alternatives": alts,
            "candidates": scored_cands,
            "probs": scored_cands,
            "no_discrete_entity": False,
            "trace_mode": "answer_first",
            "selection_mode": ana_cfg.selection_mode,
            "selected_before_reply": True,
            "lower_scoring_chosen": lower_scoring_chosen,
            "verification_status": verification_status,
            "candidate_note": candidate_note,
            "timings_ms": dict(timings_ms),
            "extraction_method": (
                f"Answer-first pre-selection ({'Most likely' if ana_cfg.selection_mode == 'most_likely' else 'Sampled'})"
            ),
            "grounded_in_response": verification_status in ("verified", "regenerated_verified"),
            "input_words": input_words,
            "input_words_extra_count": extra_count,
            "hidden": build_hidden_contract(final_data, ana_cfg.selected_layer),
            "provenance": {
                "candidate_scores": "verified" if scores_verified else "unavailable",
                "hidden_activations": "verified" if final_data.get("layer_summaries") else "unavailable",
                "edges_input_hidden": "illustrative",
                "edges_hidden_output": "derived_from_candidate_prob" if scored_cands else "illustrative",
            },
            "answer": final_data.get("response", ""),
        }

        yield {"event": "final", "data": final_data}

    def stream_chat(self, req: ChatRequest) -> Generator[Dict[str, Any], None, None]:
        # Cancel any prior in-flight generation & background entity job immediately
        self.request_stop()
        self.cancel_all_entity_jobs()

        session_id = req.session_id or str(uuid.uuid4())
        request_id = req.request_id or session_id
        stop_event = threading.Event()
        with self._lock:
            self._stop_events[session_id] = stop_event

        history_dicts = [{"role": m.role, "content": m.content} for m in req.history]
        t_start = time.perf_counter()

        try:
            with self._model_infer_lock:
                if stop_event.is_set():
                    return
                self.model_manager.ensure_loaded(req.model_id)
                provider = self.model_manager.current_provider
                model_id = self.model_manager.current_model_id

                if provider == "ollama":
                    if req.analysis_config.trace_mode == "answer_first":
                        yield {
                            "event": "entity_update",
                            "data": {
                                "request_id": request_id,
                                "session_id": session_id,
                                "stage": 0,
                                "status": "waiting",
                                "stage_label": "Natural fallback",
                                "fallback_note": "Answer-first log-prob scoring requires a local Transformers model; answered naturally.",
                                "trace_mode": "natural",
                            },
                        }
                    stream = self._stream_ollama(
                        session_id=session_id,
                        model_id=model_id,
                        prompt=req.prompt,
                        history=history_dicts,
                        inf_cfg=req.inference_config,
                        stop_event=stop_event,
                    )
                elif req.analysis_config.trace_mode == "answer_first":
                    stream = self._stream_answer_first(
                        session_id=session_id,
                        request_id=request_id,
                        req=req,
                        history_dicts=history_dicts,
                        stop_event=stop_event,
                    )
                else:
                    first_tok_ms: Optional[float] = None
                    def _natural_wrapped():
                        nonlocal first_tok_ms
                        for evt in PredictionEngine.stream_generate(
                            session_id=session_id,
                            model=self.model_manager.model,
                            tokenizer=self.model_manager.tokenizer,
                            model_id=model_id,
                            architecture=self.model_manager.current_architecture,
                            prompt=req.prompt,
                            history=history_dicts,
                            inf_cfg=req.inference_config,
                            ana_cfg=req.analysis_config,
                            stop_event=stop_event,
                        ):
                            if evt["event"] == "token":
                                if first_tok_ms is None:
                                    first_tok_ms = round((time.perf_counter() - t_start) * 1000.0, 1)
                                yield {"event": "token", "data": {**evt["data"], "request_id": request_id}}
                            elif evt["event"] in ("init", "pipeline"):
                                yield {"event": evt["event"], "data": {**evt["data"], "request_id": request_id}}
                            elif evt["event"] == "final":
                                d = dict(evt["data"])
                                d["request_id"] = request_id
                                d["trace_mode"] = "natural"
                                d["selection_mode"] = req.analysis_config.selection_mode
                                d["timings_ms"] = {
                                    "send_to_first_token_ms": first_tok_ms or round((time.perf_counter() - t_start) * 1000.0, 1),
                                }
                                yield {"event": "final", "data": d}
                            else:
                                yield evt
                    stream = _natural_wrapped()

                for event in stream:
                    if event["event"] == "final":
                        final_data = dict(event["data"])
                        final_data["history"] = history_dicts
                        self._save_session(session_id, final_data)
                        public_payload = {
                            k: v for k, v in final_data.items() if not k.startswith("_") and k != "history"
                        }
                        yield {"event": "final", "data": public_payload}
                    else:
                        yield event
        except Exception as exc:
            yield {"event": "error", "data": {"session_id": session_id, "request_id": request_id, "error": str(exc)}}
        finally:
            with self._lock:
                self._stop_events.pop(session_id, None)
