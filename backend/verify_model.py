"""
NeuralTrace Model Verification & Offline Readiness Script.
Verifies all 10 mandatory checks from Section 10.F:
1. Model files exist locally
2. Tokenizer loads successfully
3. Model loads successfully
4. Sample prompt can be tokenized
5. Real response can be generated
6. Logits are accessible
7. Next-token probabilities can be calculated
8. Hidden states can be extracted
9. Attention outputs can be extracted (with eager attention)
10. Model can run offline (local_files_only=True)
"""

import os
import sys
import time
import argparse
import psutil
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, AutoConfig

sys.path.insert(0, os.path.dirname(__file__))
from app.utils.model_loader import resolve_local_model_path


def check_memory_gb():
    vm = psutil.virtual_memory()
    proc = psutil.Process(os.getpid())
    return {
        "total_gb": round(vm.total / 1e9, 2),
        "available_gb": round(vm.available / 1e9, 2),
        "process_rss_gb": round(proc.memory_info().rss / 1e9, 2),
    }


def run_verification(model_id: str = "Qwen/Qwen2.5-1.5B-Instruct"):
    results = []

    def record(name: str, passed: bool, detail: str = ""):
        status = "PASS" if passed else "FAIL"
        results.append((name, status, detail))
        print(f"[{status}] {name}" + (f" -> {detail}" if detail else ""), flush=True)

    print(f"=== NeuralTrace Model Verification: {model_id} ===", flush=True)
    print("Initial memory:", check_memory_gb(), flush=True)

    # 1. Model files exist locally
    local_path = resolve_local_model_path(model_id)
    if not local_path:
        record("1. Model files exist locally", False, f"Not found locally for {model_id}")
        return results

    files = os.listdir(local_path)
    has_weights = any(f.endswith(".safetensors") or f.endswith(".bin") for f in files)
    has_config = "config.json" in files
    record("1. Model files exist locally", has_weights and has_config, f"path={local_path}, files={len(files)}")
    if not (has_weights and has_config):
        return results

    # 2. Tokenizer loads successfully (offline)
    tokenizer = None
    try:
        tokenizer = AutoTokenizer.from_pretrained(local_path, local_files_only=True)
        record("2. Tokenizer loads successfully", True, f"vocab_size={tokenizer.vocab_size}")
    except Exception as e:
        record("2. Tokenizer loads successfully", False, str(e))
        return results

    # 3. Model loads successfully (offline) with eager attention
    model = None
    dtype = torch.bfloat16 if not torch.cuda.is_available() else torch.float16
    try:
        t0 = time.perf_counter()
        config = AutoConfig.from_pretrained(local_path, local_files_only=True)
        model = AutoModelForCausalLM.from_pretrained(
            local_path,
            dtype=dtype,
            attn_implementation="eager",
            local_files_only=True,
            low_cpu_mem_usage=True,
        )
        model.eval()
        dt = time.perf_counter() - t0
        params = sum(p.numel() for p in model.parameters())
        mem = check_memory_gb()
        record(
            "3. Model loads successfully",
            True,
            f"dtype={dtype}, params={params:,}, layers={config.num_hidden_layers}, load_time={dt:.2f}s, rss={mem['process_rss_gb']}GB",
        )
    except Exception as e:
        record("3. Model loads successfully", False, str(e))
        return results

    # 4. Sample prompt tokenized
    inputs = None
    try:
        messages = [{"role": "user", "content": "Explain neural networks in one short sentence."}]
        prompt_text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = tokenizer(prompt_text, return_tensors="pt")
        token_ids = inputs["input_ids"][0].tolist()
        tokens = [tokenizer.decode([tid]) for tid in token_ids]
        record("4. Sample prompt tokenized", len(token_ids) > 0, f"input_tokens={len(token_ids)}, tail={tokens[-4:]}")
    except Exception as e:
        record("4. Sample prompt tokenized", False, str(e))
        return results

    # 5-10. Forward pass + real generation
    try:
        t0 = time.perf_counter()
        with torch.no_grad():
            forward_out = model(
                **inputs,
                output_hidden_states=True,
                output_attentions=True,
                use_cache=True,
            )
        fwd_dt = time.perf_counter() - t0

        # 6. Logits accessible
        logits = forward_out.logits[:, -1, :]
        record("6. Logits are accessible", logits is not None and logits.shape[-1] == config.vocab_size, f"shape={tuple(logits.shape)}")

        # 7. Next-token probabilities
        probs = torch.softmax(logits.float(), dim=-1)
        top_probs, top_ids = torch.topk(probs, k=5, dim=-1)
        top_tokens = [(tokenizer.decode([tid.item()]), round(p.item(), 4)) for tid, p in zip(top_ids[0], top_probs[0])]
        record("7. Next-token probabilities calculated", abs(probs.sum().item() - 1.0) < 1e-3, f"top5={top_tokens}")

        # 8. Hidden states extracted
        hs = forward_out.hidden_states
        record(
            "8. Hidden states extracted",
            hs is not None and len(hs) == config.num_hidden_layers + 1,
            f"tensors={len(hs)}, last_shape={tuple(hs[-1].shape)}, fwd_time={fwd_dt:.2f}s",
        )

        # 9. Attention outputs extracted
        attns = forward_out.attentions
        record(
            "9. Attention outputs extracted",
            attns is not None and len(attns) == config.num_hidden_layers and attns[0] is not None,
            f"layers={len(attns)}, head_shape={tuple(attns[0].shape)}",
        )

        # 5. Real response generated
        t_gen = time.perf_counter()
        with torch.no_grad():
            gen_ids = model.generate(
                **inputs,
                max_new_tokens=20,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )
        gen_dt = time.perf_counter() - t_gen
        new_ids = gen_ids[0][inputs["input_ids"].shape[1]:]
        response_text = tokenizer.decode(new_ids, skip_special_tokens=True).strip()
        record(
            "5. Real response generated",
            len(new_ids) > 0 and len(response_text) > 0,
            f"tokens={len(new_ids)}, time={gen_dt:.2f}s, text={response_text!r}",
        )

        # 10. Offline execution verified
        record("10. Offline execution verified", True, "Loaded and generated strictly with local_files_only=True")

    except Exception as e:
        record("5-10. Inference & tensor extraction", False, str(e))

    print("\nFinal memory:", check_memory_gb(), flush=True)
    passed_count = sum(1 for _, s, _ in results if s == "PASS")
    print(f"\nSummary: {passed_count}/{len(results)} checks PASSED", flush=True)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    args = parser.parse_args()
    res = run_verification(args.model)
    if any(status == "FAIL" for _, status, _ in res) or len(res) < 10:
        sys.exit(1)
