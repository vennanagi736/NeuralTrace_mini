"""
End-to-end integration test for NeuralTrace FastAPI backend + local AI models.
Tests real model loading, SSE streaming inference, hidden states, attention heatmaps,
perturbation explainability, tokenization, and multi-model comparison.
"""

import os
import sys
import json
from fastapi.testclient import TestClient

sys.path.insert(0, os.path.dirname(__file__))
from app.main import app


def parse_sse_events(raw_text: str):
    events = []
    for block in raw_text.split("\n\n"):
        block = block.strip()
        if not block:
            continue
        ev_name = "message"
        data_str = ""
        for line in block.split("\n"):
            if line.startswith("event:"):
                ev_name = line[6:].strip()
            elif line.startswith("data:"):
                data_str += line[5:].strip()
        if data_str:
            events.append((ev_name, json.loads(data_str)))
    return events


def main():
    with TestClient(app) as client:
        print("1. Checking /api/health...")
        r = client.get("/api/health")
        assert r.status_code == 200 and r.json()["status"] == "ok", r.text
        print("   PASS /api/health")

        print("2. Checking /api/models and /api/models/status...")
        models_res = client.get("/api/models").json()["models"]
        status_res = client.get("/api/models/status").json()
        print(f"   Models: {[m['id'] for m in models_res]}")
        print(f"   Status: {status_res['status']}, Current: {status_res['current_model_id']}")
        assert status_res["status"] == "ready"
        assert status_res["architecture"]["num_hidden_layers"] == 28
        print("   PASS auto-loaded Qwen2.5-1.5B-Instruct")

        print("3. Checking /api/inference/tokenize...")
        tok_r = client.post("/api/inference/tokenize", json={"prompt": "What is 2 + 2?"})
        assert tok_r.status_code == 200, tok_r.text
        tok_data = tok_r.json()
        assert len(tok_data["tokens"]) > 0
        print(f"   PASS tokenized ({len(tok_data['tokens'])} tokens)")

        print("4. Testing /api/chat/stream (real local inference + tensors)...")
        stream_payload = {
            "prompt": "What is the capital of France? Answer in one short sentence.",
            "history": [],
            "inference_config": {
                "temperature": 0.0,
                "top_k": 40,
                "top_p": 0.9,
                "max_new_tokens": 16,
                "sampling_strategy": "greedy",
                "seed": 42,
            },
            "analysis_config": {
                "selected_layer": 5,
                "inspect_hidden_states": True,
                "inspect_attentions": True,
                "inspect_probabilities": True,
            },
        }
        chat_r = client.post("/api/chat/stream", json=stream_payload)
        assert chat_r.status_code == 200, chat_r.text
        events = parse_sse_events(chat_r.text)
        ev_names = [e[0] for e in events]
        assert "init" in ev_names and "token" in ev_names and "final" in ev_names, f"Missing events: {ev_names}"

        final_data = [d for n, d in events if n == "final"][0]
        session_id = final_data["session_id"]
        print(f"   Response: {final_data['response']!r}")
        print(f"   Steps captured: {len(final_data['generation_steps'])}, Layers: {len(final_data['layer_summaries'])}")
        assert len(final_data["generation_steps"]) > 0
        assert len(final_data["layer_summaries"]) == 29
        assert final_data["attribution"] is not None and len(final_data["attribution"]["tokens"]) > 0
        print("   PASS streaming inference, prediction steps, layer summaries, and attribution")

        print("5. Testing /api/analysis/session/{id}/layer/5...")
        layer_r = client.get(f"/api/analysis/session/{session_id}/layer/5")
        assert layer_r.status_code == 200, layer_r.text
        layer_data = layer_r.json()
        assert len(layer_data["top_positive_neurons"]) == 8
        print(f"   PASS layer 5 stats: mean={layer_data['mean']}, l2={layer_data['l2_norm']}")

        print("6. Testing /api/analysis/session/{id}/attention?layer=2&head=3...")
        attn_r = client.get(f"/api/analysis/session/{session_id}/attention?layer=2&head=3")
        assert attn_r.status_code == 200, attn_r.text
        attn_data = attn_r.json()
        assert len(attn_data["matrix"]) == len(attn_data["tokens"])
        print(f"   PASS attention heatmap ({len(attn_data['tokens'])}x{len(attn_data['tokens'])})")

        print("7. Testing /api/analysis/perturbation...")
        pert_r = client.post(
            "/api/analysis/perturbation",
            json={
                "session_id": session_id,
                "modified_prompt": "What is the capital of Germany? Answer in one short sentence.",
            },
        )
        assert pert_r.status_code == 200, pert_r.text
        pert_data = pert_r.json()
        print(f"   PASS perturbation JS div={pert_data['js_divergence_bits']} bits, top_changed={pert_data['top_token_changed']}")

        print("8. Testing /api/comparison/run (Qwen2.5-1.5B-Instruct vs Qwen2.5-0.5B-Instruct)...")
        comp_r = client.post(
            "/api/comparison/run",
            json={
                "prompt": "Define entropy in one sentence.",
                "model_ids": ["Qwen/Qwen2.5-1.5B-Instruct", "Qwen/Qwen2.5-0.5B-Instruct"],
                "inference_config": {
                    "temperature": 0.0,
                    "top_k": 40,
                    "top_p": 0.9,
                    "max_new_tokens": 16,
                    "sampling_strategy": "greedy",
                    "seed": 42,
                },
            },
        )
        assert comp_r.status_code == 200, comp_r.text
        comp_data = comp_r.json()
        assert len(comp_data["models"]) == 2
        assert len(comp_data["pairwise"]) == 1
        pair = comp_data["pairwise"][0]
        print(f"   PASS comparison: similarity={pair['surface_similarity']}, JS_div={pair['distribution_comparison'].get('step0_js_divergence_bits')}")

        print("\nALL E2E BACKEND TESTS PASSED SUCCESSFULLY!")


if __name__ == "__main__":
    main()
