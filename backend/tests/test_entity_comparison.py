"""
Unit tests for subword merging, peer candidate filtering/normalization,
teacher-forced sequence log-probability scoring, and data contract validation.
"""

import os
import sys
import unittest
from types import SimpleNamespace
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from app.analysis.entity_comparison import (
    merge_subword_tokens,
    normalize_and_filter_candidates,
    score_candidates_teacher_forced,
    extract_entity_trace,
    extract_core_answer_stage1,
    reply_mentions_candidate,
)
from app.analysis.layer_analysis import summarize_hidden_state_tensor


class _MiniTokenizer:
    eos_token_id = 0
    pad_token_id = 0
    chat_template = None
    vocab = {"prompt": 1, "Alpha": 2, "Beta": 3, "Gamma": 4}

    def __call__(self, text, add_special_tokens=False):
        ids = [self.vocab.get(w, 1) for w in text.split()]
        return {"input_ids": ids or [1]}


class _MiniCausalModel:
    def __init__(self):
        self._p = torch.nn.Parameter(torch.zeros(1))

    def parameters(self):
        return iter([self._p])

    def __call__(self, input_ids, attention_mask=None, use_cache=False):
        bsz, seq_len = input_ids.shape
        logits = torch.zeros((bsz, seq_len, 10), dtype=torch.float32)
        # Prefer token 2 ("Alpha") > token 3 ("Beta") > token 4 ("Gamma")
        logits[:, :, 2] = 3.0
        logits[:, :, 3] = 1.5
        logits[:, :, 4] = 0.2
        return SimpleNamespace(logits=logits)


class TestEntityComparison(unittest.TestCase):
    def test_merge_subword_tokens_joins_split_words(self):
        tokens = [
            "<|im_start|>", "user", "\n",
            "What", " is", " the", " famous", " street", " food", " of", " m", "umbai", "?",
            "<|im_end|>",
        ]
        words, extra = merge_subword_tokens(tokens, user_token_span=[3, 13], max_words=6)
        texts = [w["text"] for w in words]
        self.assertIn("mumbai", texts)
        mumbai_item = next(w for w in words if w["text"] == "mumbai")
        self.assertEqual(mumbai_item["tokens"], [" m", "umbai"])
        self.assertGreaterEqual(extra, 0)
        self.assertLessEqual(len(words), 6)

    def test_merge_subword_tokens_keeps_stopwords_for_short_questions(self):
        tokens = ["What", " is", " Paris", "?"]
        words, extra = merge_subword_tokens(tokens, max_words=6)
        self.assertEqual([w["text"] for w in words], ["What", "is", "Paris"])
        self.assertEqual(extra, 0)

    def test_normalize_and_filter_rejects_stopwords_categories_and_paraphrases(self):
        prompt = "What is the famous street food of Mumbai?"
        raw = [
            "The",
            "Mumbai Street Food",
            "Indian Fast Food",
            "Famous Street Food",
            "Pav Bhaji",
            "pav bhaji",
            "Vada Pav Sandwich",
            "Misal Pav",
            "Pani Puri",
            "Bhel Puri",
        ]
        filtered = normalize_and_filter_candidates(raw, selected_entity="Vada Pav", prompt=prompt, max_candidates=5)
        self.assertEqual(filtered[0], "Vada Pav")
        for bad in ("The", "Mumbai Street Food", "Indian Fast Food", "Famous Street Food", "Vada Pav Sandwich"):
            self.assertNotIn(bad, filtered)
        self.assertIn("Pav Bhaji", filtered)
        self.assertIn("Misal Pav", filtered)
        self.assertEqual(len(filtered), 5)

    def test_teacher_forced_scoring_softmax_sums_to_one(self):
        model = _MiniCausalModel()
        tok = _MiniTokenizer()
        scored, verified = score_candidates_teacher_forced(
            prompt="prompt",
            candidates=["Beta", "Alpha", "Gamma"],
            selected_entity="Alpha",
            model=model,
            tokenizer=tok,
        )
        self.assertTrue(verified)
        self.assertAlmostEqual(sum(c["prob"] for c in scored), 1.0, places=4)
        self.assertEqual(scored[0]["name"], "Alpha")
        self.assertTrue(scored[0]["selected"])
        self.assertGreater(scored[0]["prob"], scored[1]["prob"])

    def test_summarize_hidden_state_top_dims_deterministic(self):
        t = torch.zeros((1, 2, 16), dtype=torch.float32)
        t[0, -1, 3] = -4.5
        t[0, -1, 7] = 3.2
        t[0, -1, 1] = 2.1
        t[0, -1, 12] = -1.9
        t[0, -1, 9] = 1.4
        s = summarize_hidden_state_tensor(t, layer_index=1, name="Block 1")
        self.assertEqual(len(s["top_dims"]), 5)
        self.assertEqual(s["top_dims"][0]["index"], 3)
        self.assertAlmostEqual(s["top_dims"][0]["value"], -4.5, places=3)

    def test_contract_validation_without_model_handles_gracefully(self):
        fake_session = {
            "model_id": "offline-none",
            "prompt": "Explain how photosynthesis works",
            "response": "Photosynthesis converts light energy into chemical energy in plants.",
            "input_tokens": ["Explain", " how", " photo", "synthesis", " works"],
            "user_token_span": [0, 5],
            "layer_summaries": [
                {
                    "layer_index": 0,
                    "name": "Embedding",
                    "shape": [1, 5, 1536],
                    "l2_norm": 12.34,
                    "top_dims": [{"index": 10, "value": 1.2}],
                },
                {
                    "layer_index": 1,
                    "name": "Block 1",
                    "shape": [1, 5, 1536],
                    "l2_norm": 21.5,
                    "top_dims": [{"index": 42, "value": -2.3}],
                },
            ],
        }
        res = extract_entity_trace(fake_session, model=None, tokenizer=None, block=1)
        self.assertEqual(res["hidden"]["block"], 1)
        self.assertEqual(res["hidden"]["dim"], 1536)
        self.assertEqual(res["provenance"]["edges_input_hidden"], "illustrative")
        self.assertEqual(res["provenance"]["hidden_activations"], "verified")

    def test_disclaimer_answer_extracts_real_entity_not_disclaimer(self):
        prompt = "Which is the most famous car in India?"
        reply = (
            "As an AI, I do not have personal opinions or preferences. "
            "However, I can provide you with factual information. "
            "In India, the most famous car is the Maruti Suzuki Alto, widely known for affordability."
        )
        res = extract_core_answer_stage1(prompt, reply, model=None, tokenizer=None)
        self.assertEqual(res["selected_entity"], "Maruti Suzuki Alto")
        self.assertFalse(res["no_discrete_entity"])

    def test_variant_merging_collapses_maruti_swift_variants(self):
        prompt = "Which is the most famous car in India?"
        raw = [
            "Maruti Swift",
            "Maruti Suzuki Swift",
            "Swift",
            "Tata Nano",
            "Honda City",
            "Hyundai i20",
        ]
        cleaned = normalize_and_filter_candidates(raw, selected_entity=None, prompt=prompt, max_candidates=5)
        self.assertIn("Maruti Suzuki Swift", cleaned)
        self.assertNotIn("Maruti Swift", cleaned)
        self.assertNotIn("Swift", cleaned)
        self.assertEqual(cleaned, ["Maruti Suzuki Swift", "Tata Nano", "Honda City", "Hyundai i20"])

    def test_mean_logprob_removes_length_bias_and_selects_argmax(self):
        class _LenTok:
            eos_token_id = 0
            pad_token_id = 0
            chat_template = None
            vocab = {"prompt": 1, "Long": 2, "Winner": 3, "Short": 4}

            def __call__(self, text, add_special_tokens=False):
                return {"input_ids": [self.vocab.get(w, 1) for w in text.split()] or [1]}

        class _LenModel:
            def __init__(self):
                self._p = torch.nn.Parameter(torch.zeros(1))

            def parameters(self):
                return iter([self._p])

            def __call__(self, input_ids, attention_mask=None, use_cache=False):
                bsz, seq_len = input_ids.shape
                logits = torch.zeros((bsz, seq_len, 10), dtype=torch.float32)
                # "Long Winner" (2 toks) has higher per-token logit (4.0 each) than "Short" (1 tok, logit 2.0),
                # even if 2 tokens accumulate two negative log-probs. With mean log-prob, "Long Winner" wins!
                logits[:, :, 2] = 4.0
                logits[:, :, 3] = 4.0
                logits[:, :, 4] = 2.0
                return SimpleNamespace(logits=logits)

        scored, verified = score_candidates_teacher_forced(
            prompt="prompt",
            candidates=["Short", "Long Winner"],
            selected_entity=None,
            model=_LenModel(),
            tokenizer=_LenTok(),
            selection_mode="most_likely",
        )
        self.assertTrue(verified)
        self.assertEqual(scored[0]["name"], "Long Winner")
        self.assertTrue(scored[0]["selected"])
        self.assertGreater(scored[0]["mean_logprob"], scored[1]["mean_logprob"])

    def test_reply_mentions_candidate_case_and_punctuation_insensitive(self):
        self.assertTrue(reply_mentions_candidate("The maruti-suzuki swift is iconic.", "Maruti Suzuki Swift"))
        self.assertTrue(reply_mentions_candidate("Paris, the capital of France, is famous.", "Paris"))
        self.assertFalse(reply_mentions_candidate("Honda City is a very popular sedan.", "Maruti Suzuki Swift"))


if __name__ == "__main__":
    unittest.main()
