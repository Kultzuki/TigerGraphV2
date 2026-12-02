import math
import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import torch

from round2.config import ConfigurationError, LocalModelSettings
from round2.local_models import (
    DEFAULT_RERANK_INSTRUCTION,
    RERANK_PREFIX,
    RERANK_SUFFIX,
    LocalEmbedder,
    LocalReranker,
    clear_model_cache,
    resolve_device,
    warmup_local_models,
)


class LocalModelSettingsTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.env_file = Path(temp.name) / ".env"

    def test_defaults_and_env_overrides(self):
        self.env_file.write_text("", encoding="utf-8")
        with patch.dict(os.environ, {}, clear=True):
            cfg = LocalModelSettings.load(self.env_file)
            self.assertEqual(cfg.embed_provider, "local")
            self.assertEqual(cfg.embed_model, "Qwen/Qwen3-Embedding-0.6B")
            self.assertEqual(cfg.embed_dim, 512)
            self.assertEqual(cfg.rerank_model, "Qwen/Qwen3-Reranker-0.6B")
            self.assertEqual(cfg.device, "auto")

        self.env_file.write_text("ROUND2_EMBED_DIM=256\nROUND2_DEVICE=cpu\n", encoding="utf-8")
        with patch.dict(os.environ, {"ROUND2_EMBED_DIM": "768"}, clear=True):
            cfg = LocalModelSettings.load(self.env_file)
            self.assertEqual(cfg.embed_dim, 768)
            self.assertEqual(cfg.device, "cpu")

    def test_invalid_settings_raise_configuration_error(self):
        self.env_file.write_text("", encoding="utf-8")
        for key, value in [
            ("ROUND2_EMBED_PROVIDER", "openai"),
            ("ROUND2_EMBED_DIM", "0"),
            ("ROUND2_EMBED_DIM", "2048"),
            ("ROUND2_EMBED_DIM", "abc"),
            ("ROUND2_DEVICE", "tpu"),
            ("ROUND2_EMBED_MODEL", "   "),
            ("ROUND2_RERANK_MODEL", "   "),
        ]:
            with self.subTest(key=key, value=value), patch.dict(os.environ, {key: value}, clear=True):
                with self.assertRaises(ConfigurationError):
                    LocalModelSettings.load(self.env_file)


class ResolveDeviceTests(unittest.TestCase):
    def test_auto_priority_mps_then_cuda_then_cpu(self):
        with patch.object(torch.backends.mps, "is_available", return_value=True), \
             patch.object(torch.cuda, "is_available", return_value=True):
            self.assertEqual(resolve_device("auto"), "mps")

        with patch.object(torch.backends.mps, "is_available", return_value=False), \
             patch.object(torch.cuda, "is_available", return_value=True):
            self.assertEqual(resolve_device("auto"), "cuda")

        with patch.object(torch.backends.mps, "is_available", return_value=False), \
             patch.object(torch.cuda, "is_available", return_value=False):
            self.assertEqual(resolve_device("auto"), "cpu")

    def test_explicit_device_validation(self):
        with patch.object(torch.backends.mps, "is_available", return_value=False):
            with self.assertRaises(ConfigurationError):
                resolve_device("mps")
        with patch.object(torch.cuda, "is_available", return_value=False):
            with self.assertRaises(ConfigurationError):
                resolve_device("cuda")
        self.assertEqual(resolve_device("cpu"), "cpu")
        with self.assertRaises(ConfigurationError):
            resolve_device("invalid")


class LocalEmbedderTests(unittest.TestCase):
    def test_embed_queries_and_passages_with_mocked_sentence_transformer(self):
        mock_st_instance = MagicMock()
        q_vec = np.ones((1, 512), dtype=np.float32) / math.sqrt(512)
        p_vec = np.ones((2, 512), dtype=np.float32) / math.sqrt(512)
        mock_st_instance.encode.side_effect = [q_vec, p_vec]

        with patch("sentence_transformers.SentenceTransformer", return_value=mock_st_instance) as st_cls:
            embedder = LocalEmbedder("Qwen/Qwen3-Embedding-0.6B", dim=512, device="cpu")
            self.assertEqual(embedder.embed_queries([]), [])
            self.assertEqual(embedder.embed_passages([]), [])
            st_cls.assert_not_called()

            q_out = embedder.embed_queries(["how many started?"])
            p_out = embedder.embed_passages(["doc 1", "doc 2"])

        st_cls.assert_called_once()
        self.assertEqual(st_cls.call_args.kwargs["truncate_dim"], 512)
        self.assertEqual(st_cls.call_args.kwargs["device"], "cpu")
        self.assertEqual(len(q_out), 1)
        self.assertEqual(len(q_out[0]), 512)
        self.assertEqual(len(p_out), 2)
        self.assertEqual(mock_st_instance.encode.call_args_list[0].kwargs["prompt_name"], "query")
        self.assertNotIn("prompt_name", mock_st_instance.encode.call_args_list[1].kwargs)
        self.assertTrue(mock_st_instance.encode.call_args_list[0].kwargs["normalize_embeddings"])

    def test_rejects_wrong_dim_or_nan(self):
        mock_st_instance = MagicMock()
        mock_st_instance.encode.return_value = np.ones((1, 128), dtype=np.float32)
        with patch("sentence_transformers.SentenceTransformer", return_value=mock_st_instance):
            embedder = LocalEmbedder(dim=512, device="cpu")
            with self.assertRaises(ValueError):
                embedder.embed_passages(["bad dim"])

        mock_st_instance.encode.return_value = np.full((1, 512), float("nan"), dtype=np.float32)
        with patch("sentence_transformers.SentenceTransformer", return_value=mock_st_instance):
            embedder = LocalEmbedder(dim=512, device="cpu")
            with self.assertRaises(ValueError):
                embedder.embed_passages(["nan vec"])


class LocalRerankerTests(unittest.TestCase):
    def tearDown(self):
        clear_model_cache()

    def _mock_tokenizer(self):
        tok = MagicMock()
        tok.pad_token = "<pad>"
        tok.eos_token = "</s>"
        tok.convert_tokens_to_ids.side_effect = lambda t: {"yes": 1, "no": 0}[t]
        tok.encode.side_effect = lambda text, add_special_tokens=False: [10] if text == RERANK_PREFIX else [20]

        def tokenize_call(pairs, **kwargs):
            return {
                "input_ids": [
                    [
                        200 + idx,
                        1 if "one" in p else (2 if "two" in p else 0),
                        len(p),
                    ]
                    for idx, p in enumerate(pairs)
                ]
            }

        tok.side_effect = tokenize_call

        def pad_fn(encoded, **kwargs):
            return {"input_ids": torch.tensor(encoded["input_ids"], dtype=torch.long)}

        tok.pad.side_effect = pad_fn
        return tok

    def test_score_and_rerank_probabilities(self):
        tok = self._mock_tokenizer()
        def model_forward(**batch):
            ids = batch["input_ids"]
            logits = torch.zeros((ids.shape[0], 3, 5), dtype=torch.float32)
            for row_idx in range(ids.shape[0]):
                tag = int(ids[row_idx, 2].item())
                if tag == 1:  # "one" -> high yes
                    logits[row_idx, -1, 0] = 0.0
                    logits[row_idx, -1, 1] = 3.0
                elif tag == 2:  # "two" -> medium yes
                    logits[row_idx, -1, 0] = 1.0
                    logits[row_idx, -1, 1] = 1.0
                else:  # "zero" -> low yes
                    logits[row_idx, -1, 0] = 2.0
                    logits[row_idx, -1, 1] = 0.0
            return SimpleNamespace(logits=logits)

        mock_model = MagicMock(side_effect=model_forward)
        mock_model.to.return_value = mock_model
        mock_model.eval.return_value = mock_model

        with patch("transformers.AutoTokenizer.from_pretrained", return_value=tok), \
             patch("transformers.AutoModelForCausalLM.from_pretrained", return_value=mock_model):
            reranker = LocalReranker(device="cpu")
            self.assertEqual(reranker.score("q", []), [])
            items = [{"id": "d0", "text": "zero"}, {"id": "d1", "text": "one"}, {"id": "d2", "text": "two"}]
            ranked = reranker.rerank("q", items, top_k=2)

        self.assertEqual([r["id"] for r in ranked], ["d1", "d2"])
        self.assertAlmostEqual(ranked[0]["rerank_score"], float(torch.sigmoid(torch.tensor(3.0))), places=5)
        self.assertAlmostEqual(ranked[1]["rerank_score"], 0.5, places=5)

        # Verify official prefix/suffix wrapping and instruction formatting
        tok.encode.assert_any_call(RERANK_PREFIX, add_special_tokens=False)
        tok.encode.assert_any_call(RERANK_SUFFIX, add_special_tokens=False)
        formatted = LocalReranker.format_pair("my q", "my doc")
        self.assertIn(DEFAULT_RERANK_INSTRUCTION, formatted)
        self.assertIn("<Query>: my q", formatted)
        self.assertIn("<Document>: my doc", formatted)

    def test_mps_caps_batch_size_max_length_and_empties_cache(self):
        tok = self._mock_tokenizer()
        seen_max_lengths: list[int | None] = []
        base_tok = tok.side_effect

        def recording_tok(pairs, **kwargs):
            seen_max_lengths.append(kwargs.get("max_length"))
            return base_tok(pairs, **kwargs)

        tok.side_effect = recording_tok

        seen_devices: list[str] = []

        class _FakeTensor:
            def __init__(self, data: torch.Tensor):
                self._data = data
                self.shape = data.shape

            def to(self, dev):
                seen_devices.append(dev)
                return self._data

        def pad_fn(encoded, **kwargs):
            return {"input_ids": _FakeTensor(torch.tensor(encoded["input_ids"], dtype=torch.long))}

        tok.pad.side_effect = pad_fn

        batch_sizes: list[int] = []

        def model_forward(**batch):
            bsz = int(batch["input_ids"].shape[0])
            batch_sizes.append(bsz)
            logits = torch.zeros((bsz, 3, 5), dtype=torch.float32)
            logits[:, -1, 1] = 2.0
            return SimpleNamespace(logits=logits)

        mock_model = MagicMock(side_effect=model_forward)
        mock_model.to.return_value = mock_model
        mock_model.eval.return_value = mock_model

        with patch("round2.local_models.resolve_device", return_value="mps"), \
             patch("transformers.AutoTokenizer.from_pretrained", return_value=tok), \
             patch("transformers.AutoModelForCausalLM.from_pretrained", return_value=mock_model), \
             patch.object(torch.mps, "empty_cache", create=True) as empty_cache:
            reranker = LocalReranker(device="mps")
            self.assertEqual(reranker.max_length, 384)
            scores = reranker.score("q", [f"d{i}" for i in range(12)], batch_size=12)

        self.assertEqual(batch_sizes, [10, 2])
        self.assertEqual(seen_devices, ["mps", "mps"])
        self.assertEqual(seen_max_lengths, [382, 382])
        self.assertEqual(empty_cache.call_count, 1)
        self.assertEqual(len(scores), 12)
        self.assertTrue(all(isinstance(s, float) and 0.0 <= s <= 1.0 for s in scores))

    def test_length_sorted_batching_restores_original_order_and_clips_long_docs(self):
        tok = self._mock_tokenizer()
        seen_batches: list[list[str]] = []

        def recording_tok(pairs, **kwargs):
            seen_batches.append(list(pairs))
            return {"input_ids": [[len(p)] for p in pairs]}

        tok.side_effect = recording_tok

        def model_forward(**batch):
            lengths = batch["input_ids"][:, 1].to(torch.float32)
            logits = torch.zeros((lengths.shape[0], 2, 5), dtype=torch.float32)
            logits[:, -1, 1] = lengths / 100.0
            return SimpleNamespace(logits=logits)

        mock_model = MagicMock(side_effect=model_forward)
        mock_model.to.return_value = mock_model
        mock_model.eval.return_value = mock_model

        long_doc = (
            "Match Title [body]\n"
            + ("filler " * 350)
            + "needle_keyword_alpha appears here "
            + ("tail " * 250)
        )
        original_long_doc = long_doc
        docs = [long_doc, "short doc", "medium length document"]

        with patch("transformers.AutoTokenizer.from_pretrained", return_value=tok), \
             patch("transformers.AutoModelForCausalLM.from_pretrained", return_value=mock_model):
            reranker = LocalReranker(device="cpu", max_doc_chars=1600)
            scores = reranker.score("find needle_keyword_alpha", docs, batch_size=2)

        # Batch 1 had the two shortest docs, batch 2 had the clipped long doc
        self.assertEqual(len(seen_batches), 2)
        self.assertIn("short doc", seen_batches[0][0])
        self.assertIn("medium length document", seen_batches[0][1])
        self.assertIn("Match Title [body]\n", seen_batches[1][0])
        self.assertIn("needle_keyword_alpha", seen_batches[1][0])
        self.assertLessEqual(len(seen_batches[1][0]), 1600 + 200)
        # Caller string is untouched
        self.assertEqual(docs[0], original_long_doc)
        # Scores are restored to original [long, short, medium] order
        self.assertGreater(scores[0], scores[2])
        self.assertGreater(scores[2], scores[1])

    def test_mps_oom_falls_back_to_batch_size_2(self):
        tok = self._mock_tokenizer()
        tok.side_effect = lambda pairs, **kwargs: {"input_ids": [[len(p)] for p in pairs]}

        class _FakeTensor:
            def __init__(self, data: torch.Tensor):
                self._data = data
                self.shape = data.shape

            def to(self, _dev):
                return self._data

        tok.pad.side_effect = lambda encoded, **kwargs: {
            "input_ids": _FakeTensor(torch.tensor(encoded["input_ids"], dtype=torch.long))
        }

        attempted_batch_sizes: list[int] = []

        def oom_then_ok(**batch):
            bsz = int(batch["input_ids"].shape[0])
            attempted_batch_sizes.append(bsz)
            if bsz > 2:
                raise RuntimeError("MPS backend out of memory")
            lengths = batch["input_ids"][:, 1].to(torch.float32)
            logits = torch.zeros((bsz, 2, 5), dtype=torch.float32)
            logits[:, -1, 1] = lengths / 100.0
            return SimpleNamespace(logits=logits)

        mock_model = MagicMock(side_effect=oom_then_ok)
        mock_model.to.return_value = mock_model
        mock_model.eval.return_value = mock_model

        docs = ["zzzzzz", "a", "bbbb", "cc", "ddd"]
        with patch("round2.local_models.resolve_device", return_value="mps"), \
             patch("transformers.AutoTokenizer.from_pretrained", return_value=tok), \
             patch("transformers.AutoModelForCausalLM.from_pretrained", return_value=mock_model), \
             patch.object(torch.mps, "empty_cache", create=True) as empty_cache:
            reranker = LocalReranker(device="mps")
            scores = reranker.score("q", docs, batch_size=8)

        self.assertEqual(attempted_batch_sizes, [5, 2, 2, 1])
        self.assertEqual(empty_cache.call_count, 2)  # once on OOM, once in finally
        # Original order preserved: "zzzzzz" (idx 0) > "bbbb" (idx 2) > "ddd" (idx 4) > "cc" (idx 3) > "a" (idx 1)
        self.assertGreater(scores[0], scores[2])
        self.assertGreater(scores[2], scores[4])
        self.assertGreater(scores[4], scores[3])
        self.assertGreater(scores[3], scores[1])

        # Non-OOM RuntimeError must propagate
        mock_model.side_effect = RuntimeError("shape mismatch")
        with patch("round2.local_models.resolve_device", return_value="mps"), \
             patch("transformers.AutoTokenizer.from_pretrained", return_value=tok), \
             patch("transformers.AutoModelForCausalLM.from_pretrained", return_value=mock_model), \
             patch.object(torch.mps, "empty_cache", create=True):
            reranker2 = LocalReranker(device="mps")
            with self.assertRaisesRegex(RuntimeError, "shape mismatch"):
                reranker2.score("q", docs, batch_size=8)

    def test_warmup_local_models_loads_and_warms_both(self):
        fake_embedder = MagicMock()
        fake_reranker = MagicMock()
        with patch("round2.local_models.get_embedder", return_value=fake_embedder) as ge, \
             patch("round2.local_models.get_reranker", return_value=fake_reranker) as gr:
            cfg = LocalModelSettings(device="cpu")
            emb, rer = warmup_local_models(cfg)
        self.assertIs(emb, fake_embedder)
        self.assertIs(rer, fake_reranker)
        ge.assert_called_once_with(cfg)
        gr.assert_called_once_with(cfg)
        fake_embedder._load.assert_called_once_with()
        fake_embedder.embed_queries.assert_called_once_with(["warmup"])
        fake_reranker._load.assert_called_once_with()
        fake_reranker.score.assert_called_once_with("warmup", ["warmup"])
