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
    resolve_device,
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
    def _mock_tokenizer(self):
        tok = MagicMock()
        tok.pad_token = "<pad>"
        tok.eos_token = "</s>"
        tok.convert_tokens_to_ids.side_effect = lambda t: {"yes": 1, "no": 0}[t]
        tok.encode.side_effect = lambda text, add_special_tokens=False: [10] if text == RERANK_PREFIX else [20]

        def tokenize_call(pairs, **kwargs):
            return {"input_ids": [[100 + i] for i in range(len(pairs))]}

        tok.side_effect = tokenize_call

        def pad_fn(encoded, **kwargs):
            return {"input_ids": torch.tensor(encoded["input_ids"], dtype=torch.long)}

        tok.pad.side_effect = pad_fn
        return tok

    def test_score_and_rerank_probabilities(self):
        tok = self._mock_tokenizer()
        # 3 docs: doc0 low yes, doc1 high yes, doc2 medium yes
        logits_tensor = torch.zeros((3, 3, 5), dtype=torch.float32)
        logits_tensor[0, -1, 0] = 2.0  # no
        logits_tensor[0, -1, 1] = 0.0  # yes
        logits_tensor[1, -1, 0] = 0.0  # no
        logits_tensor[1, -1, 1] = 3.0  # yes
        logits_tensor[2, -1, 0] = 1.0  # no
        logits_tensor[2, -1, 1] = 1.0  # yes

        mock_model = MagicMock()
        mock_model.to.return_value = mock_model
        mock_model.eval.return_value = mock_model
        mock_model.return_value = SimpleNamespace(logits=logits_tensor)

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
            self.assertEqual(reranker.max_length, 2048)
            scores = reranker.score("q", ["d0", "d1", "d2", "d3", "d4"], batch_size=8)

        self.assertEqual(batch_sizes, [2, 2, 1])
        self.assertEqual(seen_devices, ["mps", "mps", "mps"])
        self.assertEqual(seen_max_lengths, [2046, 2046, 2046])
        self.assertEqual(empty_cache.call_count, 3)
        self.assertEqual(len(scores), 5)
        self.assertTrue(all(isinstance(s, float) and 0.0 <= s <= 1.0 for s in scores))
