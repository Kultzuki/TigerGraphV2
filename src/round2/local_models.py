"""Local Apple Silicon MPS / CPU embedding and reranking models for V3 GraphRAG."""

from __future__ import annotations

import inspect
import math
import re
import threading
from collections.abc import Callable
from typing import Any

from .config import ConfigurationError, LocalModelSettings

DEFAULT_RERANK_INSTRUCTION = (
    "Given a web search query, retrieve relevant passages that answer the query"
)
RERANK_PREFIX = (
    "<|im_start|>system\n"
    "Judge whether the Document meets the requirements based on the Query and the Instruct provided. "
    'Note that the answer can only be "yes" or "no".<|im_end|>\n'
    "<|im_start|>user\n"
)
RERANK_SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
_TERM_RE = re.compile(r"[a-z0-9]+")
_RERANK_STOPWORDS = frozenset({
    "about", "after", "all", "also", "and", "another", "any", "are", "been", "before",
    "being", "between", "both", "could", "does", "doing", "each", "from", "have", "having",
    "here", "hers", "herself", "himself", "into", "just", "many", "more", "most", "much",
    "neither", "none", "only", "other", "ours", "ourselves", "over", "same", "should",
    "some", "such", "than", "that", "their", "theirs", "them", "themselves", "then",
    "there", "these", "they", "this", "those", "through", "under", "very", "what", "when",
    "where", "which", "while", "whom", "whose", "will", "with", "would", "your", "yours",
})


def _clip_document_for_rerank(query: str, document: str, max_chars: int = 1600) -> str:
    """Query-center-clip long passages around distinctive query terms while keeping any header line."""
    if len(document) <= max_chars:
        return document

    header_prefix = ""
    body = document
    budget = max_chars
    if "\n" in document:
        header, rest = document.split("\n", 1)
        if len(header) <= 200:
            header_prefix = header + "\n"
            body = rest
            budget = max(128, max_chars - len(header_prefix))

    if len(body) <= budget:
        return header_prefix + body

    raw_tokens = _TERM_RE.findall(query.casefold())
    distinctive = [t for t in dict.fromkeys(raw_tokens) if len(t) > 3 and t not in _RERANK_STOPWORDS]
    if not distinctive:
        distinctive = [t for t in dict.fromkeys(raw_tokens) if len(t) >= 2 and t not in _RERANK_STOPWORDS]

    folded_body = body.casefold()
    if len(folded_body) != len(body):
        folded_body = body.lower()
    if len(folded_body) != len(body):
        folded_body = body

    first_hit: int | None = None
    for tok in distinctive:
        idx = folded_body.find(tok)
        if idx != -1 and (first_hit is None or idx < first_hit):
            first_hit = idx

    start = max(0, min(first_hit - budget // 4, len(body) - budget)) if first_hit is not None else 0
    return header_prefix + body[start : start + budget]


def _is_oom_error(exc: RuntimeError) -> bool:
    msg = str(exc).lower()
    return any(tok in msg for tok in ("out of memory", "oom", "invalid buffer size", "failed to allocate"))


def resolve_device(requested: str = "auto") -> str:
    """Resolve the PyTorch compute device, preferring Apple Silicon MPS in auto mode."""
    import torch

    choice = (requested or "auto").strip().lower()
    if choice == "auto":
        if torch.backends.mps.is_available():
            return "mps"
        if torch.cuda.is_available():
            return "cuda"
        return "cpu"
    if choice == "mps":
        if not torch.backends.mps.is_available():
            raise ConfigurationError("ROUND2_DEVICE=mps requested, but MPS is not available.")
        return "mps"
    if choice == "cuda":
        if not torch.cuda.is_available():
            raise ConfigurationError("ROUND2_DEVICE=cuda requested, but CUDA is not available.")
        return "cuda"
    if choice == "cpu":
        return "cpu"
    raise ConfigurationError("ROUND2_DEVICE must be auto, mps, cuda, or cpu.")


def _preferred_dtype(device: str) -> Any:
    """Use bfloat16 on MPS/CUDA to avoid float16 overflow in Qwen3 attention/layernorm."""
    import torch

    return torch.bfloat16 if device in {"mps", "cuda"} else torch.float32


def _dtype_kwargs(fn: Any, dtype: Any) -> dict[str, Any]:
    """Pass `dtype` on transformers >= 5 / modern APIs, falling back to `torch_dtype`."""
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return {"dtype": dtype}
    if "dtype" in params:
        return {"dtype": dtype}
    if "torch_dtype" in params:
        return {"torch_dtype": dtype}
    return {"dtype": dtype}


def _validate_vectors(vectors: Any, expected_dim: int) -> list[list[float]]:
    """Convert embedding matrix to Python floats and verify shape and finiteness."""
    rows: list[list[float]] = []
    raw_rows = vectors.tolist() if hasattr(vectors, "tolist") else list(vectors)
    for row in raw_rows:
        floats = [float(x) for x in row]
        if len(floats) != expected_dim:
            raise ValueError(f"Expected embedding dim {expected_dim}, got {len(floats)}.")
        if not all(math.isfinite(x) for x in floats):
            raise ValueError("Embedding vector contains non-finite values (NaN/Inf).")
        rows.append(floats)
    return rows


class LocalEmbedder:
    """Lazy-loaded local Matryoshka dense embedder (e.g. Qwen/Qwen3-Embedding-0.6B)."""

    def __init__(
        self,
        model_name: str = "Qwen/Qwen3-Embedding-0.6B",
        dim: int = 512,
        device: str = "auto",
        revision: str = "",
    ) -> None:
        self.model_name = model_name
        self.dim = dim
        self.requested_device = device
        self.revision = revision or None
        self._device: str | None = None
        self._model: Any = None

    @property
    def device(self) -> str:
        if self._device is None:
            self._device = resolve_device(self.requested_device)
        return self._device

    def _load(self) -> Any:
        if self._model is not None:
            return self._model
        from sentence_transformers import SentenceTransformer

        dev = self.device
        dtype = _preferred_dtype(dev)
        st_params = inspect.signature(SentenceTransformer).parameters
        tok_kw_key = "processor_kwargs" if "processor_kwargs" in st_params else "tokenizer_kwargs"
        load_kwargs = {
            "truncate_dim": self.dim,
            "device": dev,
            tok_kw_key: {"padding_side": "left"},
            "model_kwargs": {"dtype": dtype},
        }
        if self.revision:
            load_kwargs["revision"] = self.revision
        try:
            self._model = SentenceTransformer(self.model_name, local_files_only=True, **load_kwargs)
        except OSError:
            self._model = SentenceTransformer(self.model_name, local_files_only=False, **load_kwargs)
        return self._model

    def embed_queries(self, texts: list[str], batch_size: int = 16) -> list[list[float]]:
        """Encode search queries with the model's instruction-aware query prompt."""
        if not texts:
            return []
        model = self._load()
        raw = model.encode(
            texts,
            batch_size=batch_size,
            prompt_name="query",
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return _validate_vectors(raw, self.dim)

    def embed_passages(
        self,
        texts: list[str],
        batch_size: int = 32,
        *,
        sort_by_length: bool = True,
        progress_cb: Callable[[int, int], None] | None = None,
    ) -> list[list[float]]:
        """Encode document passages without a query instruction prefix."""
        if not texts:
            return []
        model = self._load()
        if len(texts) <= batch_size or (not sort_by_length and len(texts) <= 512):
            raw = model.encode(
                texts,
                batch_size=batch_size,
                normalize_embeddings=True,
                convert_to_numpy=True,
                show_progress_bar=False,
            )
            vectors = _validate_vectors(raw, self.dim)
            if progress_cb is not None:
                progress_cb(len(texts), len(texts))
            return vectors

        order = (
            sorted(range(len(texts)), key=lambda i: len(texts[i]))
            if sort_by_length
            else list(range(len(texts)))
        )
        chunk_size = max(batch_size, 512)
        results: list[list[float]] = [[] for _ in texts]
        dev = self.device
        for start in range(0, len(order), chunk_size):
            batch_indices = order[start : start + chunk_size]
            chunk_texts = [texts[idx] for idx in batch_indices]
            raw = model.encode(
                chunk_texts,
                batch_size=batch_size,
                normalize_embeddings=True,
                convert_to_numpy=True,
                show_progress_bar=False,
            )
            vectors = _validate_vectors(raw, self.dim)
            for idx, vec in zip(batch_indices, vectors, strict=True):
                results[idx] = vec
            if progress_cb is not None:
                progress_cb(min(start + len(batch_indices), len(texts)), len(texts))
            if dev == "mps" and start + chunk_size < len(order):
                import torch

                if hasattr(torch, "mps") and hasattr(torch.mps, "empty_cache"):
                    torch.mps.empty_cache()
        return results


class LocalReranker:
    """Lazy-loaded CausalLM yes/no-logit reranker (e.g. Qwen/Qwen3-Reranker-0.6B)."""

    def __init__(
        self,
        model_name: str = "Qwen/Qwen3-Reranker-0.6B",
        device: str = "auto",
        max_length: int = 384,
        max_doc_chars: int = 900,
        revision: str = "",
    ) -> None:
        self.model_name = model_name
        self.revision = revision or None
        self.requested_device = device
        self.max_length = max_length
        self.max_doc_chars = max_doc_chars
        self._device: str | None = None
        self._tokenizer: Any = None
        self._model: Any = None
        self._prefix_ids: list[int] = []
        self._suffix_ids: list[int] = []
        self._yes_id: int = -1
        self._no_id: int = -1
        self._supports_use_cache: bool = False

    @property
    def device(self) -> str:
        if self._device is None:
            self._device = resolve_device(self.requested_device)
        return self._device

    def _load(self) -> tuple[Any, Any]:
        if self._model is not None and self._tokenizer is not None:
            return self._tokenizer, self._model
        from transformers import AutoModelForCausalLM, AutoTokenizer

        dev = self.device
        dtype = _preferred_dtype(dev)
        pin = {"revision": self.revision} if self.revision else {}
        try:
            tokenizer = AutoTokenizer.from_pretrained(
                self.model_name, padding_side="left", local_files_only=True, **pin
            )
        except OSError:
            tokenizer = AutoTokenizer.from_pretrained(
                self.model_name, padding_side="left", local_files_only=False, **pin
            )
        if tokenizer.pad_token is None and tokenizer.eos_token is not None:
            tokenizer.pad_token = tokenizer.eos_token

        model_kwargs = {**_dtype_kwargs(AutoModelForCausalLM.from_pretrained, dtype), **pin}
        try:
            model = AutoModelForCausalLM.from_pretrained(self.model_name, local_files_only=True, **model_kwargs)
        except OSError:
            model = AutoModelForCausalLM.from_pretrained(self.model_name, local_files_only=False, **model_kwargs)
        model = model.to(dev).eval()

        yes_id = tokenizer.convert_tokens_to_ids("yes")
        no_id = tokenizer.convert_tokens_to_ids("no")
        if not isinstance(yes_id, int) or yes_id < 0 or not isinstance(no_id, int) or no_id < 0:
            raise ValueError("Reranker tokenizer did not resolve valid 'yes'/'no' token IDs.")

        self._tokenizer = tokenizer
        self._model = model
        self._prefix_ids = tokenizer.encode(RERANK_PREFIX, add_special_tokens=False)
        self._suffix_ids = tokenizer.encode(RERANK_SUFFIX, add_special_tokens=False)
        self._yes_id = yes_id
        self._no_id = no_id
        try:
            self._supports_use_cache = "use_cache" in inspect.signature(model.forward).parameters
        except (TypeError, ValueError):
            self._supports_use_cache = False
        return tokenizer, model

    @staticmethod
    def format_pair(
        query: str,
        document: str,
        instruction: str = DEFAULT_RERANK_INSTRUCTION,
    ) -> str:
        """Format an (instruction, query, document) prompt body for Qwen3-Reranker."""
        inst = instruction or DEFAULT_RERANK_INSTRUCTION
        return f"<Instruct>: {inst}\n<Query>: {query}\n<Document>: {document}"

    def score(
        self,
        query: str,
        documents: list[str],
        instruction: str = DEFAULT_RERANK_INSTRUCTION,
        batch_size: int = 10,
    ) -> list[float]:
        """Return relevance probabilities P('yes' | query, doc) in [0.0, 1.0]."""
        if not documents:
            return []
        import torch

        tokenizer, model = self._load()
        dev = self.device
        effective_batch_size = max(1, min(batch_size, 10) if dev == "mps" else batch_size)
        body_max_len = max(64, self.max_length - len(self._prefix_ids) - len(self._suffix_ids))

        pairs = [
            self.format_pair(
                query,
                _clip_document_for_rerank(query, doc, self.max_doc_chars),
                instruction=instruction,
            )
            for doc in documents
        ]
        order = sorted(range(len(pairs)), key=lambda i: (len(pairs[i]), i))
        scores: list[float] = [0.0] * len(documents)

        pos = 0
        try:
            while pos < len(order):
                batch_indices = order[pos : pos + effective_batch_size]
                chunk_pairs = [pairs[idx] for idx in batch_indices]
                tokenized = tokenizer(
                    chunk_pairs,
                    padding=False,
                    truncation=True,
                    return_attention_mask=False,
                    max_length=body_max_len,
                )
                tokenized["input_ids"] = [
                    self._prefix_ids + ids + self._suffix_ids for ids in tokenized["input_ids"]
                ]
                padded = tokenizer.pad(tokenized, padding=True, return_tensors="pt")
                batch = {k: v.to(dev) for k, v in padded.items()}
                try:
                    with torch.inference_mode():
                        outputs = (
                            model(**batch, use_cache=False)
                            if self._supports_use_cache
                            else model(**batch)
                        )
                        logits = outputs.logits[:, -1, :]
                except RuntimeError as exc:
                    del batch, padded
                    if dev == "mps" and effective_batch_size > 2 and _is_oom_error(exc):
                        if hasattr(torch, "mps") and hasattr(torch.mps, "empty_cache"):
                            torch.mps.empty_cache()
                        effective_batch_size = 2
                        continue
                    raise

                pair_logits = torch.stack(
                    [logits[:, self._no_id], logits[:, self._yes_id]], dim=1
                ).to(torch.float32)
                probs = torch.nn.functional.log_softmax(pair_logits, dim=-1)[:, 1].exp().cpu().tolist()
                del outputs, logits, pair_logits, batch, padded

                for idx, prob in zip(batch_indices, probs, strict=True):
                    val = float(prob)
                    if not math.isfinite(val) or not 0.0 <= val <= 1.0:
                        raise ValueError(f"Reranker produced invalid score: {val}")
                    scores[idx] = val
                pos += len(batch_indices)
        finally:
            if dev == "mps" and hasattr(torch, "mps") and hasattr(torch.mps, "empty_cache"):
                torch.mps.empty_cache()
        return scores

    def rerank(
        self,
        query: str,
        items: list[dict[str, Any]],
        text_key: str = "text",
        top_k: int | None = None,
        instruction: str = DEFAULT_RERANK_INSTRUCTION,
    ) -> list[dict[str, Any]]:
        """Return shallow-copied items annotated with `rerank_score`, sorted descending."""
        if not items:
            return []
        docs = [str(item.get(text_key, "")) for item in items]
        scores = self.score(query, docs, instruction=instruction)
        ranked = [
            ({**item, "rerank_score": score}, idx)
            for idx, (item, score) in enumerate(zip(items, scores, strict=True))
        ]
        ranked.sort(key=lambda pair: (-pair[0]["rerank_score"], pair[1]))
        result = [pair[0] for pair in ranked]
        return result[:top_k] if top_k is not None else result


_MODEL_LOCK = threading.Lock()
_EMBEDDER_CACHE: dict[tuple[str, int, str], LocalEmbedder] = {}
_RERANKER_CACHE: dict[tuple[str, str], LocalReranker] = {}


def get_embedder(cfg: LocalModelSettings | None = None) -> LocalEmbedder:
    """Return a process-level cached LocalEmbedder for the given settings."""
    settings = cfg or LocalModelSettings.load()
    key = (settings.embed_model, settings.embed_dim, settings.device, settings.embed_revision)
    with _MODEL_LOCK:
        embedder = _EMBEDDER_CACHE.get(key)
        if embedder is None:
            embedder = LocalEmbedder(
                settings.embed_model, settings.embed_dim, settings.device, settings.embed_revision
            )
            _EMBEDDER_CACHE[key] = embedder
        return embedder


def get_reranker(cfg: LocalModelSettings | None = None) -> LocalReranker:
    """Return a process-level cached LocalReranker for the given settings."""
    settings = cfg or LocalModelSettings.load()
    key = (settings.rerank_model, settings.device, settings.rerank_revision)
    with _MODEL_LOCK:
        reranker = _RERANKER_CACHE.get(key)
        if reranker is None:
            reranker = LocalReranker(settings.rerank_model, settings.device, revision=settings.rerank_revision)
            _RERANKER_CACHE[key] = reranker
        return reranker


def warmup_local_models(cfg: LocalModelSettings | None = None) -> tuple[LocalEmbedder, LocalReranker]:
    """Preload local embedder and reranker and run 1-item warmup inference outside traces."""
    embedder = get_embedder(cfg)
    embedder._load()
    embedder.embed_queries(["warmup"])
    reranker = get_reranker(cfg)
    reranker._load()
    reranker.score("warmup", ["warmup"])
    return embedder, reranker


def clear_model_cache() -> None:
    """Clear cached model instances (primarily for test isolation)."""
    with _MODEL_LOCK:
        _EMBEDDER_CACHE.clear()
        _RERANKER_CACHE.clear()
