"""Configuration shared by the build and runtime clients."""

import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urlsplit

from dotenv import dotenv_values

ROOT = Path(__file__).resolve().parents[2]
# Committed build caches: LLM claim extractions/links and local passage/event-series vectors.
# Keeping them in git lets a fresh clone rebuild the same graph with no model calls.
DATA_DIR = ROOT / "data" / "round2"
CLAIM_CACHE_DIR = DATA_DIR / "claim-cache"
EMBED_CACHE_DIR = DATA_DIR / "embeddings"
# Pinned Hugging Face snapshots of the local embedder and reranker.
DEFAULT_EMBED_REVISION = "97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3"
DEFAULT_RERANK_REVISION = "e61197ed45024b0ed8a2d74b80b4d909f1255473"


class ConfigurationError(ValueError):
    pass


@dataclass(frozen=True)
class Settings:
    host: str
    graph: str
    username: str = field(repr=False)
    password: str = field(repr=False)
    secret: str = field(repr=False)
    token: str = field(repr=False)
    gsql_port: int | None
    restpp_port: int | None

    @classmethod
    def load(cls, env_file: Path = ROOT / ".env") -> "Settings":
        env = {**dotenv_values(env_file, interpolate=False), **os.environ}
        host = (env.get("TG_HOST") or "").strip()
        if not host:
            raise ConfigurationError("Set TG_HOST in .env or the environment for the development graph.")
        url = urlsplit(host)
        if (url.scheme not in {"http", "https"} or not url.hostname or url.username is not None
                or url.password is not None or url.path not in {"", "/"} or url.query or url.fragment):
            raise ConfigurationError("TG_HOST must be an http(s) origin with an optional port.")
        try:
            host_port = url.port
        except ValueError:
            raise ConfigurationError("TG_HOST contains an invalid port.") from None
        graph = env.get("TG_GRAPH", "Round2Dev") or ""
        if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", graph):
            raise ConfigurationError("TG_GRAPH must be a graph identifier, e.g. Round2Dev.")
        username, password, secret, token = (env.get(key) or "" for key in
                                              ("TG_USERNAME", "TG_PASSWORD", "TG_SECRET", "TG_API_TOKEN"))
        if not token and not secret and not (username and password):
            raise ConfigurationError("Set TG_USERNAME and TG_PASSWORD, TG_SECRET, or TG_API_TOKEN for graph access.")

        def port(key: str) -> int | None:
            raw = env.get(key)
            if not raw:
                return None
            if not raw.isascii() or not raw.isdecimal() or not 1 <= int(raw) <= 65535:
                raise ConfigurationError(f"{key} must be a port between 1 and 65535.")
            if host_port is not None:
                raise ConfigurationError(f"Use a port in TG_HOST or separate port settings ({key}).")
            return int(raw)

        return cls(host.rstrip("/"), graph, username, password, secret, token,
                   port("TG_GSQL_PORT"), port("TG_RESTPP_PORT"))


@dataclass(frozen=True)
class LocalModelSettings:
    embed_provider: str = "local"
    embed_model: str = "Qwen/Qwen3-Embedding-0.6B"
    embed_dim: int = 512
    rerank_model: str = "Qwen/Qwen3-Reranker-0.6B"
    device: str = "auto"
    embed_revision: str = DEFAULT_EMBED_REVISION
    rerank_revision: str = DEFAULT_RERANK_REVISION

    @classmethod
    def load(cls, env_file: Path = ROOT / ".env") -> "LocalModelSettings":
        env = {**dotenv_values(env_file, interpolate=False), **os.environ}
        provider = (env.get("ROUND2_EMBED_PROVIDER") or "local").strip().lower()
        if provider not in {"local"}:
            raise ConfigurationError("ROUND2_EMBED_PROVIDER must be 'local'.")
        embed_model = (env.get("ROUND2_EMBED_MODEL") or "Qwen/Qwen3-Embedding-0.6B").strip()
        if not embed_model:
            raise ConfigurationError("ROUND2_EMBED_MODEL must not be empty.")
        raw_dim = (env.get("ROUND2_EMBED_DIM") or "512").strip()
        if not raw_dim.isascii() or not raw_dim.isdecimal() or not 32 <= int(raw_dim) <= 1024:
            raise ConfigurationError("ROUND2_EMBED_DIM must be an integer between 32 and 1024.")
        rerank_model = (env.get("ROUND2_RERANK_MODEL") or "Qwen/Qwen3-Reranker-0.6B").strip()
        if not rerank_model:
            raise ConfigurationError("ROUND2_RERANK_MODEL must not be empty.")
        device = (env.get("ROUND2_DEVICE") or "auto").strip().lower()
        if device not in {"auto", "mps", "cuda", "cpu"}:
            raise ConfigurationError("ROUND2_DEVICE must be auto, mps, cuda, or cpu.")
        # Pinned snapshots apply to the default models; another model id defaults to its main branch.
        embed_revision = (env.get("ROUND2_EMBED_REVISION") or "").strip() or (
            DEFAULT_EMBED_REVISION if embed_model == cls.embed_model else ""
        )
        rerank_revision = (env.get("ROUND2_RERANK_REVISION") or "").strip() or (
            DEFAULT_RERANK_REVISION if rerank_model == cls.rerank_model else ""
        )
        return cls(provider, embed_model, int(raw_dim), rerank_model, device, embed_revision, rerank_revision)
