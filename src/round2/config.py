"""Configuration shared by the build and runtime clients."""

import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urlsplit

from dotenv import dotenv_values

ROOT = Path(__file__).resolve().parents[2]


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
