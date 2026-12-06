"""Run unittest with outbound sockets and real model weights unavailable (fixtures still work)."""
import os
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", UV_OFFLINE="1")
sys.path.insert(0, str(ROOT / "tests"))


def block_live(event, args):
    if event in {"socket.connect", "socket.sendto", "socket.getaddrinfo"}:
        raise RuntimeError("Offline verification blocked a network request")
    if event == "open" and isinstance(args[0], (str, bytes)):
        path = Path(os.fsdecode(args[0]))
        if path.suffix in {".safetensors", ".onnx", ".gguf"} or path.name.startswith("pytorch_model"):
            raise RuntimeError("Offline verification blocked model weights")
        if "hidden" in path.name.lower() and path.resolve().is_relative_to(ROOT) and path.suffix == ".jsonl":
            raise RuntimeError("The official hidden split is sealed")


if __name__ == "__main__":
    sys.addaudithook(block_live)
    loader = unittest.defaultTestLoader
    suite = loader.loadTestsFromNames(sys.argv[1:]) if sys.argv[1:] else loader.discover(str(ROOT / "tests"))
    sys.exit(not unittest.TextTestRunner(verbosity=1).run(suite).wasSuccessful())
