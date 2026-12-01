import argparse
import json
import sys
from pathlib import Path

from pyTigerGraph.common.exception import TigerGraphException
from requests.exceptions import RequestException

from .config import ROOT, Settings
from .graph import GraphError
from .ingest import build as build_corpus, install_tools
from .model import AgentError
from .smoke import Document, build as build_smoke
from .trace import GraphCallLimit


def input_file(value: str) -> Path:
    path = Path(value)
    if not path.is_file():
        raise argparse.ArgumentTypeError(f"input file does not exist or is not a file: {path}")
    return path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="round2")
    commands = parser.add_subparsers(dest="command", required=True)
    builder = commands.add_parser("build", prog="./build.sh", description="Load and verify a corpus on TigerGraph.")
    builder.add_argument("corpus", nargs="?", type=input_file)
    build_mode = builder.add_mutually_exclusive_group()
    build_mode.add_argument("--smoke", action="store_true", help="Run the one-document development check.")
    build_mode.add_argument("--install-tools", action="store_true",
                            help="Install the structured queries on an existing verified corpus graph.")
    runner = commands.add_parser("run", prog="./run.sh", description="Round 2 question runner.")
    runner.add_argument("questions", type=input_file)
    runner.add_argument("answers", type=Path)
    runner.add_argument("--structured", action="store_true", help="Read explicit JSONL tool plans.")
    args = parser.parse_args(argv)
    if args.command == "build" and (args.corpus is None) != args.install_tools:
        builder.error("specify either a corpus file or --install-tools")
    try:
        if args.command == "build":
            settings = Settings.load()
            if args.install_tools:
                result = install_tools(settings)
            elif args.smoke or args.corpus.resolve() == ROOT / "tests/fixtures/smoke_corpus.jsonl":
                result = build_smoke(settings, Document.first_from(args.corpus))
            else:
                result = build_corpus(settings, args.corpus)
            print(json.dumps(result, ensure_ascii=False, indent=2))
            return 0
        if args.questions.resolve() == args.answers.resolve() or args.answers.is_dir():
            raise ValueError("Choose an answer file distinct from the questions file.")
        settings = Settings.load()
        if args.structured:
            from .structured import run_structured as run
        else:
            from .runner import run_questions as run
        result = run(settings, args.questions, args.answers)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0
    except (RequestException, TigerGraphException) as exc:
        # SDK messages can contain raw responses or authentication details.
        response = getattr(exc, "response", None)
        status = f", HTTP {response.status_code}" if response is not None else ""
        print(f"TigerGraph request failed ({type(exc).__name__}{status}). "
              "Check the endpoint, credentials and graph privileges.", file=sys.stderr)
    except (ValueError, AgentError, GraphCallLimit, GraphError, OSError) as exc:
        print(str(exc), file=sys.stderr)
    return 1
