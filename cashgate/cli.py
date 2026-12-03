"""cashgate command line: generate data, run the payment run, verify and evaluate it."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import logging
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent


def load_env_file(path: Path) -> None:
    """Fill missing environment variables from a local KEY=VALUE file.

    An exported variable always wins; values are never echoed; a missing file is
    not an error.
    """
    try:
        content = path.read_text(encoding="utf-8")
    except (OSError, UnicodeError):
        return
    for line in content.splitlines():
        entry = line.strip()
        if not entry or entry.startswith("#") or "=" not in entry:
            continue
        name, _, value = entry.partition("=")
        name, value = name.strip(), value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        if name and name not in os.environ:
            os.environ[name] = value


def model_client():
    """An Ollama Cloud client when a key is configured, else None."""
    key = os.environ.get("OLLAMA_API_KEY", "").strip()
    if not key:
        return None
    from ollama import Client

    from .evidence import HOST
    return Client(host=HOST, headers={"Authorization": "Bearer " + key}, timeout=240.0)


def doctor() -> tuple[dict, int]:
    from .evidence import MODEL
    problems = []
    versions = {}
    for name in ("ollama", "pydantic", "pillow"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
            problems.append(f"missing dependency: {name} (run `uv sync`)")
    if sys.version_info[:2] != (3, 13):
        problems.append("Python 3.13 is required")
    return {"python": sys.version.split()[0], "dependencies": versions, "model": MODEL,
            "ollama_api_key_configured": bool(os.environ.get("OLLAMA_API_KEY", "").strip()),
            "problems": problems}, 2 if problems else 0


def main(argv: list[str] | None = None) -> int:
    load_env_file(REPO_ROOT / ".env")
    parser = argparse.ArgumentParser(prog="cashgate", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    gen = commands.add_parser("generate", help="Write a synthetic dataset and its answer key")
    gen.add_argument("--seed", type=int, default=2026)
    gen.add_argument("--bills", type=int, default=120)
    gen.add_argument("--data", type=Path, default=REPO_ROOT / "data")
    gen.add_argument("--truth", type=Path, default=REPO_ROOT / "truth")
    gen.add_argument("--phrasing", choices=("dev", "holdout"), default="dev",
                     help="holdout: message and invoice wording the prompt was never tuned on")

    run = commands.add_parser("run", help="Decide every bill; write payment_run.csv, exceptions.csv, audit/")
    run.add_argument("--data", type=Path, default=REPO_ROOT / "data")
    run.add_argument("--out", type=Path, default=REPO_ROOT / "out")
    run.add_argument("--artifacts", type=Path, default=REPO_ROOT / "artifacts")
    run.add_argument("--offline", action="store_true", help="Never call the model")
    run.add_argument("--replay", action="store_true",
                     help="Use only the model readings cached in --artifacts; never call the model")

    score = commands.add_parser("evaluate", help="Score a run against the answer key; write report.md")
    score.add_argument("--data", type=Path, default=REPO_ROOT / "data")
    score.add_argument("--truth", type=Path, default=REPO_ROOT / "truth")
    score.add_argument("--out", type=Path, default=REPO_ROOT / "out")
    score.add_argument("--artifacts", type=Path, default=REPO_ROOT / "artifacts")

    page = commands.add_parser("console", help="Build the single-file HTML console for a run")
    page.add_argument("--data", type=Path, default=REPO_ROOT / "data")
    page.add_argument("--out", type=Path, default=REPO_ROOT / "out")
    page.add_argument("--target", type=Path, default=None, help="Default: <out>/console.html")
    page.add_argument("--label", default="payment run")
    page.add_argument("--repo-url", default="")
    page.add_argument("--link", action="append", default=[], metavar="LABEL=HREF")

    check = commands.add_parser("verify", help="Recheck a run's hash chain, rows and audit files")
    check.add_argument("--out", type=Path, default=REPO_ROOT / "out")

    inspect = commands.add_parser("inspect", help="Validate a dataset and print its counts")
    inspect.add_argument("--data", type=Path, default=REPO_ROOT / "data")

    health = commands.add_parser("doctor", help="Check the local setup")
    health.add_argument("--check-model", action="store_true", help="Two tiny metered model probes")
    health.add_argument("--data", type=Path, default=REPO_ROOT / "data")
    health.add_argument("--artifacts", type=Path, default=REPO_ROOT / "artifacts")

    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stderr)
    exit_code = 0
    try:
        if args.command == "generate":
            from .synth import generate
            result = generate(args.seed, args.bills, args.data, args.truth, args.phrasing)
        elif args.command == "run":
            from .pipeline import run_payment_run
            client = None if args.offline or args.replay else model_client()
            result = run_payment_run(args.data, args.out, args.artifacts, client=client, replay=args.replay)
        elif args.command == "evaluate":
            from .evaluation import evaluate, write_report
            result = evaluate(args.data, args.truth, args.out, args.artifacts / "usage.jsonl")
            write_report(result, args.out / "report.md")
            (args.out / "report.json").write_text(json.dumps(result, indent=1, default=str) + "\n",
                                                  encoding="utf-8", newline="\n")
            result = {"report": str(args.out / "report.md"), "headline": result["headline"]}
        elif args.command == "console":
            from .console import build_console
            links = tuple(tuple(item.split("=", 1)) for item in args.link)
            target = build_console(args.data, args.out, args.target or args.out / "console.html",
                                   repo_url=args.repo_url, label=args.label, links=links)
            result = {"console": str(target)}
        elif args.command == "verify":
            from .pipeline import verify_run
            result = verify_run(args.out)
            exit_code = 0 if result["ok"] else 2
        elif args.command == "inspect":
            from .data import load_dataset, summarize_dataset
            result = summarize_dataset(load_dataset(args.data))
        else:
            result, exit_code = doctor()
            if args.check_model and not exit_code:
                from .evidence import run_smoke_check
                result["model_check"] = run_smoke_check(args.data, args.artifacts)
        print(json.dumps(result, ensure_ascii=False, indent=2, default=str))
        return exit_code
    except (ValueError, OSError, ImportError) as error:
        print(json.dumps({"error": getattr(error, "code", type(error).__name__), "message": str(error)},
                         ensure_ascii=False), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
