"""Command-line interface for local analysis, LCEL summaries, and tool-calling agents."""

import argparse
import json
import sys

from openai import APIError

from .config import Settings
from .datasets import DatasetStore
from .modeling import evaluate


# Define the available CLI commands and their arguments.
def parser():
    """Build the command-line parser with dataset, evaluation, and agent subcommands."""
    cli = argparse.ArgumentParser(description="DataWizard: CSV analysis with LCEL and tools")
    cli.add_argument(
        "--data-dir", help="Directory containing CSV files (default: DATA_DIR or data)"
    )
    commands = cli.add_subparsers(dest="command", required=True)
    commands.add_parser("download", help="Download the two public example datasets")
    commands.add_parser("list", help="List available CSV files without an LLM")
    ui = commands.add_parser("ui", help="Open the local browser testing interface")
    ui.add_argument("--port", type=int, default=7860)
    inspect = commands.add_parser("inspect", help="Inspect a CSV without an LLM")
    inspect.add_argument("file_name")
    inspect.add_argument(
        "--method", choices=["summary", *sorted(DatasetStore.METHODS)], default="summary"
    )
    score = commands.add_parser("evaluate", help="Train/evaluate a baseline without an LLM")
    score.add_argument("file_name")
    score.add_argument("--target", required=True)
    score.add_argument("--task", required=True, choices=["classification", "regression"])
    summary = commands.add_parser("summarize", help="Explain dataset metadata using an LCEL chain")
    summary.add_argument("file_name")
    summary.add_argument("--question", default="Explain the dataset structure and missing values.")
    ask = commands.add_parser("ask", help="Ask an agent to use the CSV tools")
    ask.add_argument("question")
    ask.add_argument("--mode", choices=["executor", "manual"], default="executor")
    ask.add_argument("--trace", action="store_true", help="Include executed tool calls and results")
    return cli


# Run the requested CLI command and report its result or error.
def main(argv=None):
    """Dispatch a CLI command, print its result, and return a success or failure exit code."""
    args = parser().parse_args(argv)
    try:
        if args.command == "ui":
            from .ui import serve

            return serve(args.data_dir, args.port)
        settings = Settings.from_env(args.data_dir)
        store = DatasetStore(settings.data_dir)
        if args.command == "download":
            from .download import download_samples

            result = download_samples(settings.data_dir)
        elif args.command == "list":
            result = store.list_files()
        elif args.command == "inspect":
            result = (
                store.summary(args.file_name)
                if args.method == "summary"
                else store.inspect(args.file_name, args.method)
            )
        elif args.command == "evaluate":
            result = evaluate(store, args.file_name, args.target, args.task)
        else:
            model = settings.create_model()
            if args.command == "summarize":
                from .chains import create_summary_chain

                result = create_summary_chain(model, store).invoke(
                    {
                        "file_name": args.file_name,
                        "question": args.question,
                    }
                )
            else:
                from .agents import run_executor, run_manual
                from .tools import build_tools

                run = run_manual if args.mode == "manual" else run_executor
                result = run(model, build_tools(store), args.question, settings.max_iterations)
                if not args.trace:
                    result = result["answer"]
        print(
            result if isinstance(result, str) else json.dumps(result, indent=2, ensure_ascii=False)
        )
        return 0
    except (APIError, OSError, ValueError, RuntimeError, TypeError) as exc:
        # Exception bodies from providers can contain request content; keep output concise.
        if type(exc).__module__.startswith("openai"):
            print(
                f"Model request failed ({type(exc).__name__}). Check credentials and model access.",
                file=sys.stderr,
            )
        else:
            print(f"Error: {exc}", file=sys.stderr)
        return 1
