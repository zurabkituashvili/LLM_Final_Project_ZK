from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from tqdm import tqdm

from debate_system.config import Config
from debate_system.evaluation import evaluate_results
from debate_system.llm_client import LLMClient
from debate_system.pipeline import run_problem
from debate_system.plotting import generate_plots
from debate_system.utils import append_jsonl, ensure_dir, read_jsonl, utc_timestamp, write_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the Multi-LLM Collaborative Debate System.")
    parser.add_argument("--data", type=str, default="data/problems.jsonl", help="Path to JSONL problem dataset.")
    parser.add_argument("--limit", type=int, default=None, help="Run only the first N problems.")
    parser.add_argument("--all", action="store_true", help="Run all problems. Overrides --limit.")
    parser.add_argument("--model", type=str, default=None, help="Override OPENAI_MODEL.")
    parser.add_argument("--temperature", type=float, default=0.2, help="LLM temperature.")
    parser.add_argument("--max-output-tokens", type=int, default=1800, help="Max output tokens per model call.")
    parser.add_argument(
        "--max-workers",
        type=int,
        default=6,
        help="Maximum concurrent LLM calls within each pipeline stage.",
    )
    parser.add_argument("--mock", action="store_true", help="Run without API calls to test the pipeline.")
    parser.add_argument("--out", type=str, default=None, help="Output run directory.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    root = Path.cwd()
    data_path = root / args.data

    if args.mock:
        # Mock mode does not require an API key.
        from debate_system.config import Config as ConfigClass
        config = ConfigClass(
            model=args.model or "mock-model",
            temperature=args.temperature,
            max_output_tokens=args.max_output_tokens,
            request_timeout_seconds=90.0,
            root_dir=root,
        )
        client = None
    else:
        config = Config.from_env(
            model=args.model,
            temperature=args.temperature,
            max_output_tokens=args.max_output_tokens,
        )
        client = LLMClient(model=config.model, timeout=config.request_timeout_seconds)

    problems = read_jsonl(data_path)
    if not args.all:
        problems = problems[: args.limit or 3]

    run_dir = ensure_dir(Path(args.out) if args.out else root / "outputs" / "runs" / f"run_{utc_timestamp()}")
    predictions_path = run_dir / "predictions.jsonl"

    results = []
    for problem in tqdm(problems, desc="Running debate system"):
        result = run_problem(
            problem,
            config=config,
            client=client,
            mock=args.mock,
            max_workers=args.max_workers,
        )
        results.append(result)
        append_jsonl(predictions_path, result)

    metrics = evaluate_results(results)
    write_json(run_dir / "metrics.json", metrics)

    plots_dir = ensure_dir(run_dir / "plots")
    plot_paths = generate_plots(metrics, plots_dir)

    rows = metrics.get("rows", [])
    if rows:
        pd.DataFrame(rows).to_csv(run_dir / "evaluation_rows.csv", index=False)

    report_lines = [
        "# Debate System Evaluation Report",
        "",
        f"Model: `{config.model}`",
        f"Problems evaluated: {metrics.get('summary', {}).get('n_problems', 0)}",
        "",
        "## Summary Metrics",
        "",
    ]

    for key, value in metrics.get("summary", {}).items():
        report_lines.append(f"- **{key}**: {value}")

    report_lines += ["", "## Generated Plots", ""]
    for path in plot_paths:
        report_lines.append(f"- `{Path(path).name}`")

    report_lines += [
        "",
        "## Output Files",
        "",
        "- `predictions.jsonl`: full role assessments, initial solutions, reviews, refinements, and judge decisions",
        "- `metrics.json`: quantitative metrics",
        "- `evaluation_rows.csv`: per-problem evaluation table",
        "- `plots/`: PNG plots for the presentation/report",
    ]

    (run_dir / "report.md").write_text("\n".join(report_lines), encoding="utf-8")

    print(f"\nDone. Results saved to: {run_dir}")
    print(f"Metrics: {run_dir / 'metrics.json'}")
    print(f"Report: {run_dir / 'report.md'}")
    print(f"Plots: {plots_dir}")


if __name__ == "__main__":
    main()
