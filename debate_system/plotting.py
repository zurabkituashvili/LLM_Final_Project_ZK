from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import pandas as pd

from debate_system.utils import ensure_dir


def generate_plots(metrics: dict[str, Any], out_dir: Path) -> list[str]:
    ensure_dir(out_dir)
    saved: list[str] = []

    summary = metrics.get("summary", {})
    if summary:
        labels = ["Single LLM", "Voting", "Debate"]
        values = [
            summary.get("single_llm_baseline_accuracy", 0.0),
            summary.get("simple_voting_baseline_accuracy", 0.0),
            summary.get("debate_system_accuracy", 0.0),
        ]

        fig, ax = plt.subplots(figsize=(8, 5))
        ax.bar(labels, values)
        ax.set_ylim(0, 1)
        ax.set_ylabel("Accuracy")
        ax.set_title("Accuracy Comparison")
        for i, value in enumerate(values):
            ax.text(i, min(value + 0.03, 0.98), f"{value:.2f}", ha="center")
        path = out_dir / "accuracy_comparison.png"
        fig.tight_layout()
        fig.savefig(path, dpi=180)
        plt.close(fig)
        saved.append(str(path))

        process_labels = ["Improvement Rate", "Consensus Rate"]
        process_values = [
            summary.get("improvement_rate", 0.0),
            summary.get("consensus_rate", 0.0),
        ]
        judge_acc = summary.get("judge_accuracy_when_solvers_disagree")
        if judge_acc is not None:
            process_labels.append("Judge Accuracy\nwhen Disagree")
            process_values.append(judge_acc)

        fig, ax = plt.subplots(figsize=(8, 5))
        ax.bar(process_labels, process_values)
        ax.set_ylim(0, 1)
        ax.set_ylabel("Rate")
        ax.set_title("Debate Process Metrics")
        for i, value in enumerate(process_values):
            ax.text(i, min(value + 0.03, 0.98), f"{value:.2f}", ha="center")
        path = out_dir / "process_metrics.png"
        fig.tight_layout()
        fig.savefig(path, dpi=180)
        plt.close(fig)
        saved.append(str(path))

    by_category = metrics.get("by_category", [])
    if by_category:
        df = pd.DataFrame(by_category).sort_values("category")
        x = range(len(df))
        width = 0.25

        fig, ax = plt.subplots(figsize=(11, 6))
        ax.bar([i - width for i in x], df["single_accuracy"], width, label="Single")
        ax.bar(x, df["voting_accuracy"], width, label="Voting")
        ax.bar([i + width for i in x], df["system_accuracy"], width, label="Debate")
        ax.set_xticks(list(x))
        ax.set_xticklabels(df["category"], rotation=25, ha="right")
        ax.set_ylim(0, 1)
        ax.set_ylabel("Accuracy")
        ax.set_title("Accuracy by Problem Category")
        ax.legend()
        path = out_dir / "accuracy_by_category.png"
        fig.tight_layout()
        fig.savefig(path, dpi=180)
        plt.close(fig)
        saved.append(str(path))

    return saved
