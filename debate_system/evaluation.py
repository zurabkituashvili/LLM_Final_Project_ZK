from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from typing import Any

import pandas as pd

from debate_system.utils import answer_from_payload, normalize_answer


def _extract_number(text: str) -> float | None:
    if text is None:
        return None
    normalized = str(text).replace(",", "")
    # Fraction like 5/11 or -1/3
    frac = re.search(r"[-+]?\d+\s*/\s*\d+", normalized)
    if frac:
        num, den = frac.group(0).replace(" ", "").split("/")
        try:
            den_value = float(den)
            if den_value != 0:
                return float(num) / den_value
        except ValueError:
            pass

    number = re.search(r"[-+]?\d*\.?\d+(?:e[-+]?\d+)?", normalized, re.IGNORECASE)
    if number:
        try:
            return float(number.group(0))
        except ValueError:
            return None
    return None


def is_correct(answer: Any, problem: dict[str, Any]) -> bool:
    answer_norm = normalize_answer(answer)
    accepted = [normalize_answer(problem.get("expected_answer", ""))]
    accepted += [normalize_answer(x) for x in problem.get("acceptable_answers", [])]

    if answer_norm in accepted:
        return True

    # Substring match is intentionally conservative.
    for expected in accepted:
        if expected and re.search(rf"(^|\b){re.escape(expected)}(\b|$)", answer_norm):
            return True

    expected_number = problem.get("expected_number")
    tolerance = float(problem.get("tolerance", 0.0) or 0.0)
    if expected_number is not None:
        observed = _extract_number(answer_norm)
        if observed is None:
            return False
        return math.isclose(float(expected_number), observed, rel_tol=tolerance, abs_tol=tolerance)

    return False


def majority_vote(initial_solutions: list[dict[str, Any]]) -> str:
    answers = [normalize_answer(answer_from_payload(sol)) for sol in initial_solutions]
    counts = Counter(answers)
    if not counts:
        return ""
    top_count = max(counts.values())
    top_answers = {answer for answer, count in counts.items() if count == top_count}

    # Tie-breaker: answer from the highest-confidence solver among tied answers.
    best_answer = ""
    best_confidence = -1.0
    for sol in initial_solutions:
        answer = normalize_answer(answer_from_payload(sol))
        try:
            confidence = float(sol.get("confidence", 0.0))
        except (TypeError, ValueError):
            confidence = 0.0
        if answer in top_answers and confidence > best_confidence:
            best_answer = answer
            best_confidence = confidence
    return best_answer


def evaluate_results(results: list[dict[str, Any]]) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    for result in results:
        problem = result["problem"]
        initial = result.get("initial_solutions", [])
        refined = result.get("refined_solutions", [])
        judge = result.get("judge_decision", {})
        single = result.get("single_llm_baseline", {})

        initial_correct = [is_correct(answer_from_payload(sol), problem) for sol in initial]
        refined_correct = [is_correct(answer_from_payload(sol, ["refined_answer", "final_answer", "answer"]), problem) for sol in refined]

        final_answer = answer_from_payload(judge, ["best_answer", "winner_answer", "final_answer", "answer"])
        single_answer = answer_from_payload(single)
        voting_answer = majority_vote(initial)

        consensus = len({normalize_answer(answer_from_payload(sol)) for sol in initial}) == 1 if initial else False
        refinement_improved = any((not before) and after for before, after in zip(initial_correct, refined_correct))

        rows.append(
            {
                "id": problem["id"],
                "category": problem["category"],
                "expected_answer": problem["expected_answer"],
                "single_answer": single_answer,
                "single_correct": is_correct(single_answer, problem),
                "voting_answer": voting_answer,
                "voting_correct": is_correct(voting_answer, problem),
                "system_answer": final_answer,
                "system_correct": is_correct(final_answer, problem),
                "consensus": consensus,
                "refinement_improved": refinement_improved,
                "solvers_disagreed": not consensus,
                "judge_correct_when_disagreement": (is_correct(final_answer, problem) if not consensus else None),
                "initial_correct_count": sum(initial_correct),
                "refined_correct_count": sum(refined_correct),
            }
        )

    df = pd.DataFrame(rows)
    if df.empty:
        return {"summary": {}, "rows": []}

    summary = {
        "n_problems": int(len(df)),
        "single_llm_baseline_accuracy": float(df["single_correct"].mean()),
        "simple_voting_baseline_accuracy": float(df["voting_correct"].mean()),
        "debate_system_accuracy": float(df["system_correct"].mean()),
        "improvement_rate": float(df["refinement_improved"].mean()),
        "consensus_rate": float(df["consensus"].mean()),
        "judge_accuracy_when_solvers_disagree": (
            float(df.loc[df["solvers_disagreed"], "judge_correct_when_disagreement"].dropna().mean())
            if df["solvers_disagreed"].any()
            else None
        ),
    }

    category_rows = []
    for category, group in df.groupby("category"):
        category_rows.append(
            {
                "category": category,
                "n": int(len(group)),
                "single_accuracy": float(group["single_correct"].mean()),
                "voting_accuracy": float(group["voting_correct"].mean()),
                "system_accuracy": float(group["system_correct"].mean()),
            }
        )

    return {
        "summary": summary,
        "by_category": category_rows,
        "rows": rows,
    }
