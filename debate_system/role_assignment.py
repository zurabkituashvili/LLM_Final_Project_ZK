from __future__ import annotations

from typing import Any

from debate_system.agents import AgentProfile


def _confidence(value: Any) -> float:
    try:
        return max(0.0, min(1.0, float(value)))
    except (TypeError, ValueError):
        return 0.0


def assign_roles(
    profiles: list[AgentProfile],
    assessments: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Deterministically assign 3 solvers and 1 judge.

    Rule:
    1. Pick the candidate with highest judge_confidence as judge.
    2. Assign the remaining three as solver_1..solver_3 sorted by solver_confidence.
    3. Break ties by stable candidate order.
    """
    order = {profile.candidate_id: i for i, profile in enumerate(profiles)}

    judge_candidate = max(
        profiles,
        key=lambda p: (
            _confidence(assessments.get(p.candidate_id, {}).get("judge_confidence")),
            -order[p.candidate_id],
        ),
    )

    solver_candidates = [p for p in profiles if p.candidate_id != judge_candidate.candidate_id]
    solver_candidates = sorted(
        solver_candidates,
        key=lambda p: (
            _confidence(assessments.get(p.candidate_id, {}).get("solver_confidence")),
            -order[p.candidate_id],
        ),
        reverse=True,
    )

    solver_map = {f"solver_{idx + 1}": p for idx, p in enumerate(solver_candidates[:3])}

    return {
        "judge": judge_candidate,
        "solvers": solver_map,
        "assignment_summary": {
            "judge": judge_candidate.candidate_id,
            "solvers": {solver_id: profile.candidate_id for solver_id, profile in solver_map.items()},
        },
    }
