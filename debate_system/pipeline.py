from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from debate_system.agents import DEFAULT_AGENT_PROFILES, AgentProfile
from debate_system.config import Config
from debate_system.llm_client import LLMClient
from debate_system.prompts import (
    judge_system,
    judge_user,
    refinement_system,
    refinement_user,
    review_system,
    review_user,
    role_assessment_system,
    role_assessment_user,
    single_baseline_system,
    single_baseline_user,
    solver_system,
    solver_user,
)
from debate_system.role_assignment import assign_roles
from debate_system.utils import parse_json_object


def _run_parallel(
    tasks: list[tuple[str, Callable[[], Any]]],
    max_workers: int,
) -> list[tuple[str, Any]]:
    """Run independent stage tasks concurrently while preserving input order."""
    if not tasks:
        return []

    workers = max(1, min(max_workers, len(tasks)))
    if workers == 1:
        return [(key, task()) for key, task in tasks]

    with ThreadPoolExecutor(max_workers=workers) as executor:
        values = list(executor.map(lambda item: item[1](), tasks))
    return [(key, value) for (key, _), value in zip(tasks, values)]


def _complete_json(
    client: LLMClient,
    config: Config,
    *,
    system: str,
    user: str,
    max_output_tokens: int | None = None,
) -> dict[str, Any]:
    raw = client.complete(
        system=system,
        user=user,
        temperature=config.temperature,
        max_output_tokens=max_output_tokens or config.max_output_tokens,
    )
    return parse_json_object(raw)


def _mock_solution(problem: dict[str, Any], solution_id: str) -> dict[str, Any]:
    return {
        "solution_id": solution_id,
        "reasoning": [
            "Mock mode: no API call was made.",
            "Returning the expected answer for pipeline testing.",
        ],
        "final_answer": problem["expected_answer"],
        "confidence": 1.0,
    }


def run_problem(
    problem: dict[str, Any],
    config: Config,
    client: LLMClient | None = None,
    *,
    mock: bool = False,
    profiles: list[AgentProfile] | None = None,
    max_workers: int = 6,
) -> dict[str, Any]:
    profiles = profiles or DEFAULT_AGENT_PROFILES

    if mock:
        assessments = {
            p.candidate_id: {
                "role_preferences": ["Solver", "Judge"],
                "solver_confidence": 0.75,
                "judge_confidence": 0.75 if p.candidate_id == "agent_d" else 0.60,
                "reasoning": "Mock assessment",
            }
            for p in profiles
        }
        assignment = assign_roles(profiles, assessments)
        initial_solutions = [
            _mock_solution(problem, solver_id) for solver_id in assignment["solvers"]
        ]
        peer_reviews = []
        for reviewer in assignment["solvers"]:
            for solution in initial_solutions:
                if solution["solution_id"] != reviewer:
                    peer_reviews.append(
                        {
                            "reviewer_id": reviewer,
                            "solution_id": solution["solution_id"],
                            "evaluation": {
                                "strengths": ["Mock review"],
                                "weaknesses": [],
                                "errors": [],
                                "suggested_changes": [],
                            },
                            "overall_assessment": "correct",
                        }
                    )
        refined_solutions = [
            {
                "solution_id": sol["solution_id"],
                "changes_made": [],
                "refined_solution": sol["reasoning"],
                "refined_answer": sol["final_answer"],
                "confidence": 1.0,
            }
            for sol in initial_solutions
        ]
        judge_decision = {
            "winner": "solver_1",
            "confidence": 1.0,
            "reasoning": "Mock judge selected solver_1.",
            "best_answer": problem["expected_answer"],
        }
        return {
            "problem": problem,
            "role_assessments": assessments,
            "role_assignment": assignment["assignment_summary"],
            "single_llm_baseline": _mock_solution(problem, "single_baseline"),
            "initial_solutions": initial_solutions,
            "peer_reviews": peer_reviews,
            "refined_solutions": refined_solutions,
            "judge_decision": judge_decision,
        }

    if client is None:
        client = LLMClient(model=config.model, timeout=config.request_timeout_seconds)

    question = problem["question"]

    # Baseline and Stage 0 are independent, so they can share one network batch.
    baseline_and_assessment_tasks = [
        (
            "single_baseline",
            lambda: _complete_json(
                client,
                config,
                system=single_baseline_system(),
                user=single_baseline_user(question),
            ),
        )
    ]
    baseline_and_assessment_tasks.extend(
        (
            profile.candidate_id,
            lambda profile=profile: _complete_json(
                client,
                config,
                system=role_assessment_system(profile),
                user=role_assessment_user(question),
                max_output_tokens=700,
            ),
        )
        for profile in profiles
    )

    baseline_and_assessments = dict(
        _run_parallel(baseline_and_assessment_tasks, max_workers=max_workers)
    )
    single_baseline = baseline_and_assessments["single_baseline"]
    assessments = {
        profile.candidate_id: baseline_and_assessments[profile.candidate_id]
        for profile in profiles
    }

    # Stage 0.5: deterministic role assignment.
    assignment = assign_roles(profiles, assessments)
    solver_profiles: dict[str, AgentProfile] = assignment["solvers"]
    judge_profile: AgentProfile = assignment["judge"]

    # Stage 1: independent solutions.
    initial_solution_tasks = [
        (
            solver_id,
            lambda solver_id=solver_id, profile=profile: _complete_json(
                client,
                config,
                system=solver_system(profile, solver_id),
                user=solver_user(question, solver_id),
            ),
        )
        for solver_id, profile in solver_profiles.items()
    ]
    initial_solutions = []
    for solver_id, parsed in _run_parallel(initial_solution_tasks, max_workers=max_workers):
        parsed.setdefault("solution_id", solver_id)
        initial_solutions.append(parsed)

    # Stage 2: each solver reviews the other two.
    peer_review_tasks = []
    for reviewer_id, profile in solver_profiles.items():
        for peer_solution in initial_solutions:
            if peer_solution.get("solution_id") == reviewer_id:
                continue
            solution_id = peer_solution.get("solution_id", "unknown")
            peer_review_tasks.append(
                (
                    f"{reviewer_id}->{solution_id}",
                    lambda reviewer_id=reviewer_id,
                    profile=profile,
                    peer_solution=peer_solution: _complete_json(
                        client,
                        config,
                        system=review_system(profile, reviewer_id),
                        user=review_user(question, reviewer_id, peer_solution),
                    ),
                )
            )

    peer_reviews = []
    for review_key, parsed in _run_parallel(peer_review_tasks, max_workers=max_workers):
        reviewer_id, solution_id = review_key.split("->", maxsplit=1)
        parsed.setdefault("reviewer_id", reviewer_id)
        parsed.setdefault("solution_id", solution_id)
        peer_reviews.append(parsed)

    # Stage 3: each solver refines based on two peer reviews.
    refinement_tasks = []
    for solver_id, profile in solver_profiles.items():
        own_solution = next(
            sol for sol in initial_solutions if sol.get("solution_id") == solver_id
        )
        reviews_for_solver = [
            review for review in peer_reviews if review.get("solution_id") == solver_id
        ]
        refinement_tasks.append(
            (
                solver_id,
                lambda solver_id=solver_id,
                profile=profile,
                own_solution=own_solution,
                reviews_for_solver=reviews_for_solver: _complete_json(
                    client,
                    config,
                    system=refinement_system(profile, solver_id),
                    user=refinement_user(
                        question, solver_id, own_solution, reviews_for_solver
                    ),
                ),
            )
        )

    refined_solutions = []
    for solver_id, parsed in _run_parallel(refinement_tasks, max_workers=max_workers):
        parsed.setdefault("solution_id", solver_id)
        refined_solutions.append(parsed)

    # Stage 4: final judge.
    raw = client.complete(
        system=judge_system(judge_profile),
        user=judge_user(question, initial_solutions, peer_reviews, refined_solutions),
        temperature=config.temperature,
        max_output_tokens=config.max_output_tokens,
    )
    judge_decision = parse_json_object(raw)

    return {
        "problem": problem,
        "role_assessments": assessments,
        "role_assignment": assignment["assignment_summary"],
        "single_llm_baseline": single_baseline,
        "initial_solutions": initial_solutions,
        "peer_reviews": peer_reviews,
        "refined_solutions": refined_solutions,
        "judge_decision": judge_decision,
    }
