from __future__ import annotations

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

    # Baseline: one direct LLM answer without debate.
    baseline_raw = client.complete(
        system=single_baseline_system(),
        user=single_baseline_user(question),
        temperature=config.temperature,
        max_output_tokens=config.max_output_tokens,
    )
    single_baseline = parse_json_object(baseline_raw)

    # Stage 0: all four candidate agents self-assess.
    assessments: dict[str, dict[str, Any]] = {}
    for profile in profiles:
        raw = client.complete(
            system=role_assessment_system(profile),
            user=role_assessment_user(question),
            temperature=config.temperature,
            max_output_tokens=700,
        )
        assessments[profile.candidate_id] = parse_json_object(raw)

    # Stage 0.5: deterministic role assignment.
    assignment = assign_roles(profiles, assessments)
    solver_profiles: dict[str, AgentProfile] = assignment["solvers"]
    judge_profile: AgentProfile = assignment["judge"]

    # Stage 1: independent solutions.
    initial_solutions: list[dict[str, Any]] = []
    for solver_id, profile in solver_profiles.items():
        raw = client.complete(
            system=solver_system(profile, solver_id),
            user=solver_user(question, solver_id),
            temperature=config.temperature,
            max_output_tokens=config.max_output_tokens,
        )
        parsed = parse_json_object(raw)
        parsed.setdefault("solution_id", solver_id)
        initial_solutions.append(parsed)

    # Stage 2: each solver reviews the other two.
    peer_reviews: list[dict[str, Any]] = []
    for reviewer_id, profile in solver_profiles.items():
        for peer_solution in initial_solutions:
            if peer_solution.get("solution_id") == reviewer_id:
                continue
            raw = client.complete(
                system=review_system(profile, reviewer_id),
                user=review_user(question, reviewer_id, peer_solution),
                temperature=config.temperature,
                max_output_tokens=config.max_output_tokens,
            )
            parsed = parse_json_object(raw)
            parsed.setdefault("reviewer_id", reviewer_id)
            parsed.setdefault(
                "solution_id", peer_solution.get("solution_id", "unknown")
            )
            peer_reviews.append(parsed)

    # Stage 3: each solver refines based on two peer reviews.
    refined_solutions: list[dict[str, Any]] = []
    for solver_id, profile in solver_profiles.items():
        own_solution = next(
            sol for sol in initial_solutions if sol.get("solution_id") == solver_id
        )
        reviews_for_solver = [
            review for review in peer_reviews if review.get("solution_id") == solver_id
        ]
        raw = client.complete(
            system=refinement_system(profile, solver_id),
            user=refinement_user(question, solver_id, own_solution, reviews_for_solver),
            temperature=config.temperature,
            max_output_tokens=config.max_output_tokens,
        )
        parsed = parse_json_object(raw)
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
