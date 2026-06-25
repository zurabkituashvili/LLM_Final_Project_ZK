from __future__ import annotations

import json
from typing import Any

from debate_system.agents import AgentProfile


JSON_ONLY_RULE = (
    "Return only valid JSON. Do not wrap it in Markdown. "
    "Do not include commentary outside the JSON object."
)


def role_assessment_system(agent: AgentProfile) -> str:
    return (
        f"You are {agent.name}. Your reasoning style: {agent.style}\n"
        "You are participating in a multi-agent debate system. "
        f"{JSON_ONLY_RULE}"
    )


def role_assessment_user(question: str) -> str:
    return f"""
For the problem below, self-assess whether you should act as a Solver or as the Final Judge.

Problem:
{question}

Return this JSON schema exactly:
{{
  "role_preferences": ["Solver", "Judge"],
  "solver_confidence": 0.0,
  "judge_confidence": 0.0,
  "reasoning": "brief reason"
}}
"""


def solver_system(agent: AgentProfile, solver_id: str) -> str:
    return (
        f"You are {agent.name}, assigned as {solver_id}. "
        f"Your style: {agent.style}\n"
        "Solve independently. Do not mention peer solvers. "
        "Be concise but include enough reasoning to be checkable. "
        f"{JSON_ONLY_RULE}"
    )


def solver_user(question: str, solver_id: str) -> str:
    return f"""
Solve the problem independently.

Problem:
{question}

Return this JSON schema:
{{
  "solution_id": "{solver_id}",
  "reasoning": ["step 1", "step 2", "step 3"],
  "final_answer": "short final answer only",
  "confidence": 0.0
}}
"""


def review_system(agent: AgentProfile, reviewer_id: str) -> str:
    return (
        f"You are {agent.name}, assigned as {reviewer_id}. "
        f"Your style: {agent.style}\n"
        "Review the peer solution adversarially but fairly. "
        "Focus on correctness, missing assumptions, edge cases, and calculation errors. "
        f"{JSON_ONLY_RULE}"
    )


def review_user(question: str, reviewer_id: str, peer_solution: dict[str, Any]) -> str:
    return f"""
Original problem:
{question}

You are {reviewer_id}. Review this peer solution:
{json.dumps(peer_solution, ensure_ascii=False, indent=2)}

Return this JSON schema:
{{
  "reviewer_id": "{reviewer_id}",
  "solution_id": "{peer_solution.get("solution_id", "unknown")}",
  "evaluation": {{
    "strengths": ["..."],
    "weaknesses": ["..."],
    "errors": [
      {{
        "location": "specific step or claim",
        "error_type": "calculation_error | logical_error | missing_edge_case | unclear_reasoning | none",
        "description": "...",
        "severity": "minor | major | critical"
      }}
    ],
    "suggested_changes": ["..."]
  }},
  "overall_assessment": "correct | promising_but_flawed | likely_wrong | unclear"
}}
"""


def refinement_system(agent: AgentProfile, solver_id: str) -> str:
    return (
        f"You are {agent.name}, assigned as {solver_id}. "
        f"Your style: {agent.style}\n"
        "Revise your own solution using peer feedback. "
        "Explicitly accept or reject each critique. "
        f"{JSON_ONLY_RULE}"
    )


def refinement_user(
    question: str,
    solver_id: str,
    original_solution: dict[str, Any],
    reviews: list[dict[str, Any]],
) -> str:
    return f"""
Original problem:
{question}

Your original solution:
{json.dumps(original_solution, ensure_ascii=False, indent=2)}

Peer reviews of your solution:
{json.dumps(reviews, ensure_ascii=False, indent=2)}

Return this JSON schema:
{{
  "solution_id": "{solver_id}",
  "changes_made": [
    {{
      "critique": "short summary of critique",
      "response": "how you addressed it or why it is wrong",
      "accepted": true
    }}
  ],
  "refined_solution": ["step 1", "step 2", "step 3"],
  "refined_answer": "short final answer only",
  "confidence": 0.0
}}
"""


def judge_system(agent: AgentProfile) -> str:
    return (
        f"You are {agent.name}, assigned as the Final Judge. "
        f"Your style: {agent.style}\n"
        "Evaluate all original solutions, peer reviews, and refined solutions. "
        "Select the best final answer based on correctness, reasoning quality, and handling of critique. "
        "Do not average bad answers; choose the most defensible solution. "
        f"{JSON_ONLY_RULE}"
    )


def judge_user(
    question: str,
    original_solutions: list[dict[str, Any]],
    peer_reviews: list[dict[str, Any]],
    refined_solutions: list[dict[str, Any]],
) -> str:
    return f"""
Original problem:
{question}

Original solver solutions:
{json.dumps(original_solutions, ensure_ascii=False, indent=2)}

Peer reviews:
{json.dumps(peer_reviews, ensure_ascii=False, indent=2)}

Refined solver solutions:
{json.dumps(refined_solutions, ensure_ascii=False, indent=2)}

Return this JSON schema:
{{
  "winner": "solver_1 | solver_2 | solver_3",
  "confidence": 0.0,
  "reasoning": "why this refined solution is strongest",
  "best_answer": "copy the winner's final answer here"
}}
"""


def single_baseline_system() -> str:
    return (
        "You are a single independent LLM baseline. Solve the problem once without debate. "
        f"{JSON_ONLY_RULE}"
    )


def single_baseline_user(question: str) -> str:
    return f"""
Solve this problem once.

Problem:
{question}

Return this JSON schema:
{{
  "reasoning": ["step 1", "step 2", "step 3"],
  "final_answer": "short final answer only",
  "confidence": 0.0
}}
"""
