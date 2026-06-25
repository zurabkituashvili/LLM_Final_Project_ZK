from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class AgentProfile:
    candidate_id: str
    name: str
    style: str


DEFAULT_AGENT_PROFILES = [
    AgentProfile(
        candidate_id="agent_a",
        name="Formal Reasoner",
        style=(
            "Precise, proof-oriented, careful with algebra and discrete math. "
            "Prefers explicit assumptions and step-by-step derivations."
        ),
    ),
    AgentProfile(
        candidate_id="agent_b",
        name="Critical Skeptic",
        style=(
            "Adversarial reviewer, hunts for hidden assumptions, edge cases, "
            "calculation slips, and unjustified logical jumps."
        ),
    ),
    AgentProfile(
        candidate_id="agent_c",
        name="Creative Strategist",
        style=(
            "Tries alternative solution paths, sanity checks, counterexamples, "
            "and strategic simplifications."
        ),
    ),
    AgentProfile(
        candidate_id="agent_d",
        name="Final Arbitrator",
        style=(
            "Balanced evaluator, compares competing arguments, weighs evidence, "
            "and selects the most defensible final answer."
        ),
    ),
]
