from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv


@dataclass(frozen=True)
class Config:
    """Runtime configuration for the debate pipeline."""

    model: str
    temperature: float
    max_output_tokens: int
    request_timeout_seconds: float
    root_dir: Path

    @classmethod
    def from_env(
        cls,
        model: str | None = None,
        temperature: float = 0.2,
        max_output_tokens: int = 1800,
        request_timeout_seconds: float = 90.0,
    ) -> "Config":
        load_dotenv()
        root_dir = Path(__file__).resolve().parents[1]
        selected_model = model or os.getenv("OPENAI_MODEL", "gpt-4o-mini")

        if not os.getenv("OPENAI_API_KEY"):
            raise RuntimeError(
                "OPENAI_API_KEY was not found. Create a .env file in the project root "
                "or export OPENAI_API_KEY in your terminal."
            )

        return cls(
            model=selected_model,
            temperature=temperature,
            max_output_tokens=max_output_tokens,
            request_timeout_seconds=request_timeout_seconds,
            root_dir=root_dir,
        )
