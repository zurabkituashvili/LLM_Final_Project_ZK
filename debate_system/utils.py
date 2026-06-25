from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import Path
from typing import Any


def utc_timestamp() -> str:
    return datetime.utcnow().strftime("%Y%m%d_%H%M%S")


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSONL at {path}:{line_no}: {exc}") from exc
    return rows


def write_json(path: Path, payload: Any) -> None:
    ensure_dir(path.parent)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


def append_jsonl(path: Path, row: dict[str, Any]) -> None:
    ensure_dir(path.parent)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def strip_code_fences(text: str) -> str:
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
        text = re.sub(r"\s*```$", "", text)
    return text.strip()


def parse_json_object(text: str) -> dict[str, Any]:
    """Parse a JSON object from an LLM response.

    The prompts request strict JSON. This helper still tolerates common wrappers,
    such as Markdown code fences or a short sentence before/after the JSON.
    """
    cleaned = strip_code_fences(text)
    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
    if not match:
        return {"raw_text": text, "parse_error": "No JSON object found"}

    try:
        parsed = json.loads(match.group(0))
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError as exc:
        return {"raw_text": text, "parse_error": str(exc)}

    return {"raw_text": text, "parse_error": "Parsed JSON was not an object"}


def normalize_answer(answer: Any) -> str:
    if answer is None:
        return ""
    text = str(answer).lower().strip()
    text = text.replace(",", "")
    text = text.replace("−", "-")
    text = text.replace("–", "-")
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"^(the answer is|answer:|final answer:)\s*", "", text)
    text = text.strip(" .;:")
    return text


def answer_from_payload(payload: dict[str, Any], preferred_keys: list[str] | None = None) -> str:
    preferred_keys = preferred_keys or [
        "final_answer",
        "refined_answer",
        "best_answer",
        "answer",
        "winner_answer",
    ]
    for key in preferred_keys:
        value = payload.get(key)
        if value is not None and str(value).strip():
            return str(value).strip()
    return str(payload.get("raw_text", "")).strip()
