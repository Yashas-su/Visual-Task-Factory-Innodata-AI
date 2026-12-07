"""Prompt construction: one strict output format, identical for answerable and unanswerable items."""
from __future__ import annotations

from ..core.schema import UNANSWERABLE, Task

CONDITIONS = ("direct", "reasoning")

FORMAT_LINES = {
    "numeric": "<answer> must be a single number, without units or thousands separators.",
    "integer": "<answer> must be a single whole number.",
    "boolean": "<answer> must be exactly yes or no.",
    "categorical": "<answer> must be a single short label.",
    "multiple_choice": "<answer> must be the text of exactly one of the options.",
    "set": "<answer> must be a comma-separated list of items, in any order (write none if the list is empty).",
    "ordered_list": "<answer> must be a comma-separated list of items, in order (write none if the list is empty).",
}

CONDITION_LINES = {
    "direct": "Reply with only one final line of the form `ANSWER: <answer>` and nothing else.",
    "reasoning": "Reason briefly (at most five short sentences), then finish with one final line of the form `ANSWER: <answer>`.",
}


def format_type(task: Task) -> str:
    """Answer format shown to the model: the *template's* type, never leaking that an item is unanswerable."""
    ft = task.meta.get("format_type") or task.answer_type
    return "categorical" if ft == "unanswerable" else ft


def build_prompt(task: Task, condition: str = "direct") -> str:
    if condition not in CONDITION_LINES:
        raise ValueError(f"unknown condition {condition!r}")
    ft = format_type(task)
    lines = ["You are given an image and a question about it.", "", f"Question: {task.question}", ""]
    if task.choices and ft in ("categorical", "multiple_choice"):
        lines.append("Options: " + "; ".join(task.choices))
    lines.append(FORMAT_LINES.get(ft, FORMAT_LINES["categorical"]))
    lines.append(f"If the image does not contain enough information to answer, the answer is: {UNANSWERABLE}")
    lines.append(CONDITION_LINES[condition])
    return "\n".join(lines)


def prompt_hash(prompt: str) -> str:
    from ..core.io import sha256_text
    return sha256_text(prompt)[:16]
