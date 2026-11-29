"""Shared chat-template helpers.

Template drift (train prompt formatted differently than eval prompt) is the
most common silent failure in RLVR runs — the model's reward curve climbs
while eval stays flat because the model never sees the eval format.
ALL prompt construction must go through this module.
"""

from __future__ import annotations

import re
from datasets import load_dataset

SYSTEM_PROMPT = (
    "Solve the math problem. Think step by step, then give the final answer "
    "inside \\boxed{}, like \\boxed{42}."
)

BOXED_RE = re.compile(r"\\boxed\{([^{}]+)\}")


def format_prompt(question: str, tokenizer) -> str:
    """One canonical prompt format for training AND evaluation."""
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": question},
    ]
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def load_gsm8k(split: str = "train", limit: int | None = None):
    """Yields dicts with `prompt` (formatted) and `solution` (raw, for the reward fn)."""
    ds = load_dataset("openai/gsm8k", "main", split=split)
    if limit:
        ds = ds.select(range(limit))

    def _format(example):
        return {"prompt": format_prompt(example["question"], _tokenizer_holder.tokenizer),
                "solution": example["answer"]}

    return ds.map(_format)


class _TokenizerHolder:
    tokenizer = None


_tokenizer_holder = _TokenizerHolder()


def bind_tokenizer(tokenizer) -> None:
    """Call once after loading the tokenizer; dataset formatting needs it."""
    _tokenizer_holder.tokenizer = tokenizer


def extract_boxed(text: str) -> str | None:
    """Last \\boxed{...} in a completion, for eval-side answer extraction."""
    matches = BOXED_RE.findall(text)
    return matches[-1].strip() if matches else None
