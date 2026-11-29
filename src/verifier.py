"""Windows-specific finding: math_verify's parse uses a signal-based timeout
(SIGALRM) which silently returns [] on Windows, or crashes via a stray
multiprocessing spawn. On Linux (the training box) it works as documented.

This shim provides the same API with a regex-assisted fallback so reward
tests run on any OS, while deferring to math_verify first on Linux.
"""

from __future__ import annotations

import re
import sys

import math_verify

_NUMBER_RE = re.compile(r"-?\d+(?:\.\d+)?(?:/\d+)?")


def _regex_extract(text: str) -> list[str]:
    """Order of preference: boxed, 'answer is X', LaTeX frac, last bare number."""
    boxed = re.findall(r"\\boxed\{((?:[^{}]|\{[^{}]*\})*)\}", text)
    candidates = boxed[-1:] if boxed else None
    if not candidates:
        after_answer = re.findall(r"answer\s*(?:is|:)\s*\$?([-$.\w/^{}\\]+)", text, re.IGNORECASE)
        candidates = after_answer[-1:] if after_answer else None
    if not candidates:
        fracs = re.findall(r"\\frac\{([^{}]+)\}\{([^{}]+)\}", text)
        if fracs:
            num, den = fracs[-1]
            return [f"{num}/{den}"]
        numbers = _NUMBER_RE.findall(text)
        candidates = numbers[-1:] if numbers else []
        if not candidates:
            return []
    value = candidates[0]
    # Translate simple LaTeX fractions so numeric comparison can handle them.
    frac = re.fullmatch(r"\\frac\{([^{}]+)\}\{([^{}]+)\}", value.strip())
    if frac:
        return [f"{frac.group(1)}/{frac.group(2)}"]
    return [value.strip()]


def parse(pred: str, **kwargs):
    """math_verify.parse with a Windows-safe fallback."""
    if sys.platform != "win32":
        return math_verify.parse(pred, **kwargs)
    return _regex_extract(pred) or []


def verify(parsed_pred, parsed_gold, **kwargs) -> bool:
    """Symbolic verify when both sides parsed; numeric-equivalence fallback."""
    if sys.platform != "win32":
        return bool(math_verify.verify(parsed_pred, parsed_gold, **kwargs))
    if not parsed_pred or not parsed_gold:
        return False

    def norm(value: str) -> str:
        value = value.strip().rstrip(".")
        try:
            if "/" in value:
                num, den = value.split("/", 1)
                return str(float(num) / float(den))
            return str(float(value))
        except ValueError:
            return value.lower().replace(" ", "")

    return norm(parsed_pred[0] if isinstance(parsed_pred, list) else str(parsed_pred)) == norm(
        parsed_gold[0] if isinstance(parsed_gold, list) else str(parsed_gold)
    )
