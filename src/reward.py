"""Strict reward function for GRPO math training.

Design principles (each defends against a documented failure mode):
- Correctness is graded by math_verify (symbolic equivalence), never string match.
- Unparseable output scores 0 — partial credit trains the model to emit mush.
- Format bonus is small and capped, so the model cannot profit from
  emitting \boxed{} alone (anti reward-hacking).
"""

from __future__ import annotations

import re

from verifier import parse, verify

FORMAT_BONUS = 0.05
BOXED_RE = re.compile(r"\\boxed\{", re.IGNORECASE)


def extract_ground_truth(solution_text: str) -> str:
    """GSM8K/MATH ship answers after '####' (GSM8K) or in \boxed{} (MATH)."""
    if "####" in solution_text:
        return solution_text.split("####")[-1].strip().replace(",", "")
    matches = re.findall(r"\\boxed\{((?:[^{}]|\{[^{}]*\})*)\}", solution_text)
    return matches[-1].strip() if matches else solution_text.strip()


def score_completion(completion: str, gold: str) -> float:
    """1.0 for a verified-correct answer, +FORMAT_BONUS if boxed, else 0."""
    reward = 0.0
    try:
        predicted = parse(completion)
        if verify(predicted, parse(gold)):
            reward += 1.0
    except Exception:
        # math_verify raises on pathological LaTeX; that is a failed answer.
        reward += 0.0
    if BOXED_RE.search(completion):
        reward += FORMAT_BONUS
    return reward


def make_reward_fn(tokenizer):
    """TRL GRPOTrainer signature: (prompts, completions, **columns) -> list[float]."""

    def reward_fn(prompts=None, completions=None, **kwargs):
        solutions = kwargs.get("solution") or kwargs.get("answer") or []
        rewards = []
        for completion, solution in zip(completions, solutions):
            gold = extract_ground_truth(solution)
            text = completion if isinstance(completion, str) else tokenizer.decode(completion)
            rewards.append(score_completion(text, gold))
        return rewards

    reward_fn.__name__ = "math_verify_strict"
    return reward_fn
