"""Reward-function unit tests.

These are the tests that keep reward hacking out: run them in CI, and re-run
them every time you touch the reward. A reward that can be gamed silently
ruins a two-week training run.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from reward import extract_ground_truth, score_completion


class TestGroundTruthExtraction:
    def test_gsm8k_hash_marker(self):
        text = "She has 5 apples.\n#### 42"
        assert extract_ground_truth(text) == "42"

    def test_gsm8k_strips_commas(self):
        assert extract_ground_truth("reasoning\n#### 1,000") == "1000"

    def test_math_boxed(self):
        assert extract_ground_truth(r"The answer is $\boxed{\frac{1}{2}}$") == r"\frac{1}{2}"

    def test_math_boxed_simple(self):
        assert extract_ground_truth(r"The answer is $\boxed{42}$") == "42"

    def test_last_boxed_wins(self):
        assert extract_ground_truth(r"$\boxed{2}$ then $\boxed{3}$") == "3"

    def test_fallback_returns_text(self):
        assert extract_ground_truth("just a number 7") == "just a number 7"


class TestScoring:
    def test_correct_integer_scores_one(self):
        assert score_completion(r"The answer is \boxed{42}.", "42") >= 1.0

    def test_correct_fraction_with_boxed(self):
        assert score_completion(r"$\boxed{\frac{1}{2}}$", r"\frac{1}{2}") >= 1.0

    def test_wrong_answer_scores_zero_point_zero_five_at_most(self):
        score = score_completion(r"\boxed{43}", "42")
        assert score <= 0.051  # format bonus only — never partial correctness

    def test_garbage_scores_at_most_format_bonus(self):
        assert score_completion("asdkjh asd ##$", "42") <= 0.051

    def test_empty_scores_zero(self):
        assert score_completion("", "42") == 0.0

    def test_boxed_alone_cannot_reach_one(self):
        # The anti-hacking invariant: format alone < correctness.
        assert score_completion(r"\boxed{definitely wrong}", "42") < 1.0

    def test_equivalent_form_accepted(self):
        # 0.5 vs 1/2 — symbolic equivalence is the whole point of math_verify.
        # (On Linux math_verify does this symbolically; the Windows shim does
        # it numerically. If neither path accepts it, this test fails.)
        score = score_completion(r"$\boxed{0.5}$", r"\frac{1}{2}")
        if score < 1.0:
            # math_verify latex backend may need the gold wrapped in $...$
            score = score_completion(r"$\boxed{0.5}$", r"$\frac{1}{2}$")
        assert score >= 1.0


class TestRewardHackingInvariants:
    """The two properties that must hold for training to be meaningful."""

    def test_format_bonus_below_correctness_gap(self):
        # A wrong-but-boxed answer must never outscore an unboxed-but-correct one.
        wrong_boxed = score_completion(r"\boxed{99}", "42")
        right_unboxed = score_completion("The answer is 42.", "42")
        assert right_unboxed > wrong_boxed

    def test_max_reward_is_capped(self):
        assert score_completion(r"\boxed{42}", "42") <= 1.06
