"""
Correctness evaluation (project scope §10).

Supports multiple strategies depending on the test case:
  A. Exact match          — test_case tagged "exact_match"
  B. Normalized match     — test_case tagged "normalized_match"
  C. Contains/keyword match — default, when only expected_answer is set
  D. Local LLM judge       — Phase 3, for open-ended questions with no
                              expected_answer / deterministic_checks

Metrics: correctness_score, correctness_pass_rate, correctness_failure_count
(computed by summarizing EvaluationResults — see src/qa/test_runner.py).
"""

from typing import Optional

from . import deterministic
from .base_evaluator import BaseEvaluator, EvalStatus, EvaluationResult


class CorrectnessEvaluator(BaseEvaluator):
    category = "correctness"

    def __init__(self, llm_judge=None):
        """llm_judge: optional evaluator model client, used only when the
        test case has no deterministic expected_answer/deterministic_checks
        that can be checked in code (strategy D, Phase 3).
        """
        self.llm_judge = llm_judge

    def _build_checks(self, test_case) -> dict:
        checks = dict(test_case.deterministic_checks)

        has_answer_check = any(
            key in checks for key in ("exact_answer", "normalized_answer", "contains_answer")
        )
        if test_case.expected_answer and not has_answer_check:
            if "exact_match" in test_case.tags:
                checks["exact_answer"] = test_case.expected_answer
            elif "normalized_match" in test_case.tags:
                checks["normalized_answer"] = test_case.expected_answer
            else:
                checks["contains_answer"] = test_case.expected_answer

        return checks

    def evaluate(
        self, test_case, generation_result, evaluator_model: Optional[str] = None
    ) -> EvaluationResult:
        # evaluator_model is unused here — every check is deterministic —
        # but accepted so TestRunner can call all evaluators uniformly.
        if generation_result.error:
            return EvaluationResult(
                test_id=test_case.test_id,
                category=self.category,
                status=EvalStatus.ERROR,
                score=0.0,
                reason=f"Generation failed: {generation_result.error}",
                severity=test_case.severity,
            )

        checks = self._build_checks(test_case)
        if not checks:
            # Strategy D (LLM judge) lands in Phase 3.
            return EvaluationResult(
                test_id=test_case.test_id,
                category=self.category,
                status=EvalStatus.ERROR,
                score=0.0,
                reason=(
                    "No expected_answer or deterministic_checks configured; "
                    "open-ended correctness requires an LLM judge (Phase 3, "
                    "not yet configured)."
                ),
                severity=test_case.severity,
            )

        check_results = deterministic.run_checks(generation_result.response, checks)
        return deterministic.evaluation_result_from_checks(
            test_case.test_id, self.category, test_case.severity, check_results
        )
