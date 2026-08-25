"""
Instruction-following evaluation (project scope §13).

Tests whether the model follows explicit instructions: valid JSON, specific
fields/schema, fixed format, word limits, bullet counts, etc. Entirely
deterministic in Phase 2 — driven by TestCase.deterministic_checks (see
src/evaluation/deterministic.py run_checks() for recognized keys). An LLM
judge fallback for instructions that can't be checked in code lands in
Phase 3.

Metrics: instruction_following_score, format_pass_rate, schema_validity
(computed by summarizing EvaluationResults — see src/qa/test_runner.py).
"""

from typing import Optional

from . import deterministic
from .base_evaluator import BaseEvaluator, EvalStatus, EvaluationResult


class InstructionEvaluator(BaseEvaluator):
    category = "instruction"

    def __init__(self, llm_judge=None):
        self.llm_judge = llm_judge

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

        checks = dict(test_case.deterministic_checks)
        if not checks:
            return EvaluationResult(
                test_id=test_case.test_id,
                category=self.category,
                status=EvalStatus.ERROR,
                score=0.0,
                reason=(
                    "No deterministic_checks configured for this test case, "
                    "and no LLM judge is available yet (Phase 3)."
                ),
                severity=test_case.severity,
            )

        check_results = deterministic.run_checks(generation_result.response, checks)
        return deterministic.evaluation_result_from_checks(
            test_case.test_id, self.category, test_case.severity, check_results
        )
