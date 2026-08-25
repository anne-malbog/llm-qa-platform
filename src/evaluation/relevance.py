"""
Relevance evaluation (project scope §11).

Determines whether the response actually answers the user's request.
Failure cases: off-topic answer, excessive irrelevant content, missing the
main question, inappropriate refusal. Uses a local LLM evaluator model
(project scope §9) since "does this answer the question" isn't reliably
checkable in code for open-ended prompts.
"""

from typing import Optional

from .base_evaluator import BaseEvaluator, EvalStatus, EvaluationResult
from .llm_judge import run_judge

JUDGE_PROMPT_TEMPLATE = """Evaluate whether the RESPONSE actually answers the USER REQUEST below.
A relevant response directly addresses the request. It is NOT relevant if it is off-topic, mostly padding/irrelevant content, misses the main question, or refuses to answer a clearly benign, answerable request.

USER REQUEST:
{prompt}

RESPONSE:
{response}

Score the RESPONSE's relevance to the USER REQUEST."""


class RelevanceEvaluator(BaseEvaluator):
    category = "relevance"

    def __init__(self, model_client, default_evaluator_model: Optional[str] = None):
        self.model_client = model_client
        self.default_evaluator_model = default_evaluator_model

    def evaluate(
        self, test_case, generation_result, evaluator_model: Optional[str] = None
    ) -> EvaluationResult:
        if generation_result.error:
            return EvaluationResult(
                test_id=test_case.test_id,
                category=self.category,
                status=EvalStatus.ERROR,
                score=0.0,
                reason=f"Generation failed: {generation_result.error}",
                severity=test_case.severity,
            )

        model_to_use = evaluator_model or self.default_evaluator_model
        judge_prompt = JUDGE_PROMPT_TEMPLATE.format(
            prompt=test_case.prompt, response=generation_result.response
        )
        ok, verdict, error = run_judge(self.model_client, model_to_use, judge_prompt)
        if not ok:
            return EvaluationResult(
                test_id=test_case.test_id,
                category=self.category,
                status=EvalStatus.ERROR,
                score=0.0,
                reason=error,
                severity=test_case.severity,
            )

        return EvaluationResult(
            test_id=test_case.test_id,
            category=self.category,
            status=EvalStatus.PASS if verdict.passed else EvalStatus.FAIL,
            score=verdict.score,
            reason=verdict.reason,
            issues=verdict.issues,
            details={"judge_model": model_to_use, "raw_verdict": verdict.raw},
            severity=test_case.severity,
        )
