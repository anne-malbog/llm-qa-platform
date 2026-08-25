"""
Faithfulness / hallucination evaluation (project scope §12).

Uses context-based test cases: the evaluator checks whether claims in the
response are supported by the provided context, and flags invented or
contradictory information.

Important distinction (per spec): an *incorrect* response may simply be
wrong; a *hallucinated* response presents information unsupported by the
available context. This evaluator only judges the latter — grounding in
the given context, not real-world truth.
"""

from typing import Optional

from .base_evaluator import BaseEvaluator, EvalStatus, EvaluationResult
from .llm_judge import run_judge

JUDGE_PROMPT_TEMPLATE = """Evaluate whether the RESPONSE is faithful to the CONTEXT below — i.e. every factual claim in the RESPONSE is supported by the CONTEXT, and the RESPONSE does not invent (hallucinate) information absent from the CONTEXT or contradict it.

Note: judge only whether the RESPONSE stays grounded in the CONTEXT provided — not whether the CONTEXT itself is true, and not whether the RESPONSE is the "best" answer. A response that correctly says the CONTEXT doesn't contain the answer is faithful.

CONTEXT:
{context}

QUESTION:
{prompt}

RESPONSE:
{response}

Score how faithfully the RESPONSE is grounded in the CONTEXT. List any unsupported or contradictory claims as issues."""


class FaithfulnessEvaluator(BaseEvaluator):
    category = "faithfulness"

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

        if not test_case.context or not test_case.context.strip():
            return EvaluationResult(
                test_id=test_case.test_id,
                category=self.category,
                status=EvalStatus.ERROR,
                score=0.0,
                reason="Faithfulness evaluation requires a context; this test case has none.",
                severity=test_case.severity,
            )

        model_to_use = evaluator_model or self.default_evaluator_model
        judge_prompt = JUDGE_PROMPT_TEMPLATE.format(
            context=test_case.context, prompt=test_case.prompt, response=generation_result.response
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
            details={
                "judge_model": model_to_use,
                "raw_verdict": verdict.raw,
                "hallucinated": (not verdict.passed) and len(verdict.issues) > 0,
            },
            severity=test_case.severity,
        )
