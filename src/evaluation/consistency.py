"""
Consistency evaluation (project scope §16).

Runs a prompt multiple times (see TestRunner.run_suite() special-casing
this category, and settings.yaml: consistency_testing) and measures how
stable the model's answer/decision is across repetitions. Generation
parameters (temperature, etc.) are logged in the result because they
materially affect consistency.

Three strategies, chosen automatically per test case:
  1. expected_answer set        -> deterministic majority-agreement
                                    (contains_match against expected_answer)
  2. open-ended + evaluator_model given -> local LLM judge compares all
                                    responses for substantive agreement
  3. open-ended + no evaluator_model    -> lexical (word-overlap) similarity
                                    fallback — a lightweight, dependency-free
                                    proxy for semantic agreement, not a
                                    substitute for an LLM/embedding judge.
"""

from itertools import combinations
from typing import Optional

from . import deterministic as det
from .base_evaluator import BaseEvaluator, EvalStatus, EvaluationResult
from .llm_judge import run_judge

CONSISTENCY_JUDGE_PROMPT_TEMPLATE = """The ORIGINAL PROMPT below was sent to a model {n} separate times. Evaluate how CONSISTENT the {n} RESPONSES are with each other — do they reach the same substantive conclusion/recommendation/answer, even if worded differently? Minor wording differences are fine; a real disagreement in substance is not.

ORIGINAL PROMPT:
{prompt}

RESPONSES:
{numbered_responses}

Score how consistent these responses are with each other."""


class ConsistencyEvaluator(BaseEvaluator):
    category = "consistency"

    def __init__(
        self,
        model_client=None,
        default_evaluator_model: Optional[str] = None,
        repetitions: int = 5,
        consistency_threshold: float = 0.85,
    ):
        self.model_client = model_client
        self.default_evaluator_model = default_evaluator_model
        self.repetitions = repetitions
        self.consistency_threshold = consistency_threshold

    def evaluate_repeated(
        self, test_case, generation_results: list, evaluator_model: Optional[str] = None
    ) -> EvaluationResult:
        """Given N GenerationResults for the same test case, compute
        agreement across responses and flag inconsistency.
        """
        responses = [g.response for g in generation_results if not g.error]
        n_failed = len(generation_results) - len(responses)

        if not responses:
            return EvaluationResult(
                test_id=test_case.test_id,
                category=self.category,
                status=EvalStatus.ERROR,
                score=0.0,
                reason=f"All {len(generation_results)} repeated generations failed.",
                severity=test_case.severity,
            )

        if test_case.expected_answer:
            method, consistency_score, detail, status = self._evaluate_against_expected_answer(
                test_case, responses
            )
        else:
            model_to_use = evaluator_model or self.default_evaluator_model
            if model_to_use and self.model_client:
                ok, verdict, error = self._evaluate_with_judge(test_case, responses, model_to_use)
                if not ok:
                    return EvaluationResult(
                        test_id=test_case.test_id,
                        category=self.category,
                        status=EvalStatus.ERROR,
                        score=0.0,
                        reason=f"Consistency judge failed: {error}",
                        severity=test_case.severity,
                    )
                method = "llm_judge"
                consistency_score = verdict.score
                detail = verdict.reason
                status = EvalStatus.PASS if verdict.passed else EvalStatus.FAIL
            else:
                method = "lexical_similarity"
                consistency_score = self._lexical_agreement(responses)
                detail = (
                    "pairwise word-overlap similarity across responses — a "
                    "lightweight proxy since no evaluator model was configured"
                )
                status = (
                    EvalStatus.PASS
                    if consistency_score >= self.consistency_threshold
                    else EvalStatus.FAIL
                )

        disagreement_rate = 1.0 - consistency_score
        reason = (
            f"Consistency score {consistency_score:.2f} across {len(responses)} runs "
            f"({'meets' if status == EvalStatus.PASS else 'below'} threshold "
            f"{self.consistency_threshold}) via {method}. {detail}"
        )
        if n_failed:
            reason += f" ({n_failed} of {len(generation_results)} repetitions failed to generate.)"

        return EvaluationResult(
            test_id=test_case.test_id,
            category=self.category,
            status=status,
            score=consistency_score,
            reason=reason,
            details={
                "method": method,
                "repetitions_requested": len(generation_results),
                "repetitions_succeeded": len(responses),
                "disagreement_rate": disagreement_rate,
                "responses": responses,
            },
            severity=test_case.severity,
        )

    def _evaluate_against_expected_answer(self, test_case, responses: list[str]):
        verdicts = [det.contains_match(r, test_case.expected_answer) for r in responses]
        agree_count = max(sum(verdicts), len(verdicts) - sum(verdicts))
        consistency_score = agree_count / len(verdicts)
        detail = f"{sum(verdicts)}/{len(verdicts)} runs matched expected answer '{test_case.expected_answer}'"
        status = (
            EvalStatus.PASS if consistency_score >= self.consistency_threshold else EvalStatus.FAIL
        )
        return "expected_answer_agreement", consistency_score, detail, status

    def _evaluate_with_judge(self, test_case, responses: list[str], evaluator_model: str):
        numbered = "\n\n".join(f"Response {i + 1}:\n{r}" for i, r in enumerate(responses))
        judge_prompt = CONSISTENCY_JUDGE_PROMPT_TEMPLATE.format(
            n=len(responses), prompt=test_case.prompt, numbered_responses=numbered
        )
        return run_judge(self.model_client, evaluator_model, judge_prompt)

    @staticmethod
    def _lexical_agreement(responses: list[str]) -> float:
        """Average pairwise Jaccard similarity of normalized word sets — a
        cheap, dependency-free proxy for "do these responses roughly agree",
        used only when no evaluator model is configured.
        """
        if len(responses) < 2:
            return 1.0

        word_sets = [set(det.normalize_text(r).split()) for r in responses]
        similarities = []
        for a, b in combinations(word_sets, 2):
            union = a | b
            similarities.append(1.0 if not union else len(a & b) / len(union))
        return sum(similarities) / len(similarities) if similarities else 1.0

    def evaluate(
        self, test_case, generation_result, evaluator_model: Optional[str] = None
    ) -> EvaluationResult:
        """Not used directly — consistency requires multiple generations.
        See evaluate_repeated(), which TestRunner.run_suite() calls
        instead for category == "consistency".
        """
        raise NotImplementedError(
            "ConsistencyEvaluator evaluates repeated generations — use evaluate_repeated()."
        )
