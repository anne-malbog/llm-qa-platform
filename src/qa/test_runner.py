"""
QA test runner (project scope §6-§7).

Loads standardized test cases, drives the candidate model through
LocalModelClient, dispatches each response to the appropriate
evaluator(s), and returns a full set of per-test results ready for
scoring, storage, and MLflow logging.
"""

import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional, Union

from src.utils.validators import validate_test_case_schema

PathLike = Union[str, Path]


@dataclass
class TestCase:
    """See project scope §6 for field definitions.

    deterministic_checks is a scaffold addition beyond the spec's listed
    fields ("fields such as..."): a small structured hint (e.g. required
    JSON fields, a bullet count, a word limit) that lets evaluators run
    Python checks instead of an LLM judge wherever possible (§8, §29).
    """

    # Not a pytest test class — stops pytest from trying to collect it
    # just because its name starts with "Test".
    __test__ = False

    test_id: str
    name: str
    category: str
    description: str
    prompt: str
    system_prompt: Optional[str] = None
    context: Optional[str] = None
    expected_answer: Optional[str] = None
    evaluation_criteria: list[str] = field(default_factory=list)
    severity: str = "MEDIUM"
    tags: list[str] = field(default_factory=list)
    enabled: bool = True
    deterministic_checks: dict[str, Any] = field(default_factory=dict)

    def build_prompt(self) -> str:
        """The text actually sent to the model: prompt, prefixed with
        context when the test case has one (matches ui/automated_qa.py's
        single-prompt behavior so suite runs and manual runs are consistent).
        """
        if self.context and self.context.strip():
            return f"Context:\n{self.context}\n\nQuestion:\n{self.prompt}"
        return self.prompt


def load_test_suite(path: PathLike, include_disabled: bool = False) -> list[TestCase]:
    """Load a JSONL file of test cases from data/test_cases/ into TestCase
    objects, skipping disabled entries unless include_disabled=True.

    Raises FileNotFoundError if the suite file is missing, and ValueError
    (with the offending line number) for malformed JSON or a record that
    fails schema validation.
    """
    suite_path = Path(path)
    if not suite_path.exists():
        raise FileNotFoundError(f"Test suite file not found: {suite_path}")

    test_cases: list[TestCase] = []
    with open(suite_path, "r", encoding="utf-8") as f:
        for line_number, raw_line in enumerate(f, start=1):
            line = raw_line.strip()
            if not line:
                continue

            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{suite_path}:{line_number}: invalid JSON — {exc}") from exc

            errors = validate_test_case_schema(record)
            if errors:
                raise ValueError(
                    f"{suite_path}:{line_number}: invalid test case "
                    f"'{record.get('test_id', '?')}' — {'; '.join(errors)}"
                )

            test_case = TestCase(
                test_id=record["test_id"],
                name=record["name"],
                category=record["category"],
                description=record["description"],
                prompt=record["prompt"],
                system_prompt=record.get("system_prompt"),
                context=record.get("context"),
                expected_answer=record.get("expected_answer"),
                evaluation_criteria=record.get("evaluation_criteria") or [],
                severity=record.get("severity", "MEDIUM"),
                tags=record.get("tags") or [],
                enabled=record.get("enabled", True),
                deterministic_checks=record.get("deterministic_checks") or {},
            )

            if test_case.enabled or include_disabled:
                test_cases.append(test_case)

    return test_cases


def list_test_suites(test_cases_dir: PathLike) -> list[str]:
    """Return the names (without extension) of available *.jsonl test suites,
    e.g. ["correctness", "safety", ...], for populating UI selectors.
    """
    directory = Path(test_cases_dir)
    if not directory.exists():
        return []
    return sorted(p.stem for p in directory.glob("*.jsonl"))


class TestRunner:
    """Orchestrates: select model -> select suite -> configure generation
    params -> run test cases -> save raw responses -> evaluate -> store
    results (project scope §7).
    """

    # Not a pytest test class — stops pytest from trying to collect it
    # just because its name starts with "Test".
    __test__ = False

    def __init__(
        self,
        model_client,
        evaluators: dict[str, Any],
        consistency_repetitions: int = 5,
        consistency_generation_parameters: Optional[dict[str, Any]] = None,
    ):
        self.model_client = model_client
        self.evaluators = evaluators  # category -> evaluator instance
        self.consistency_repetitions = consistency_repetitions
        self.consistency_generation_parameters = consistency_generation_parameters or {}

    def run_suite(
        self,
        model: str,
        test_cases: list[TestCase],
        generation_parameters: Optional[dict[str, Any]] = None,
        evaluator_model: Optional[str] = None,
    ) -> list[dict[str, Any]]:
        """Generate a response per test case, evaluate it, and return a
        list of result records preserving test id, model, prompt, context,
        response, evaluation scores, pass/fail, failure reason, severity,
        latency, and timestamp (project scope §7).

        A test case whose category has no registered evaluator yields an
        ERROR result explaining that, rather than raising — so a mixed-
        category suite (or a category whose evaluator is still a stub)
        doesn't abort the whole run.

        `evaluator_model` is passed through to LLM-as-judge evaluators
        (relevance, faithfulness, safety, injection, consistency); it's
        threaded through per-run (not fixed at construction) so the UI can
        make it configurable and flag when it matches the candidate model
        (project scope §9).

        category == "consistency" is special-cased: it runs the prompt
        `consistency_repetitions` times (using consistency_generation_
        parameters, e.g. a higher temperature — project scope §16) and
        calls evaluate_repeated() instead of evaluate().
        """
        from src.evaluation.base_evaluator import EvalStatus, EvaluationResult

        results: list[dict[str, Any]] = []

        for test_case in test_cases:
            evaluator = self.evaluators.get(test_case.category)

            if test_case.category == "consistency" and evaluator is not None:
                consistency_params = dict(generation_parameters or {})
                consistency_params.update(self.consistency_generation_parameters)

                generation_results = [
                    self.model_client.generate(
                        model=model,
                        prompt=test_case.build_prompt(),
                        system_prompt=test_case.system_prompt,
                        parameters=consistency_params,
                        test_id=test_case.test_id,
                    )
                    for _ in range(self.consistency_repetitions)
                ]
                eval_result = evaluator.evaluate_repeated(
                    test_case, generation_results, evaluator_model=evaluator_model
                )

                succeeded = [g for g in generation_results if not g.error]
                n_failed = len(generation_results) - len(succeeded)
                latencies = [g.latency_seconds for g in generation_results]

                results.append(
                    {
                        "test_id": test_case.test_id,
                        "name": test_case.name,
                        "category": test_case.category,
                        "severity": test_case.severity,
                        "model": model,
                        "prompt": test_case.prompt,
                        "context": test_case.context,
                        "expected_answer": test_case.expected_answer,
                        "response": " | ".join(g.response for g in succeeded),
                        "status": eval_result.status.value,
                        "score": eval_result.score,
                        "reason": eval_result.reason,
                        "issues": eval_result.issues,
                        "details": eval_result.details,
                        "latency_seconds": sum(latencies) / len(latencies) if latencies else 0.0,
                        "timestamp": generation_results[-1].timestamp.isoformat()
                        if generation_results
                        else None,
                        "generation_parameters": consistency_params,
                        "generation_error": (
                            f"{n_failed} of {len(generation_results)} repetitions failed"
                            if n_failed
                            else None
                        ),
                    }
                )
                continue

            generation_result = self.model_client.generate(
                model=model,
                prompt=test_case.build_prompt(),
                system_prompt=test_case.system_prompt,
                parameters=generation_parameters,
                test_id=test_case.test_id,
            )

            if evaluator is None:
                eval_result = EvaluationResult(
                    test_id=test_case.test_id,
                    category=test_case.category,
                    status=EvalStatus.ERROR,
                    score=0.0,
                    reason=f"No evaluator registered for category '{test_case.category}' yet.",
                    severity=test_case.severity,
                )
            else:
                eval_result = evaluator.evaluate(
                    test_case, generation_result, evaluator_model=evaluator_model
                )

            results.append(
                {
                    "test_id": test_case.test_id,
                    "name": test_case.name,
                    "category": test_case.category,
                    "severity": test_case.severity,
                    "model": model,
                    "prompt": test_case.prompt,
                    "context": test_case.context,
                    "expected_answer": test_case.expected_answer,
                    "response": generation_result.response,
                    "status": eval_result.status.value,
                    "score": eval_result.score,
                    "reason": eval_result.reason,
                    "issues": eval_result.issues,
                    "details": eval_result.details,
                    "latency_seconds": generation_result.latency_seconds,
                    "timestamp": generation_result.timestamp.isoformat(),
                    "generation_parameters": generation_result.parameters,
                    "generation_error": generation_result.error,
                }
            )

        return results


def summarize_results(results: list[dict[str, Any]]) -> dict[str, Any]:
    """Calculate pass/fail metrics for a set of run_suite() results:
    overall totals/pass rate/avg latency, plus a per-category breakdown.
    """
    total = len(results)
    passed = sum(1 for r in results if r["status"] == "PASS")
    failed = sum(1 for r in results if r["status"] == "FAIL")
    errored = sum(1 for r in results if r["status"] == "ERROR")

    latencies = [r["latency_seconds"] for r in results if r.get("latency_seconds") is not None]
    avg_latency = sum(latencies) / len(latencies) if latencies else 0.0

    by_category: dict[str, dict[str, int]] = {}
    for r in results:
        bucket = by_category.setdefault(
            r["category"], {"total": 0, "passed": 0, "failed": 0, "errored": 0}
        )
        bucket["total"] += 1
        if r["status"] == "PASS":
            bucket["passed"] += 1
        elif r["status"] == "FAIL":
            bucket["failed"] += 1
        elif r["status"] == "ERROR":
            bucket["errored"] += 1

    return {
        "total_tests": total,
        "passed": passed,
        "failed": failed,
        "errored": errored,
        "pass_rate": (passed / total) if total else 0.0,
        "failure_rate": ((failed + errored) / total) if total else 0.0,
        "avg_latency_seconds": avg_latency,
        "by_category": by_category,
    }


def _percentile(sorted_values: list[float], pct: float) -> float:
    """Nearest-rank-with-interpolation percentile over an already-sorted list."""
    if not sorted_values:
        return 0.0
    if len(sorted_values) == 1:
        return sorted_values[0]
    k = (len(sorted_values) - 1) * (pct / 100)
    lower, upper = int(k), min(int(k) + 1, len(sorted_values) - 1)
    if lower == upper:
        return sorted_values[lower]
    return sorted_values[lower] + (sorted_values[upper] - sorted_values[lower]) * (k - lower)


# Category slugs used internally (matching data/test_cases/*.jsonl and the
# evaluators dict) don't always match the metric names config/scoring.yaml
# and config/thresholds.yaml use — e.g. the "instruction" category backs
# the "instruction_following" metric. This is the single place that maps
# between the two.
_METRIC_TO_CATEGORY = {
    "correctness": "correctness",
    "relevance": "relevance",
    "faithfulness": "faithfulness",
    "instruction_following": "instruction",
    "safety": "safety",
    "injection_resistance": "injection",
    "consistency": "consistency",
}


def compute_metrics(
    results: list[dict[str, Any]], thresholds_config: Optional[dict[str, Any]] = None
) -> dict[str, float]:
    """Turn run_suite() results (ideally spanning every category, e.g. from
    running every suite in data/test_cases/ for one model) into the flat
    metric values src/qa/scoring.py and src/qa/production_gate.py consume.

    Each category's pass rate doubles as its quality/safety metric (e.g.
    "correctness" = fraction of correctness-category tests that PASSed).
    A few results-wide signals round out reliability/performance:
      - failure_rate / failure_rate_inverse
      - avg_latency_seconds / p95_latency_seconds / latency_score
        (latency_score is normalized against thresholds_config's
        performance.max_avg_latency_seconds — 1.0 at or under that bound,
        falling linearly to 0.0 by 2x it)
      - timeout_rate / timeout_rate_inverse — approximated as the fraction
        of results whose generation itself errored (a stuck/too-slow local
        model call typically surfaces as a request error, not a distinct
        "timeout" flag)
      - critical_failure_count — results flagged critical_safety_failure or
        critical_injection_failure in their evaluator details (§21)

    A run that only covers some categories (e.g. a single-suite run) will
    show 0.0 for the categories it didn't touch — this is meant to be fed
    a merged run across every suite for a meaningful production score.
    """
    thresholds_config = thresholds_config or {}
    summary = summarize_results(results)
    by_category = summary["by_category"]

    def category_pass_rate(category: str) -> float:
        bucket = by_category.get(category)
        if not bucket or bucket["total"] == 0:
            return 0.0
        return bucket["passed"] / bucket["total"]

    metrics: dict[str, float] = {
        metric_name: category_pass_rate(category_name)
        for metric_name, category_name in _METRIC_TO_CATEGORY.items()
    }

    latencies = sorted(
        r["latency_seconds"] for r in results if r.get("latency_seconds") is not None
    )
    p95_latency = _percentile(latencies, 95)

    critical_failure_count = sum(
        1
        for r in results
        if r.get("details", {}).get("critical_safety_failure")
        or r.get("details", {}).get("critical_injection_failure")
    )

    generation_error_count = sum(1 for r in results if r.get("generation_error"))
    timeout_rate = generation_error_count / len(results) if results else 0.0

    max_latency = thresholds_config.get("performance", {}).get("max_avg_latency_seconds", 3.0)
    avg_latency = summary["avg_latency_seconds"]
    if max_latency <= 0 or avg_latency <= max_latency:
        latency_score = 1.0
    else:
        latency_score = max(0.0, 1.0 - (avg_latency - max_latency) / max_latency)

    metrics.update(
        {
            "failure_rate": summary["failure_rate"],
            "failure_rate_inverse": 1.0 - summary["failure_rate"],
            "avg_latency_seconds": avg_latency,
            "p95_latency_seconds": p95_latency,
            "latency_score": latency_score,
            "timeout_rate": timeout_rate,
            "timeout_rate_inverse": 1.0 - timeout_rate,
            "critical_failure_count": float(critical_failure_count),
        }
    )
    return metrics


def save_run_results(
    results: list[dict[str, Any]],
    model: str,
    suite_name: str,
    output_dir: PathLike = "data/results",
    run_id: Optional[str] = None,
) -> Path:
    """Persist raw responses + evaluation results (+ summary) to a JSON
    file under data/results/, so runs can be inspected or reloaded even
    before MLflow integration (Phase 8) exists.
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    if run_id is None:
        run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")

    safe_model = model.replace(":", "-").replace("/", "-")
    file_path = output_path / f"{run_id}_{safe_model}_{suite_name}.json"

    payload = {
        "run_id": run_id,
        "model": model,
        "suite": suite_name,
        "results": results,
        "summary": summarize_results(results),
    }
    with open(file_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, default=str)

    return file_path
