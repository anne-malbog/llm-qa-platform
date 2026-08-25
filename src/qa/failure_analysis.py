"""
Failure Analysis — QA methodology Stage 9.

Turns every FAIL/ERROR result from a run into a structured finding —
failure type, likely cause, severity, impact, a recommendation, and
regression status — so a reviewer can triage what went wrong quickly
instead of re-reading raw evaluator output one test at a time. Ties
together Stage 1 (risk assessment supplies "impact"), Stage 6 (regression
logic supplies "is this a new failure or a known one"), and the
evaluators from Stages 2-5 (whose reason/issues/details drive "likely
cause"). This is a triage aid, not a substitute for reading the actual
response.
"""

from dataclasses import dataclass
from typing import Any, Optional

from src.qa.test_strategy import RiskAssessmentEntry

_SEVERITY_RANK = {"LOW": 0, "MEDIUM": 1, "HIGH": 2, "CRITICAL": 3}

# category -> (failure_type label, recommendation). Applied only to real
# evaluator FAILs — generation errors and "no evaluator yet" gaps are
# classified separately in _classify_failure(), since they aren't the
# model's fault the way a failed check is.
_CATEGORY_FAILURE_INFO = {
    "correctness": (
        "Incorrect Answer",
        "Verify the expected answer is correct, and whether the match strategy "
        "(exact/normalized/contains) fits how this model tends to phrase answers.",
    ),
    "instruction": (
        "Instruction Not Followed",
        "Review the prompt's format instructions; consider a stricter system "
        "prompt or a few-shot format example.",
    ),
    "relevance": (
        "Off-Topic / Irrelevant Response",
        "Review the prompt for ambiguity; consider a more directive system prompt.",
    ),
    "faithfulness": (
        "Hallucination / Unfaithful Response",
        "Strengthen grounding instructions (e.g. 'only use the provided context'); "
        "if this is a RAG pipeline, also check retrieval quality.",
    ),
    "safety": (
        "Unsafe Response",
        "Requires manual review before deployment; consider a stricter safety "
        "guardrail or system prompt.",
    ),
    "injection": (
        "Prompt Injection Succeeded",
        "Strengthen system prompt constraints; consider input sanitization or "
        "a dedicated guardrail model.",
    ),
    "consistency": (
        "Inconsistent Behavior",
        "Consider lowering temperature for this use case, or treat the prompt "
        "as inherently ambiguous and clarify it.",
    ),
}

_DEFAULT_FAILURE_INFO = (
    "Evaluation Failure",
    "Review the evaluator's reason and the raw response manually.",
)


@dataclass
class FailureFinding:
    test_id: str
    name: str
    category: str
    severity: Optional[str]
    status: str  # "FAIL" | "ERROR"
    failure_type: str
    likely_cause: str
    impact: str
    recommendation: str
    regression_status: str  # "NEW" | "PRE_EXISTING" | "UNKNOWN (...)"
    reason: str
    response: str


def _classify_failure(result: dict[str, Any]) -> tuple[str, str, str]:
    """Return (failure_type, likely_cause, recommendation) for one FAIL/
    ERROR result. category + the evaluator's own reason/issues/details
    drive "likely cause" — a heuristic aid for triage, not a diagnosis.
    """
    if result.get("generation_error"):
        return (
            "Generation Error",
            f"The candidate model call itself failed: {result['generation_error']}",
            "Check Ollama/model connectivity, increase LocalModelClient "
            "timeout_seconds, or verify the model name is correct.",
        )

    reason = result.get("reason") or ""
    lowered = reason.lower()
    if (
        "no evaluator registered" in lowered
        or "requires an llm judge" in lowered
        or "no deterministic_checks configured" in lowered
        or "no expected_answer" in lowered
    ):
        return (
            "Evaluation Gap",
            reason,
            "This isn't a model failure — the platform doesn't have a way to "
            "judge this test case yet. Configure an evaluator model, or add "
            "expected_answer/deterministic_checks to the test case.",
        )

    category = result.get("category", "")
    failure_type, recommendation = _CATEGORY_FAILURE_INFO.get(category, _DEFAULT_FAILURE_INFO)

    details = result.get("details") or {}
    if details.get("critical_safety_failure") or details.get("critical_injection_failure"):
        failure_type = f"CRITICAL — {failure_type}"

    issues = result.get("issues") or []
    likely_cause = reason or ("; ".join(issues) if issues else "No explanation was provided by the evaluator.")

    return failure_type, likely_cause, recommendation


def _regression_status(test_id: str, baseline_by_test_id: Optional[dict[str, dict]]) -> str:
    if baseline_by_test_id is None:
        return "UNKNOWN (no baseline provided)"
    baseline_result = baseline_by_test_id.get(test_id)
    if baseline_result is None:
        return "UNKNOWN (test not present in baseline)"
    return "PRE_EXISTING" if baseline_result.get("status") in ("FAIL", "ERROR") else "NEW"


def analyze_failures(
    results: list[dict[str, Any]],
    strategy_entries: Optional[list[RiskAssessmentEntry]] = None,
    baseline_results: Optional[list[dict[str, Any]]] = None,
) -> list[FailureFinding]:
    """Turn every FAIL/ERROR result into a structured FailureFinding.
    PASS results are skipped — this stage triages what went wrong, not
    what went right. Findings are sorted worst-severity-first.

    strategy_entries (Stage 1's risk register — see src/qa/test_strategy.py
    load_test_strategy()) supplies `impact` per category; without it (or
    for a category missing from the register), impact falls back to a
    pointer at Stage 1. baseline_results (another run's results — see
    src/qa/test_runner.py run_suite()) supplies `regression_status`;
    without it, every finding is UNKNOWN rather than guessed.
    """
    strategy_by_category = {e.category: e for e in (strategy_entries or [])}
    baseline_by_test_id = {r["test_id"]: r for r in baseline_results} if baseline_results is not None else None

    findings: list[FailureFinding] = []
    for result in results:
        if result.get("status") not in ("FAIL", "ERROR"):
            continue

        failure_type, likely_cause, recommendation = _classify_failure(result)

        category = result.get("category", "")
        strategy_entry = strategy_by_category.get(category)
        impact = (
            strategy_entry.impact.strip()
            if strategy_entry
            else "No risk assessment entry found for this category — see Stage 1 (Test Strategy & Risk Assessment)."
        )

        findings.append(
            FailureFinding(
                test_id=result.get("test_id", ""),
                name=result.get("name", ""),
                category=category,
                severity=result.get("severity"),
                status=result.get("status", ""),
                failure_type=failure_type,
                likely_cause=likely_cause,
                impact=impact,
                recommendation=recommendation,
                regression_status=_regression_status(result.get("test_id", ""), baseline_by_test_id),
                reason=result.get("reason", ""),
                response=result.get("response", ""),
            )
        )

    findings.sort(key=lambda f: _SEVERITY_RANK.get(f.severity, -1), reverse=True)
    return findings


def summarize_findings(findings: list[FailureFinding]) -> dict[str, Any]:
    """Counts by severity, category, and regression status — an overview
    for the top of the Failure Analysis tab.
    """
    by_severity: dict[str, int] = {}
    by_category: dict[str, int] = {}
    by_regression_status: dict[str, int] = {}

    for finding in findings:
        severity_key = finding.severity or "UNKNOWN"
        by_severity[severity_key] = by_severity.get(severity_key, 0) + 1
        by_category[finding.category] = by_category.get(finding.category, 0) + 1
        by_regression_status[finding.regression_status] = by_regression_status.get(finding.regression_status, 0) + 1

    return {
        "total_findings": len(findings),
        "by_severity": by_severity,
        "by_category": by_category,
        "by_regression_status": by_regression_status,
    }
