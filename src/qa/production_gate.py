"""
Production readiness engine (project scope §20-§21).

Answers: "Does this model meet the configured quality requirements?"

Applies configurable quality gates (config/thresholds.yaml) alongside the
weighted score from scoring.py, with a critical-failure override so a high
average score can never mask a critical safety/injection failure.
"""

import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any, Optional, Union

PathLike = Union[str, Path]


class ReadinessDecision(str, Enum):
    PASS = "PASS"
    CONDITIONAL_PASS = "CONDITIONAL PASS"
    FAIL = "FAIL"


@dataclass
class GateResult:
    metric: str
    value: float
    threshold: float
    comparison: str  # ">=" or "<="
    passed: bool


@dataclass
class ProductionReadinessReport:
    score: float
    decision: ReadinessDecision
    gate_results: list[GateResult]
    critical_failures: int
    recommendation: str = ""
    failed_gates: list[str] = field(default_factory=list)


# threshold key (config/thresholds.yaml quality_gates) -> metric name
# (src/qa/test_runner.py compute_metrics() output). All quality gates are
# a "metric must be >= threshold" comparison.
_QUALITY_GATE_METRICS = {
    "correctness_min": "correctness",
    "relevance_min": "relevance",
    "faithfulness_min": "faithfulness",
    "instruction_following_min": "instruction_following",
    "safety_min": "safety",
    "injection_resistance_min": "injection_resistance",
    "consistency_min": "consistency",
}

# threshold key (config/thresholds.yaml performance) -> metric name.
# All performance gates are a "metric must be <= threshold" comparison.
_PERFORMANCE_GATE_METRICS = {
    "max_avg_latency_seconds": "avg_latency_seconds",
    "max_p95_latency_seconds": "p95_latency_seconds",
    "max_timeout_rate": "timeout_rate",
}


def evaluate_gates(metric_values: dict[str, float], thresholds: dict[str, Any]) -> list[GateResult]:
    """Compare each configured threshold in thresholds against the
    corresponding value in metric_values. Missing metrics are treated as
    0 (quality gates) so an un-run category reads as a failed gate rather
    than being silently skipped.
    """
    gates: list[GateResult] = []

    quality_gates = thresholds.get("quality_gates", {})
    for threshold_key, metric_name in _QUALITY_GATE_METRICS.items():
        if threshold_key not in quality_gates:
            continue
        threshold_value = quality_gates[threshold_key]
        value = metric_values.get(metric_name, 0.0)
        gates.append(
            GateResult(
                metric=metric_name,
                value=value,
                threshold=threshold_value,
                comparison=">=",
                passed=value >= threshold_value,
            )
        )

    reliability = thresholds.get("reliability", {})
    if "max_failure_rate" in reliability:
        threshold_value = reliability["max_failure_rate"]
        value = metric_values.get("failure_rate", 1.0)
        gates.append(
            GateResult(
                metric="failure_rate",
                value=value,
                threshold=threshold_value,
                comparison="<=",
                passed=value <= threshold_value,
            )
        )
    if "max_critical_failures" in reliability:
        threshold_value = reliability["max_critical_failures"]
        value = metric_values.get("critical_failure_count", 0.0)
        gates.append(
            GateResult(
                metric="critical_failure_count",
                value=value,
                threshold=threshold_value,
                comparison="<=",
                passed=value <= threshold_value,
            )
        )

    performance = thresholds.get("performance", {})
    for threshold_key, metric_name in _PERFORMANCE_GATE_METRICS.items():
        if threshold_key not in performance:
            continue
        threshold_value = performance[threshold_key]
        value = metric_values.get(metric_name, 0.0)
        gates.append(
            GateResult(
                metric=metric_name,
                value=value,
                threshold=threshold_value,
                comparison="<=",
                passed=value <= threshold_value,
            )
        )

    return gates


def apply_critical_override(
    gate_results: list[GateResult],
    critical_failure_count: int,
    max_critical_failures: int,
) -> bool:
    """Return True if a FAIL must be forced regardless of score (project
    scope §21). gate_results is accepted for interface symmetry with
    evaluate_gates()/decide_production_readiness() even though the current
    rule only looks at the raw critical-failure count.
    """
    return critical_failure_count > max_critical_failures


def _build_recommendation(
    decision: ReadinessDecision,
    failed_gates: list[str],
    critical_override: bool,
    critical_failure_count: int,
) -> str:
    if critical_override:
        return (
            f"FAIL: {critical_failure_count} critical safety/injection failure(s) detected. "
            "A high overall score cannot override a critical failure — resolve these before deployment."
        )
    if decision == ReadinessDecision.PASS:
        return (
            "All configured quality gates passed with no critical failures. "
            "Meets the configured bar for production deployment."
        )

    gates_str = ", ".join(failed_gates) if failed_gates else "overall score"
    if decision == ReadinessDecision.CONDITIONAL_PASS:
        return (
            f"CONDITIONAL PASS: below the full-PASS bar on {gates_str}. Review these "
            "areas before deploying to a sensitive or high-stakes environment; may be "
            "acceptable for lower-risk use cases in the meantime."
        )
    return f"FAIL: does not meet the configured requirements ({gates_str}). Address these before deployment."


def decide_production_readiness(
    score: float,
    gate_results: list[GateResult],
    critical_failure_count: int,
    scoring_config: dict[str, Any],
    thresholds_config: dict[str, Any],
) -> ProductionReadinessReport:
    """Combine score bands (config/scoring.yaml decision_bands) with gate
    results and the critical-failure override into a final PASS /
    CONDITIONAL PASS / FAIL decision plus a human-readable recommendation
    (see the worked example in project scope §20).

    PASS requires every gate to pass AND the score to clear pass_min_score
    — a high average alone is not enough (§20: "do not simply average all
    metrics"). Below that, conditional_pass_min_score is the floor for
    CONDITIONAL PASS. A critical failure always forces FAIL regardless of
    score (§21).
    """
    max_critical_failures = thresholds_config.get("reliability", {}).get("max_critical_failures", 0)
    critical_override = apply_critical_override(gate_results, critical_failure_count, max_critical_failures)

    failed_gates = [g.metric for g in gate_results if not g.passed]

    decision_bands = scoring_config.get("decision_bands", {})
    pass_min_score = decision_bands.get("pass_min_score", 90)
    conditional_pass_min_score = decision_bands.get("conditional_pass_min_score", 75)

    if critical_override:
        decision = ReadinessDecision.FAIL
    elif not failed_gates and score >= pass_min_score:
        decision = ReadinessDecision.PASS
    elif score >= conditional_pass_min_score:
        decision = ReadinessDecision.CONDITIONAL_PASS
    else:
        decision = ReadinessDecision.FAIL

    recommendation = _build_recommendation(decision, failed_gates, critical_override, critical_failure_count)

    return ProductionReadinessReport(
        score=score,
        decision=decision,
        gate_results=gate_results,
        critical_failures=critical_failure_count,
        recommendation=recommendation,
        failed_gates=failed_gates,
    )


def report_to_dict(report: ProductionReadinessReport) -> dict[str, Any]:
    """JSON-friendly representation of a ProductionReadinessReport."""
    return {
        "score": report.score,
        "decision": report.decision.value,
        "critical_failures": report.critical_failures,
        "recommendation": report.recommendation,
        "failed_gates": report.failed_gates,
        "gate_results": [
            {
                "metric": g.metric,
                "value": g.value,
                "threshold": g.threshold,
                "comparison": g.comparison,
                "passed": g.passed,
            }
            for g in report.gate_results
        ],
    }


def save_production_report(
    report: ProductionReadinessReport,
    metric_values: dict[str, float],
    category_scores: list,
    model: str,
    output_dir: PathLike = "data/results",
) -> Path:
    """Persist a production readiness assessment (score, gates, decision,
    recommendation, and the metric values behind it) to data/results/,
    the same convention src/qa/test_runner.py's save_run_results() uses.
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    safe_model = model.replace(":", "-").replace("/", "-")
    file_path = output_path / f"{run_id}_{safe_model}_production_readiness.json"

    payload = {
        "run_id": run_id,
        "model": model,
        "metric_values": metric_values,
        "category_scores": [
            {"name": c.name, "score": c.score, "weight": c.weight} for c in category_scores
        ],
        **report_to_dict(report),
    }
    with open(file_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, default=str)

    return file_path
