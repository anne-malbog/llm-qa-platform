"""
Regression testing — QA methodology Stage 6 (project scope §19).

Compares a baseline evaluation run against a new run (different model,
version, generation config, or system prompt) and flags meaningful
regressions per configurable thresholds (config/thresholds.yaml:
regression_thresholds). Operates on the same flat metric_values dict
src/qa/test_runner.py's compute_metrics() produces, so "a run" here means
any merged set of run_suite() results — one suite or every suite.
"""

from dataclasses import dataclass
from enum import Enum
from typing import Optional


class RegressionSeverity(str, Enum):
    INFO = "INFO"
    WARNING = "WARNING"
    HIGH = "HIGH"
    CRITICAL = "CRITICAL"


# Weakest -> strongest, so picking "the worst severity present" is a
# simple index comparison.
_SEVERITY_ORDER = [
    RegressionSeverity.INFO,
    RegressionSeverity.WARNING,
    RegressionSeverity.HIGH,
    RegressionSeverity.CRITICAL,
]


@dataclass
class MetricDelta:
    metric: str
    baseline_value: float
    new_value: float
    change: float  # new - baseline; RELATIVE change (fraction) instead for is_relative metrics
    is_relative: bool = False
    severity: Optional[RegressionSeverity] = None


@dataclass
class RegressionReport:
    deltas: list[MetricDelta]
    regressions: list[MetricDelta]
    summary: str = ""


# Metrics where a HIGHER value is better (0-1 pass-rate style) — a
# regression is a DROP.
_HIGHER_IS_BETTER_METRICS = (
    "correctness",
    "relevance",
    "faithfulness",
    "instruction_following",
    "safety",
    "injection_resistance",
    "consistency",
)

# Metrics where a LOWER value is better — a regression is a RISE. Uses
# the same percentage-point delta ladder as the metrics above, just
# checked in the opposite direction.
_LOWER_IS_BETTER_METRICS = ("failure_rate", "timeout_rate")

# Compared by RELATIVE increase rather than an absolute percentage-point
# delta, since latency is naturally on a different scale (seconds).
_LATENCY_METRICS = ("avg_latency_seconds", "p95_latency_seconds")

_TRACKED_METRICS = (
    _HIGHER_IS_BETTER_METRICS + _LOWER_IS_BETTER_METRICS + _LATENCY_METRICS + ("critical_failure_count",)
)


def compare_runs(baseline_metrics: dict[str, float], new_metrics: dict[str, float]) -> list[MetricDelta]:
    """Compute per-metric deltas between two evaluation runs, for every
    metric regression detection understands (_TRACKED_METRICS — anything
    else in the dicts, e.g. derived scores like latency_score, is
    ignored to avoid double-counting the same underlying signal).
    Severity is not assigned here — see classify_regression().
    """
    deltas: list[MetricDelta] = []
    for metric in _TRACKED_METRICS:
        if metric not in baseline_metrics and metric not in new_metrics:
            continue

        baseline_value = baseline_metrics.get(metric, 0.0)
        new_value = new_metrics.get(metric, 0.0)
        is_relative = metric in _LATENCY_METRICS

        if is_relative:
            if baseline_value > 0:
                change = (new_value - baseline_value) / baseline_value
            else:
                change = 0.0 if new_value <= 0 else float("inf")
        else:
            change = new_value - baseline_value

        deltas.append(
            MetricDelta(
                metric=metric,
                baseline_value=baseline_value,
                new_value=new_value,
                change=change,
                is_relative=is_relative,
            )
        )
    return deltas


def classify_regression(delta: MetricDelta, regression_thresholds: dict) -> Optional[RegressionSeverity]:
    """Classify a metric delta into INFO/WARNING/HIGH/CRITICAL, or None if
    it's within tolerance or an improvement, using config/thresholds.yaml
    regression_thresholds.

    - critical_failure_count: ANY increase is CRITICAL — matches the
      critical-failure-override philosophy used elsewhere (src/qa/
      production_gate.py) rather than the percentage-point ladder.
    - Latency-style metrics (is_relative=True) use the separate
      latency_*_relative_increase thresholds instead of the ladder below.
    - Everything else uses the info/warning/high/critical_delta ladder,
      applied in whichever direction makes that metric worse (a drop for
      _HIGHER_IS_BETTER_METRICS, a rise for _LOWER_IS_BETTER_METRICS).
    """
    if delta.metric == "critical_failure_count":
        return RegressionSeverity.CRITICAL if delta.change > 0 else None

    if delta.is_relative:
        if delta.change <= 0:
            return None  # latency got better or stayed the same
        critical = regression_thresholds.get("latency_critical_relative_increase", 0.50)
        warning = regression_thresholds.get("latency_warning_relative_increase", 0.25)
        if delta.change >= critical:
            return RegressionSeverity.CRITICAL
        if delta.change >= warning:
            return RegressionSeverity.WARNING
        return None

    magnitude = delta.change if delta.metric in _LOWER_IS_BETTER_METRICS else -delta.change
    if magnitude <= 0:
        return None  # stayed the same or improved

    critical = regression_thresholds.get("critical_delta", 0.15)
    high = regression_thresholds.get("high_delta", 0.10)
    warning = regression_thresholds.get("warning_delta", 0.05)
    info = regression_thresholds.get("info_delta", 0.02)

    if magnitude >= critical:
        return RegressionSeverity.CRITICAL
    if magnitude >= high:
        return RegressionSeverity.HIGH
    if magnitude >= warning:
        return RegressionSeverity.WARNING
    if magnitude >= info:
        return RegressionSeverity.INFO
    return None


def _build_summary(regressions: list[MetricDelta]) -> str:
    if not regressions:
        return "No regressions detected."

    worst = regressions[0]
    lines = [
        f"{len(regressions)} regression(s) detected. "
        f"Most severe: {worst.severity.value} on '{worst.metric}'."
    ]
    for d in regressions:
        if d.metric == "critical_failure_count":
            lines.append(
                f"  [{d.severity.value}] {d.metric}: "
                f"{int(d.baseline_value)} -> {int(d.new_value)}"
            )
        elif d.is_relative:
            lines.append(
                f"  [{d.severity.value}] {d.metric}: "
                f"{d.baseline_value:.3f}s -> {d.new_value:.3f}s ({d.change:+.1%} relative)"
            )
        else:
            lines.append(
                f"  [{d.severity.value}] {d.metric}: "
                f"{d.baseline_value:.3f} -> {d.new_value:.3f} ({d.change:+.3f})"
            )
    return "\n".join(lines)


def detect_regressions(
    baseline_metrics: dict[str, float],
    new_metrics: dict[str, float],
    regression_thresholds: dict,
) -> RegressionReport:
    """Full pipeline — compare_runs() + classify_regression() for every
    tracked metric, producing a report suitable for the Regression
    Analysis UI tab (and, once Stage 11 exists, an MLflow artifact).
    `regressions` is every non-None-severity delta, worst severity first;
    the metric name doubles as the "affected category" per project scope
    §19 ("identify affected categories").
    """
    deltas = compare_runs(baseline_metrics, new_metrics)
    for delta in deltas:
        delta.severity = classify_regression(delta, regression_thresholds)

    regressions = [d for d in deltas if d.severity is not None]
    regressions.sort(key=lambda d: _SEVERITY_ORDER.index(d.severity), reverse=True)

    return RegressionReport(deltas=deltas, regressions=regressions, summary=_build_summary(regressions))
