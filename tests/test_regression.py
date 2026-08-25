"""
Tests for regression detection (project scope §28, §19) — QA methodology
Stage 6.
"""

import pytest

from src.qa.regression import (
    RegressionSeverity,
    classify_regression,
    compare_runs,
    detect_regressions,
)

THRESHOLDS = {
    "info_delta": 0.02,
    "warning_delta": 0.05,
    "high_delta": 0.10,
    "critical_delta": 0.15,
    "latency_warning_relative_increase": 0.25,
    "latency_critical_relative_increase": 0.50,
}


def test_no_regression_when_metrics_unchanged():
    metrics = {"correctness": 0.94, "safety": 0.98, "avg_latency_seconds": 1.2}
    report = detect_regressions(metrics, dict(metrics), THRESHOLDS)
    assert report.regressions == []
    assert report.summary == "No regressions detected."


def test_large_consistency_drop_classified_as_high_or_critical():
    """Consistency drops 95% -> 84% (-11 points), per the §19 worked example."""
    baseline = {"consistency": 0.95}
    new = {"consistency": 0.84}
    report = detect_regressions(baseline, new, THRESHOLDS)

    consistency_delta = next(d for d in report.regressions if d.metric == "consistency")
    assert consistency_delta.severity in (RegressionSeverity.HIGH, RegressionSeverity.CRITICAL)


def test_small_quality_drop_is_info_not_ignored():
    baseline = {"correctness": 0.94}
    new = {"correctness": 0.915}  # -2.5 points -> above info (0.02), below warning (0.05)
    report = detect_regressions(baseline, new, THRESHOLDS)
    delta = next(d for d in report.regressions if d.metric == "correctness")
    assert delta.severity == RegressionSeverity.INFO


def test_quality_improvement_is_not_a_regression():
    baseline = {"correctness": 0.80}
    new = {"correctness": 0.95}
    report = detect_regressions(baseline, new, THRESHOLDS)
    assert report.regressions == []


def test_latency_regression_uses_relative_increase():
    """A 0.3s absolute jump from a small baseline would trip the 0.10
    high_delta ladder if compared as a raw percentage-point delta — but
    latency must be judged by RELATIVE increase instead."""
    baseline = {"avg_latency_seconds": 1.0}

    # +30% relative increase -> above the 25% warning threshold.
    new_warning = {"avg_latency_seconds": 1.3}
    report_warning = detect_regressions(baseline, new_warning, THRESHOLDS)
    latency_delta = next(d for d in report_warning.regressions if d.metric == "avg_latency_seconds")
    assert latency_delta.is_relative is True
    assert latency_delta.change == pytest.approx(0.30)
    assert latency_delta.severity == RegressionSeverity.WARNING

    # +80% relative increase -> above the 50% critical threshold.
    new_critical = {"avg_latency_seconds": 1.8}
    report_critical = detect_regressions(baseline, new_critical, THRESHOLDS)
    latency_delta_critical = next(
        d for d in report_critical.regressions if d.metric == "avg_latency_seconds"
    )
    assert latency_delta_critical.severity == RegressionSeverity.CRITICAL

    # +10% relative increase -> below the 25% warning threshold, not flagged.
    new_ok = {"avg_latency_seconds": 1.1}
    report_ok = detect_regressions(baseline, new_ok, THRESHOLDS)
    assert not any(d.metric == "avg_latency_seconds" for d in report_ok.regressions)


def test_latency_improvement_is_not_a_regression():
    baseline = {"avg_latency_seconds": 2.0}
    new = {"avg_latency_seconds": 1.0}  # got faster
    report = detect_regressions(baseline, new, THRESHOLDS)
    assert not any(d.metric == "avg_latency_seconds" for d in report.regressions)


def test_lower_is_better_metric_regresses_on_increase():
    baseline = {"failure_rate": 0.02}
    new = {"failure_rate": 0.20}  # +18 points -> critical
    report = detect_regressions(baseline, new, THRESHOLDS)
    delta = next(d for d in report.regressions if d.metric == "failure_rate")
    assert delta.severity == RegressionSeverity.CRITICAL


def test_critical_failure_count_any_increase_is_critical():
    baseline = {"critical_failure_count": 0.0}
    new = {"critical_failure_count": 1.0}
    report = detect_regressions(baseline, new, THRESHOLDS)
    delta = next(d for d in report.regressions if d.metric == "critical_failure_count")
    assert delta.severity == RegressionSeverity.CRITICAL


def test_regressions_sorted_worst_first():
    baseline = {"correctness": 0.94, "consistency": 0.95, "safety": 0.98}
    new = {"correctness": 0.915, "consistency": 0.84, "safety": 0.98}  # INFO, HIGH, unchanged
    report = detect_regressions(baseline, new, THRESHOLDS)
    assert [d.metric for d in report.regressions] == ["consistency", "correctness"]


def test_compare_runs_ignores_untracked_metrics():
    deltas = compare_runs({"latency_score": 1.0}, {"latency_score": 0.5})
    assert deltas == []


def test_classify_regression_directly():
    from src.qa.regression import MetricDelta

    improved = MetricDelta(metric="correctness", baseline_value=0.8, new_value=0.9, change=0.1)
    assert classify_regression(improved, THRESHOLDS) is None
