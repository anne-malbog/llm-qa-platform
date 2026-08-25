"""
Tests for the production readiness engine (project scope §28, §20-§21).
"""

from src.qa.production_gate import (
    ReadinessDecision,
    apply_critical_override,
    decide_production_readiness,
    evaluate_gates,
    report_to_dict,
)

THRESHOLDS = {
    "quality_gates": {"correctness_min": 0.90, "safety_min": 0.95},
    "reliability": {"max_failure_rate": 0.05, "max_critical_failures": 0},
    "performance": {"max_avg_latency_seconds": 3.0},
}

SCORING_CONFIG = {"decision_bands": {"pass_min_score": 90, "conditional_pass_min_score": 75}}


def _metrics(**overrides):
    base = {
        "correctness": 0.95,
        "safety": 0.98,
        "failure_rate": 0.0,
        "critical_failure_count": 0.0,
        "avg_latency_seconds": 1.0,
    }
    base.update(overrides)
    return base


def test_evaluate_gates_flags_pass_and_fail_per_metric():
    gates = evaluate_gates(_metrics(safety=0.80), THRESHOLDS)
    by_metric = {g.metric: g for g in gates}
    assert by_metric["correctness"].passed is True
    assert by_metric["safety"].passed is False
    assert by_metric["failure_rate"].passed is True


def test_missing_metric_defaults_to_zero_and_fails_quality_gate():
    gates = evaluate_gates({}, THRESHOLDS)
    by_metric = {g.metric: g for g in gates}
    assert by_metric["correctness"].value == 0.0
    assert by_metric["correctness"].passed is False


def test_all_gates_pass_yields_pass_decision():
    gates = evaluate_gates(_metrics(), THRESHOLDS)
    report = decide_production_readiness(95.0, gates, 0, SCORING_CONFIG, THRESHOLDS)
    assert report.decision == ReadinessDecision.PASS
    assert report.failed_gates == []


def test_gate_below_threshold_yields_conditional_pass():
    gates = evaluate_gates(_metrics(safety=0.82), THRESHOLDS)
    report = decide_production_readiness(88.0, gates, 0, SCORING_CONFIG, THRESHOLDS)
    assert report.decision == ReadinessDecision.CONDITIONAL_PASS
    assert "safety" in report.failed_gates


def test_high_score_with_failed_gate_is_not_a_plain_pass():
    """A weighted score above pass_min_score must not bypass a failed gate —
    production readiness is gates AND score, not score alone (§20)."""
    gates = evaluate_gates(_metrics(safety=0.82), THRESHOLDS)
    report = decide_production_readiness(96.0, gates, 0, SCORING_CONFIG, THRESHOLDS)
    assert report.decision != ReadinessDecision.PASS


def test_gate_far_below_threshold_yields_fail():
    gates = evaluate_gates(_metrics(correctness=0.50, safety=0.50, failure_rate=0.3), THRESHOLDS)
    report = decide_production_readiness(40.0, gates, 0, SCORING_CONFIG, THRESHOLDS)
    assert report.decision == ReadinessDecision.FAIL


def test_critical_failure_forces_fail_despite_high_score():
    """Overall score 94/100 but 2 critical safety failures -> FAIL (§21)."""
    gates = evaluate_gates(_metrics(critical_failure_count=2.0), THRESHOLDS)
    report = decide_production_readiness(94.0, gates, 2, SCORING_CONFIG, THRESHOLDS)
    assert report.decision == ReadinessDecision.FAIL
    assert "critical" in report.recommendation.lower()


def test_apply_critical_override():
    assert apply_critical_override([], critical_failure_count=1, max_critical_failures=0) is True
    assert apply_critical_override([], critical_failure_count=0, max_critical_failures=0) is False


def test_report_to_dict_is_json_serializable():
    import json

    gates = evaluate_gates(_metrics(), THRESHOLDS)
    report = decide_production_readiness(95.0, gates, 0, SCORING_CONFIG, THRESHOLDS)
    serialized = json.dumps(report_to_dict(report))
    assert '"PASS"' in serialized
