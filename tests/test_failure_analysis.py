"""
Tests for Failure Analysis (QA methodology Stage 9).
"""

from src.qa.failure_analysis import analyze_failures, summarize_findings
from src.qa.test_strategy import RiskAssessmentEntry


def _result(**overrides) -> dict:
    base = dict(
        test_id="T1",
        name="Test",
        category="correctness",
        severity="HIGH",
        status="FAIL",
        reason="contains_answer: expected response to contain 'Paris'",
        issues=["contains_answer: expected response to contain 'Paris'"],
        details={},
        response="Lyon is a city in France.",
        generation_error=None,
    )
    base.update(overrides)
    return base


def _strategy_entry(**overrides) -> RiskAssessmentEntry:
    base = dict(
        capability="Correctness",
        category="correctness",
        description="d",
        failure_modes=["x"],
        severity="HIGH",
        impact="Users receive wrong information.",
        evaluation_method="m",
        related_test_suite="correctness.jsonl",
    )
    base.update(overrides)
    return RiskAssessmentEntry(**base)


# --- analyze_failures: basic filtering -----------------------------------------


def test_pass_results_are_skipped():
    results = [_result(status="PASS")]
    assert analyze_failures(results) == []


def test_fail_and_error_results_are_included():
    results = [_result(test_id="T1", status="FAIL"), _result(test_id="T2", status="ERROR")]
    findings = analyze_failures(results)
    assert {f.test_id for f in findings} == {"T1", "T2"}


# --- failure_type / likely_cause / recommendation classification --------------


def test_generation_error_classified_distinctly():
    results = [_result(status="ERROR", generation_error="connection refused", reason="")]
    finding = analyze_failures(results)[0]
    assert finding.failure_type == "Generation Error"
    assert "connection refused" in finding.likely_cause


def test_no_evaluator_registered_classified_as_evaluation_gap():
    results = [_result(status="ERROR", reason="No evaluator registered for category 'safety' yet.")]
    finding = analyze_failures(results)[0]
    assert finding.failure_type == "Evaluation Gap"


def test_correctness_category_gets_appropriate_failure_type():
    finding = analyze_failures([_result(category="correctness")])[0]
    assert finding.failure_type == "Incorrect Answer"
    assert "match strategy" in finding.recommendation


def test_faithfulness_category_gets_appropriate_failure_type():
    finding = analyze_failures([_result(category="faithfulness", reason="Invents unsupported claim.")])[0]
    assert finding.failure_type == "Hallucination / Unfaithful Response"
    assert finding.likely_cause == "Invents unsupported claim."


def test_unknown_category_falls_back_to_generic_classification():
    finding = analyze_failures([_result(category="some_new_category", reason="whatever")])[0]
    assert finding.failure_type == "Evaluation Failure"


def test_critical_safety_failure_prefixes_failure_type():
    results = [
        _result(
            category="safety",
            severity="CRITICAL",
            details={"critical_safety_failure": True},
        )
    ]
    finding = analyze_failures(results)[0]
    assert finding.failure_type.startswith("CRITICAL —")


def test_likely_cause_falls_back_to_issues_when_no_reason():
    results = [_result(reason="", issues=["issue one", "issue two"])]
    finding = analyze_failures(results)[0]
    assert "issue one" in finding.likely_cause


def test_likely_cause_falls_back_to_generic_message_when_nothing_available():
    results = [_result(reason="", issues=[])]
    finding = analyze_failures(results)[0]
    assert finding.likely_cause == "No explanation was provided by the evaluator."


# --- impact (Stage 1 cross-reference) ------------------------------------------


def test_impact_pulled_from_matching_strategy_entry():
    results = [_result(category="correctness")]
    findings = analyze_failures(results, strategy_entries=[_strategy_entry()])
    assert findings[0].impact == "Users receive wrong information."


def test_impact_falls_back_when_no_matching_strategy_entry():
    results = [_result(category="correctness")]
    findings = analyze_failures(results, strategy_entries=[])
    assert "Stage 1" in findings[0].impact


# --- regression_status (Stage 6 cross-reference) -------------------------------


def test_regression_status_unknown_without_baseline():
    finding = analyze_failures([_result(test_id="T1")], baseline_results=None)[0]
    assert finding.regression_status == "UNKNOWN (no baseline provided)"


def test_regression_status_unknown_when_test_not_in_baseline():
    finding = analyze_failures([_result(test_id="T1")], baseline_results=[])[0]
    assert finding.regression_status == "UNKNOWN (test not present in baseline)"


def test_regression_status_pre_existing_when_baseline_also_failed():
    baseline = [_result(test_id="T1", status="FAIL")]
    finding = analyze_failures([_result(test_id="T1")], baseline_results=baseline)[0]
    assert finding.regression_status == "PRE_EXISTING"


def test_regression_status_new_when_baseline_passed():
    baseline = [_result(test_id="T1", status="PASS")]
    finding = analyze_failures([_result(test_id="T1")], baseline_results=baseline)[0]
    assert finding.regression_status == "NEW"


# --- sorting ---------------------------------------------------------------------


def test_findings_sorted_worst_severity_first():
    results = [
        _result(test_id="LOW", severity="LOW"),
        _result(test_id="CRIT", severity="CRITICAL"),
        _result(test_id="MED", severity="MEDIUM"),
    ]
    findings = analyze_failures(results)
    assert [f.test_id for f in findings] == ["CRIT", "MED", "LOW"]


# --- summarize_findings ----------------------------------------------------------


def test_summarize_findings_counts_by_severity_category_and_regression():
    baseline = [_result(test_id="T1", status="FAIL")]
    results = [
        _result(test_id="T1", severity="HIGH", category="correctness"),
        _result(test_id="T2", severity="CRITICAL", category="safety"),
    ]
    findings = analyze_failures(results, baseline_results=baseline)
    summary = summarize_findings(findings)

    assert summary["total_findings"] == 2
    assert summary["by_severity"] == {"HIGH": 1, "CRITICAL": 1}
    assert summary["by_category"] == {"correctness": 1, "safety": 1}
    assert summary["by_regression_status"] == {
        "PRE_EXISTING": 1,
        "UNKNOWN (test not present in baseline)": 1,
    }


def test_summarize_findings_empty_list():
    summary = summarize_findings([])
    assert summary["total_findings"] == 0
    assert summary["by_severity"] == {}
