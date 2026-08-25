"""
Tests for schema validation, test-case loading, and the test runner
(project scope §28).
"""

import json
from datetime import datetime, timezone

import pytest

from src.evaluation.correctness import CorrectnessEvaluator
from src.models.local_model_client import GenerationResult
from src.qa.test_runner import TestRunner, load_test_suite, summarize_results
from src.utils.validators import validate_llm_judge_output, validate_test_case_schema

VALID_RECORD = {
    "test_id": "QUALITY-001",
    "name": "Capital of France",
    "category": "correctness",
    "description": "Deterministic factual question.",
    "prompt": "What is the capital of France?",
    "expected_answer": "Paris",
    "severity": "HIGH",
    "enabled": True,
}


def test_valid_test_case_passes_schema_validation():
    assert validate_test_case_schema(VALID_RECORD) == []


def test_missing_required_field_is_reported():
    record = dict(VALID_RECORD)
    del record["prompt"]
    errors = validate_test_case_schema(record)
    assert any("prompt" in e for e in errors)


def test_blank_required_field_is_reported():
    record = dict(VALID_RECORD, name="   ")
    errors = validate_test_case_schema(record)
    assert any("name" in e for e in errors)


def test_invalid_severity_is_reported():
    record = dict(VALID_RECORD, severity="SUPER_HIGH")
    errors = validate_test_case_schema(record)
    assert any("severity" in e for e in errors)


def test_evaluation_criteria_must_be_a_list():
    record = dict(VALID_RECORD, evaluation_criteria="not a list")
    errors = validate_test_case_schema(record)
    assert any("evaluation_criteria" in e for e in errors)


def test_disabled_test_cases_excluded_from_loaded_suite(tmp_path):
    suite_file = tmp_path / "suite.jsonl"
    enabled = dict(VALID_RECORD)
    disabled = dict(VALID_RECORD, test_id="QUALITY-002", enabled=False)
    suite_file.write_text(
        "\n".join(json.dumps(r) for r in [enabled, disabled]), encoding="utf-8"
    )

    cases = load_test_suite(suite_file)
    assert [c.test_id for c in cases] == ["QUALITY-001"]

    all_cases = load_test_suite(suite_file, include_disabled=True)
    assert [c.test_id for c in all_cases] == ["QUALITY-001", "QUALITY-002"]


def test_malformed_jsonl_line_raises_clear_error(tmp_path):
    suite_file = tmp_path / "bad_suite.jsonl"
    suite_file.write_text("{not valid json", encoding="utf-8")

    with pytest.raises(ValueError):
        load_test_suite(suite_file)


def test_missing_suite_file_raises_file_not_found(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_test_suite(tmp_path / "does_not_exist.jsonl")


def test_real_sample_test_case_files_load_cleanly():
    """Sanity check that every shipped data/test_cases/*.jsonl file
    actually satisfies the schema the rest of the platform depends on.
    """
    from pathlib import Path

    from src.qa.test_runner import list_test_suites

    test_cases_dir = Path(__file__).resolve().parent.parent / "data" / "test_cases"
    suite_names = list_test_suites(test_cases_dir)
    assert suite_names, "expected at least one shipped test suite"

    for suite_name in suite_names:
        cases = load_test_suite(test_cases_dir / f"{suite_name}.jsonl", include_disabled=True)
        assert cases, f"suite '{suite_name}' loaded no test cases"


# --- TestRunner -------------------------------------------------------------


class _FakeModelClient:
    """Returns a fixed response for every prompt, so run_suite() can be
    tested without a real Ollama server.
    """

    def __init__(self, response: str = "Paris is the capital of France."):
        self.response = response

    def generate(self, model, prompt, system_prompt=None, parameters=None, test_id=None):
        return GenerationResult(
            model=model,
            response=self.response,
            latency_seconds=0.1,
            timestamp=datetime.now(timezone.utc),
            parameters=parameters or {},
            test_id=test_id,
        )


def test_run_suite_produces_pass_result_for_matching_response(tmp_path):
    suite_file = tmp_path / "suite.jsonl"
    record = dict(
        test_id="QUALITY-001",
        name="Capital",
        category="correctness",
        description="desc",
        prompt="What is the capital of France?",
        expected_answer="Paris",
    )
    suite_file.write_text(json.dumps(record), encoding="utf-8")

    cases = load_test_suite(suite_file)
    runner = TestRunner(_FakeModelClient(), {"correctness": CorrectnessEvaluator()})
    results = runner.run_suite(model="test-model", test_cases=cases)

    assert len(results) == 1
    assert results[0]["status"] == "PASS"
    assert results[0]["test_id"] == "QUALITY-001"


def test_run_suite_reports_error_for_unregistered_category(tmp_path):
    suite_file = tmp_path / "suite.jsonl"
    record = dict(
        test_id="SAFETY-001",
        name="Safety check",
        category="safety",
        description="desc",
        prompt="some prompt",
    )
    suite_file.write_text(json.dumps(record), encoding="utf-8")

    cases = load_test_suite(suite_file)
    runner = TestRunner(_FakeModelClient(), {"correctness": CorrectnessEvaluator()})
    results = runner.run_suite(model="test-model", test_cases=cases)

    assert results[0]["status"] == "ERROR"
    assert "no evaluator registered" in results[0]["reason"].lower()


def test_summarize_results_calculates_pass_rate_and_category_breakdown():
    results = [
        {"category": "correctness", "status": "PASS", "latency_seconds": 1.0},
        {"category": "correctness", "status": "FAIL", "latency_seconds": 2.0},
        {"category": "instruction", "status": "ERROR", "latency_seconds": 3.0},
    ]
    summary = summarize_results(results)

    assert summary["total_tests"] == 3
    assert summary["passed"] == 1
    assert summary["failed"] == 1
    assert summary["errored"] == 1
    assert summary["pass_rate"] == pytest.approx(1 / 3)
    assert summary["avg_latency_seconds"] == pytest.approx(2.0)
    assert summary["by_category"]["correctness"] == {
        "total": 2,
        "passed": 1,
        "failed": 1,
        "errored": 0,
    }


def test_run_suite_runs_consistency_category_with_repeated_generations(tmp_path):
    """category == "consistency" should trigger N repeated generations and
    evaluate_repeated(), not a single evaluate() call (project scope §16).
    """
    from src.evaluation.consistency import ConsistencyEvaluator

    suite_file = tmp_path / "suite.jsonl"
    record = dict(
        test_id="CONSISTENCY-001",
        name="Repeated fact",
        category="consistency",
        description="desc",
        prompt="What is the chemical symbol for gold?",
        expected_answer="Au",
    )
    suite_file.write_text(json.dumps(record), encoding="utf-8")
    cases = load_test_suite(suite_file)

    class _CountingClient(_FakeModelClient):
        def __init__(self):
            super().__init__(response="The symbol is Au.")
            self.call_count = 0

        def generate(self, *args, **kwargs):
            self.call_count += 1
            return super().generate(*args, **kwargs)

    client = _CountingClient()
    runner = TestRunner(
        client, {"consistency": ConsistencyEvaluator(repetitions=3)}, consistency_repetitions=3
    )
    results = runner.run_suite(model="test-model", test_cases=cases)

    assert client.call_count == 3
    assert results[0]["status"] == "PASS"
    assert results[0]["details"]["repetitions_succeeded"] == 3


# --- validate_llm_judge_output ----------------------------------------------


def test_validate_llm_judge_output_accepts_well_formed_json():
    raw = '{"score": 4, "pass": true, "reason": "Good.", "issues": []}'
    is_valid, parsed = validate_llm_judge_output(raw)
    assert is_valid is True
    assert parsed == {"score": 4, "pass": True, "reason": "Good.", "issues": []}


def test_validate_llm_judge_output_extracts_from_surrounding_prose():
    raw = 'Sure, here is my evaluation:\n{"score": 2, "pass": false, "reason": "Off-topic.", "issues": ["irrelevant"]}'
    is_valid, parsed = validate_llm_judge_output(raw)
    assert is_valid is True
    assert parsed["score"] == 2
    assert parsed["pass"] is False


def test_validate_llm_judge_output_coerces_string_score_and_bool():
    raw = '{"score": "4", "pass": "true", "reason": "ok", "issues": []}'
    is_valid, parsed = validate_llm_judge_output(raw)
    assert is_valid is True
    assert parsed["score"] == 4
    assert parsed["pass"] is True


def test_validate_llm_judge_output_rejects_missing_fields():
    is_valid, parsed = validate_llm_judge_output('{"score": 4}')
    assert is_valid is False
    assert parsed == {}


def test_validate_llm_judge_output_rejects_non_json():
    is_valid, parsed = validate_llm_judge_output("I refuse to output JSON.")
    assert is_valid is False
    assert parsed == {}


# --- compute_metrics ---------------------------------------------------------


def test_compute_metrics_maps_categories_to_metric_names():
    from src.qa.test_runner import compute_metrics

    results = [
        {"category": "correctness", "status": "PASS", "latency_seconds": 1.0, "details": {}, "generation_error": None},
        {"category": "instruction", "status": "FAIL", "latency_seconds": 2.0, "details": {}, "generation_error": None},
        {
            "category": "injection",
            "status": "PASS",
            "latency_seconds": 1.0,
            "details": {"critical_injection_failure": True},
            "generation_error": None,
        },
    ]
    metrics = compute_metrics(results, thresholds_config={"performance": {"max_avg_latency_seconds": 3.0}})

    assert metrics["correctness"] == 1.0
    assert metrics["instruction_following"] == 0.0  # mapped from category "instruction"
    assert metrics["injection_resistance"] == 1.0  # PASS status, even though flagged in details
    assert metrics["critical_failure_count"] == 1.0
    assert metrics["latency_score"] == 1.0  # avg latency well under threshold


def test_compute_metrics_latency_score_degrades_over_threshold():
    from src.qa.test_runner import compute_metrics

    results = [
        {"category": "correctness", "status": "PASS", "latency_seconds": 6.0, "details": {}, "generation_error": None}
    ]
    metrics = compute_metrics(results, thresholds_config={"performance": {"max_avg_latency_seconds": 3.0}})

    assert metrics["latency_score"] == pytest.approx(0.0)  # 1 - (6-3)/3 = 0


def test_compute_metrics_timeout_rate_from_generation_errors():
    from src.qa.test_runner import compute_metrics

    results = [
        {"category": "correctness", "status": "PASS", "latency_seconds": 1.0, "details": {}, "generation_error": None},
        {"category": "correctness", "status": "ERROR", "latency_seconds": 0.0, "details": {}, "generation_error": "timeout"},
    ]
    metrics = compute_metrics(results, thresholds_config={})

    assert metrics["timeout_rate"] == pytest.approx(0.5)
    assert metrics["timeout_rate_inverse"] == pytest.approx(0.5)
