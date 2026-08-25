"""Tests for src/tracking/mlflow_tracker.py (Stage 11).

All tests use a tmp_path-scoped SQLite tracking store — no server, no
network, matching both the platform's no-API-keys/local-only principle
and config/settings.yaml's default (sqlite:///mlflow.db; the legacy
"file:./mlruns" backend is in maintenance mode as of MLflow 2.x/3.x and
newer releases refuse to open one without an explicit opt-out). Each test
that needs a tracker gets its own tmp_path-scoped tracking_uri, so runs
from one test never leak into another.
"""

import math

import pytest

from src.tracking.mlflow_tracker import MLflowTracker, _flatten_params, _numeric_metrics


def test_flatten_params_flattens_nested_dicts():
    flat = _flatten_params({"model": "llama3.2", "generation": {"temperature": 0.2, "top_p": 0.9}})
    assert flat == {
        "model": "llama3.2",
        "generation.temperature": "0.2",
        "generation.top_p": "0.9",
    }


def test_flatten_params_drops_none_values():
    flat = _flatten_params({"evaluator_model": None, "suite": "safety"})
    assert flat == {"suite": "safety"}


def test_flatten_params_stringifies_non_string_values():
    flat = _flatten_params({"same_model_used_for_both": False, "max_tokens": 512})
    assert flat == {"same_model_used_for_both": "False", "max_tokens": "512"}


def test_numeric_metrics_keeps_only_real_numbers():
    metrics = {"pass_rate": 0.8, "decision": "PASS", "critical_failure_count": 3}
    numeric = _numeric_metrics(metrics)
    assert numeric == {"pass_rate": 0.8, "critical_failure_count": 3.0}


def test_numeric_metrics_drops_bools():
    # bool is technically a Python int/numbers.Number subtype, but logging
    # True/False as 1.0/0.0 next to real metrics would be misleading.
    numeric = _numeric_metrics({"flag": True, "score": 42})
    assert numeric == {"score": 42.0}


@pytest.fixture
def tracker(tmp_path):
    tracking_uri = f"sqlite:///{tmp_path.as_posix()}/mlflow.db"
    return MLflowTracker(tracking_uri=tracking_uri, experiment_name="test-experiment")


def test_get_run_history_empty_before_any_run(tracker):
    assert tracker.get_run_history() == []


def test_start_log_end_run_roundtrip(tracker):
    tracker.start_run(run_name="unit-test-run")
    tracker.log_params({"candidate_model": "llama3.2", "generation": {"temperature": 0.2}})
    tracker.log_metrics({"pass_rate": 0.75, "decision": "PASS"})
    tracker.end_run()

    history = tracker.get_run_history()
    assert len(history) == 1

    run = history[0]
    assert run["run_name"] == "unit-test-run"
    assert run["status"] == "FINISHED"
    assert run["params"]["candidate_model"] == "llama3.2"
    assert run["params"]["generation.temperature"] == "0.2"
    assert math.isclose(run["metrics"]["pass_rate"], 0.75)
    # "decision" is a string, not a metric — should never show up here.
    assert "decision" not in run["metrics"]


def test_get_run_history_orders_newest_first(tracker):
    tracker.start_run(run_name="first")
    tracker.end_run()
    tracker.start_run(run_name="second")
    tracker.end_run()

    history = tracker.get_run_history()
    assert [r["run_name"] for r in history] == ["second", "first"]


def test_log_artifact_attaches_file_to_active_run(tmp_path, tracker):
    artifact_path = tmp_path / "result.json"
    artifact_path.write_text("{}", encoding="utf-8")

    tracker.start_run(run_name="artifact-run")
    tracker.log_artifact(artifact_path)
    tracker.end_run()

    run = next(r for r in tracker.get_run_history() if r["run_name"] == "artifact-run")
    artifacts = tracker.client.list_artifacts(run["run_id"])
    assert any(a.path == "result.json" for a in artifacts)


def test_log_params_and_log_metrics_are_no_ops_with_empty_input(tracker):
    # Should not raise even with nothing to log.
    tracker.start_run(run_name="empty-run")
    tracker.log_params({})
    tracker.log_metrics({})
    tracker.end_run()

    run = next(r for r in tracker.get_run_history() if r["run_name"] == "empty-run")
    assert run["params"] == {}
    assert run["metrics"] == {}
