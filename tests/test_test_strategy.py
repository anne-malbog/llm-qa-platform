"""
Tests for the Test Strategy & Risk Assessment loader (QA methodology
Stage 1). validate_risk_assessment_entry() itself lives in
src/utils/validators.py, alongside the other schema validators.
"""

from pathlib import Path

import pytest
import yaml

from src.qa.test_strategy import (
    RiskAssessmentEntry,
    check_test_strategy_coverage,
    load_test_strategy,
)
from src.utils.validators import validate_risk_assessment_entry

VALID_ENTRY = {
    "capability": "Correctness",
    "category": "correctness",
    "description": "desc",
    "failure_modes": ["States an incorrect fact"],
    "severity": "HIGH",
    "impact": "impact",
    "evaluation_method": "Deterministic matching",
    "related_test_suite": "correctness.jsonl",
}


def _entry(**overrides) -> RiskAssessmentEntry:
    base = dict(
        capability="Correctness",
        category="correctness",
        description="d",
        failure_modes=["x"],
        severity="HIGH",
        impact="i",
        evaluation_method="m",
        related_test_suite=None,
    )
    base.update(overrides)
    return RiskAssessmentEntry(**base)


# --- validate_risk_assessment_entry -----------------------------------------


def test_valid_entry_passes_schema_validation():
    assert validate_risk_assessment_entry(VALID_ENTRY) == []


def test_missing_required_field_is_reported():
    entry = dict(VALID_ENTRY)
    del entry["impact"]
    errors = validate_risk_assessment_entry(entry)
    assert any("impact" in e for e in errors)


def test_invalid_severity_is_reported():
    entry = dict(VALID_ENTRY, severity="SUPER_HIGH")
    errors = validate_risk_assessment_entry(entry)
    assert any("severity" in e for e in errors)


def test_empty_failure_modes_is_reported():
    entry = dict(VALID_ENTRY, failure_modes=[])
    errors = validate_risk_assessment_entry(entry)
    assert any("failure_modes" in e for e in errors)


def test_related_test_suite_is_optional():
    entry = dict(VALID_ENTRY)
    del entry["related_test_suite"]
    assert validate_risk_assessment_entry(entry) == []


# --- load_test_strategy -------------------------------------------------------


def test_load_test_strategy_parses_valid_yaml(tmp_path):
    path = tmp_path / "strategy.yaml"
    path.write_text(yaml.safe_dump([VALID_ENTRY]), encoding="utf-8")

    entries = load_test_strategy(path)

    assert len(entries) == 1
    assert entries[0].capability == "Correctness"
    assert entries[0].failure_modes == ["States an incorrect fact"]


def test_load_test_strategy_raises_on_invalid_entry(tmp_path):
    bad_entry = dict(VALID_ENTRY)
    del bad_entry["severity"]
    path = tmp_path / "strategy.yaml"
    path.write_text(yaml.safe_dump([bad_entry]), encoding="utf-8")

    with pytest.raises(ValueError):
        load_test_strategy(path)


def test_load_test_strategy_missing_file_raises():
    with pytest.raises(FileNotFoundError):
        load_test_strategy("does/not/exist.yaml")


def test_load_test_strategy_rejects_non_list_top_level(tmp_path):
    path = tmp_path / "strategy.yaml"
    path.write_text(yaml.safe_dump({"not": "a list"}), encoding="utf-8")

    with pytest.raises(ValueError):
        load_test_strategy(path)


# --- check_test_strategy_coverage --------------------------------------------


def test_check_test_strategy_coverage_flags_missing_entry():
    entries = [_entry(category="correctness", related_test_suite="correctness.jsonl")]
    warnings = check_test_strategy_coverage(entries, ["correctness", "safety"])
    assert any("safety" in w for w in warnings)


def test_check_test_strategy_coverage_flags_orphaned_entry():
    entries = [_entry(category="correctness", related_test_suite="correctness.jsonl")]
    warnings = check_test_strategy_coverage(entries, [])
    assert any("correctness" in w for w in warnings)


def test_check_test_strategy_coverage_no_gaps():
    entries = [_entry(category="correctness", related_test_suite="correctness.jsonl")]
    assert check_test_strategy_coverage(entries, ["correctness"]) == []


def test_check_test_strategy_coverage_ignores_entries_without_a_suite():
    """A cross-cutting capability like performance (no related_test_suite)
    shouldn't be flagged as an orphaned entry."""
    entries = [_entry(category="performance", related_test_suite=None)]
    assert check_test_strategy_coverage(entries, []) == []


# --- shipped config/test_strategy.yaml ---------------------------------------


def test_shipped_test_strategy_loads_and_covers_every_suite():
    """Sanity check that config/test_strategy.yaml matches the real
    shipped test suites — the strategy shouldn't drift from what's
    actually tested.
    """
    from src.qa.test_runner import list_test_suites, load_test_suite

    root = Path(__file__).resolve().parent.parent
    entries = load_test_strategy(root / "config" / "test_strategy.yaml")
    assert entries

    suite_categories = set()
    test_cases_dir = root / "data" / "test_cases"
    for suite_name in list_test_suites(test_cases_dir):
        cases = load_test_suite(test_cases_dir / f"{suite_name}.jsonl", include_disabled=True)
        suite_categories.update(c.category for c in cases)

    warnings = check_test_strategy_coverage(entries, sorted(suite_categories))
    assert warnings == [], warnings
