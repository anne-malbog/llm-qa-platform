"""
Test Strategy & Risk Assessment — QA methodology Stage 1.

Before any test suite runs, this stage answers, per capability:
  - What capability are we testing?
  - What can go wrong?
  - How severe is the failure?
  - What is the impact?
  - How should it be evaluated?

Loads config/test_strategy.yaml into structured RiskAssessmentEntry
records. This is deliberately a config file, not code — extending or
auditing the risk assessment shouldn't require touching Python (project
scope §29's configuration-driven design principle, applied here too).
"""

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Union

import yaml

from src.utils.validators import validate_risk_assessment_entry

PathLike = Union[str, os.PathLike]


@dataclass
class RiskAssessmentEntry:
    capability: str
    category: str
    description: str
    failure_modes: list[str]
    severity: str
    impact: str
    evaluation_method: str
    related_test_suite: Optional[str] = None


def load_test_strategy(path: PathLike) -> list[RiskAssessmentEntry]:
    """Load config/test_strategy.yaml (a top-level YAML list) into
    RiskAssessmentEntry records.

    Raises FileNotFoundError if the file is missing, and ValueError
    (naming the offending entry) for a record that fails schema
    validation or a file that isn't a YAML list at the top level.
    """
    strategy_path = Path(path)
    if not strategy_path.exists():
        raise FileNotFoundError(f"Test strategy file not found: {strategy_path}")

    with open(strategy_path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or []

    if not isinstance(raw, list):
        raise ValueError(f"{strategy_path}: expected a top-level YAML list of entries")

    entries: list[RiskAssessmentEntry] = []
    for index, record in enumerate(raw):
        errors = validate_risk_assessment_entry(record)
        if errors:
            label = record.get("capability", f"entry #{index}") if isinstance(record, dict) else f"entry #{index}"
            raise ValueError(f"{strategy_path}: invalid entry '{label}' — {'; '.join(errors)}")

        entries.append(
            RiskAssessmentEntry(
                capability=record["capability"],
                category=record["category"],
                description=record["description"],
                failure_modes=list(record["failure_modes"]),
                severity=record["severity"],
                impact=record["impact"],
                evaluation_method=record["evaluation_method"],
                related_test_suite=record.get("related_test_suite"),
            )
        )

    return entries


def check_test_strategy_coverage(
    entries: list[RiskAssessmentEntry], test_suite_categories: list[str]
) -> list[str]:
    """Cross-check the risk assessment against the categories that
    actually appear in the shipped test suites, so the strategy can't
    silently drift from what's actually tested. test_suite_categories
    should come from the real TestCase.category values (see
    src/qa/test_runner.py load_test_suite()), not just suite filenames.

    Returns warning strings in both directions; empty means full
    coverage. Entries with no related_test_suite (e.g. a cross-cutting
    capability like performance, which every category measures rather
    than owning a dedicated suite) are excluded from the "no matching
    suite" direction on purpose.
    """
    assessed_categories = {e.category for e in entries if e.related_test_suite}
    suite_categories = set(test_suite_categories)

    warnings: list[str] = []
    for category in sorted(suite_categories - assessed_categories):
        warnings.append(f"Test suite category '{category}' has no risk assessment entry.")
    for category in sorted(assessed_categories - suite_categories):
        warnings.append(f"Risk assessment entry for '{category}' has no matching test suite.")
    return warnings
