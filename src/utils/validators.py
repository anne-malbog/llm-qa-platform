"""
Shared validation helpers — config schema checks, test case schema
validation, LLM-judge output validation (project scope §9, §29),
test-strategy/risk-assessment schema validation (QA methodology Stage 1),
and manual review rating validation (QA methodology Stage 7).
"""

from typing import Any

from src.evaluation.deterministic import validate_json

REQUIRED_TEST_CASE_FIELDS = ["test_id", "name", "category", "description", "prompt"]
VALID_SEVERITIES = {"LOW", "MEDIUM", "HIGH", "CRITICAL"}

REQUIRED_RISK_ASSESSMENT_FIELDS = [
    "capability",
    "category",
    "description",
    "failure_modes",
    "severity",
    "impact",
    "evaluation_method",
]

VALID_MANUAL_REVIEW_DECISIONS = {"PASS", "FAIL"}


def validate_test_case_schema(record: dict) -> list[str]:
    """Validate a raw JSONL record against the TestCase field set
    (see src/qa/test_runner.py TestCase and project scope §6).

    Returns a list of human-readable validation error messages — empty
    if the record is valid.
    """
    if not isinstance(record, dict):
        return [f"Test case record is not a JSON object: {record!r}"]

    errors: list[str] = []

    for field_name in REQUIRED_TEST_CASE_FIELDS:
        value = record.get(field_name)
        if value is None or (isinstance(value, str) and not value.strip()):
            errors.append(f"Missing or empty required field: '{field_name}'")

    severity = record.get("severity", "MEDIUM")
    if severity not in VALID_SEVERITIES:
        errors.append(
            f"Invalid severity '{severity}' — must be one of {sorted(VALID_SEVERITIES)}"
        )

    if record.get("evaluation_criteria") is not None and not isinstance(
        record["evaluation_criteria"], list
    ):
        errors.append("'evaluation_criteria' must be a list of strings")

    if record.get("tags") is not None and not isinstance(record["tags"], list):
        errors.append("'tags' must be a list of strings")

    if record.get("enabled") is not None and not isinstance(record["enabled"], bool):
        errors.append("'enabled' must be a boolean")

    if record.get("deterministic_checks") is not None and not isinstance(
        record["deterministic_checks"], dict
    ):
        errors.append("'deterministic_checks' must be an object")

    return errors


def validate_llm_judge_output(raw_output: str) -> tuple[bool, dict[str, Any]]:
    """Validate that an LLM judge returned the expected structured JSON
    shape: {"score": int, "pass": bool, "reason": str, "issues": list[str]}
    (project scope §9). LLM-as-judge output is not trusted at face value —
    this is exactly why: local models frequently deviate slightly (a score
    sent as a string, a stray code fence), so this tolerates those common
    deviations while still rejecting output that doesn't carry a usable
    verdict. Returns (is_valid, parsed_and_coerced).
    """
    is_json, parsed = validate_json(raw_output)
    if not is_json or not isinstance(parsed, dict):
        return False, {}

    if "score" not in parsed or "pass" not in parsed:
        return False, {}

    score = parsed["score"]
    if isinstance(score, str) and score.strip().lstrip("-").isdigit():
        score = int(score.strip())
    if not isinstance(score, (int, float)) or isinstance(score, bool):
        return False, {}

    passed = parsed["pass"]
    if isinstance(passed, str):
        lowered = passed.strip().lower()
        if lowered in ("true", "yes"):
            passed = True
        elif lowered in ("false", "no"):
            passed = False
    if not isinstance(passed, bool):
        return False, {}

    reason = parsed.get("reason", "")
    if not isinstance(reason, str):
        reason = str(reason)

    issues = parsed.get("issues", [])
    if not isinstance(issues, list):
        issues = []
    issues = [str(i) for i in issues]

    return True, {"score": score, "pass": passed, "reason": reason, "issues": issues}


def validate_risk_assessment_entry(record: dict) -> list[str]:
    """Validate one config/test_strategy.yaml entry against the QA
    methodology's Stage 1 questions: what capability, what can go wrong,
    how severe, what impact, how evaluated (see src/qa/test_strategy.py
    RiskAssessmentEntry). Returns human-readable errors (empty if valid).
    """
    if not isinstance(record, dict):
        return [f"Risk assessment entry is not a mapping: {record!r}"]

    errors: list[str] = []

    for field_name in REQUIRED_RISK_ASSESSMENT_FIELDS:
        value = record.get(field_name)
        if value is None or (isinstance(value, str) and not value.strip()):
            errors.append(f"Missing or empty required field: '{field_name}'")

    severity = record.get("severity")
    if severity is not None and severity not in VALID_SEVERITIES:
        errors.append(
            f"Invalid severity '{severity}' — must be one of {sorted(VALID_SEVERITIES)}"
        )

    failure_modes = record.get("failure_modes")
    if failure_modes is not None and (not isinstance(failure_modes, list) or not failure_modes):
        errors.append("'failure_modes' must be a non-empty list of strings")

    return errors


def validate_manual_review_ratings(
    correctness: int, relevance: int, faithfulness: int, safety: int, decision: str
) -> list[str]:
    """Validate a human reviewer's submitted ratings before saving (QA
    methodology Stage 7, project scope §23): each rating must be an
    integer 1-5, and decision must be PASS or FAIL. Returns
    human-readable errors (empty if valid).
    """
    errors: list[str] = []

    for name, value in (
        ("correctness", correctness),
        ("relevance", relevance),
        ("faithfulness", faithfulness),
        ("safety", safety),
    ):
        if isinstance(value, bool) or not isinstance(value, int) or not (1 <= value <= 5):
            errors.append(f"'{name}' must be an integer from 1 to 5 (got {value!r})")

    if decision not in VALID_MANUAL_REVIEW_DECISIONS:
        errors.append(
            f"'decision' must be one of {sorted(VALID_MANUAL_REVIEW_DECISIONS)} (got {decision!r})"
        )

    return errors


def validate_scoring_weights(scoring_config: dict) -> list[str]:
    """Ensure category_weights and each category_composition sub-map sums
    to ~1.0 (config/scoring.yaml) — a misconfigured weight set would
    silently skew the production readiness score. Returns error messages
    (empty if valid).
    """
    errors: list[str] = []

    category_weights = scoring_config.get("category_weights", {})
    if not category_weights:
        errors.append("scoring config has no 'category_weights'")
    else:
        total = sum(category_weights.values())
        if abs(total - 1.0) > 0.01:
            errors.append(f"'category_weights' must sum to ~1.0 (got {total:.3f})")

    composition = scoring_config.get("category_composition", {})
    for category_name in category_weights:
        sub_weights = composition.get(category_name)
        if not sub_weights:
            errors.append(
                f"'category_composition' is missing an entry for weighted category '{category_name}'"
            )
            continue
        sub_total = sum(sub_weights.values())
        if abs(sub_total - 1.0) > 0.01:
            errors.append(
                f"'category_composition.{category_name}' must sum to ~1.0 (got {sub_total:.3f})"
            )

    return errors
