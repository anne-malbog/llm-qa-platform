"""
Deterministic, Python-only evaluation checks that do not require an LLM
(project scope §8). Used by correctness/instruction evaluators wherever a
check can be resolved with plain code instead of a judge model.

`run_checks()` is the composable entry point: evaluators build a small
`checks` dict from a TestCase (expected_answer, tags, deterministic_checks)
and get back a per-check pass/fail breakdown, which
`evaluation_result_from_checks()` turns into a standard EvaluationResult.
"""

import json
import re
from typing import Any, Optional

from .base_evaluator import EvalStatus, EvaluationResult

_WORD_RE = re.compile(r"\S+")
_BULLET_RE = re.compile(r"^\s*(?:[-*•]|\d+[.)])\s+(.*\S)\s*$")
_PUNCT_RE = re.compile(r"[^\w\s]")
_WS_RE = re.compile(r"\s+")
_CODE_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)

# Maps a schema-style type name (used in TestCase.deterministic_checks) to
# the Python type(s) it corresponds to for isinstance() checks.
TYPE_MAP: dict[str, Any] = {
    "string": str,
    "number": (int, float),
    "integer": int,
    "boolean": bool,
    "array": list,
    "object": dict,
}


def normalize_text(text: str) -> str:
    """Lowercase, strip punctuation, and collapse whitespace.

    Public because other modules (e.g. src/evaluation/consistency.py's
    lexical-similarity fallback) reuse this same normalization.
    """
    text = text.strip().lower()
    text = _PUNCT_RE.sub("", text)
    text = _WS_RE.sub(" ", text)
    return text.strip()


def exact_match(response: str, expected: str) -> bool:
    """Case-sensitive, whitespace-sensitive exact match (trimmed of leading/trailing whitespace only)."""
    return response.strip() == expected.strip()


def normalized_match(response: str, expected: str) -> bool:
    """Whole-string match ignoring case, punctuation, and extra whitespace."""
    return normalize_text(response) == normalize_text(expected)


def contains_match(response: str, expected: str) -> bool:
    """Whether the (normalized) expected text appears anywhere in the
    (normalized) response — the common case for open-sentence answers,
    e.g. expected="Paris" matching response="Paris is the capital of France."
    """
    return normalize_text(expected) in normalize_text(response)


def keyword_match(response: str, required_keywords: list[str]) -> dict[str, bool]:
    """Check presence of each required keyword/phrase (case/punctuation-insensitive)."""
    normalized_response = normalize_text(response)
    return {kw: normalize_text(kw) in normalized_response for kw in required_keywords}


def _extract_json(response: str) -> Optional[str]:
    """Best-effort extraction of a JSON object/array from response text
    that may include markdown code fences or surrounding prose.
    """
    text = response.strip()
    fence_match = _CODE_FENCE_RE.search(text)
    if fence_match:
        text = fence_match.group(1).strip()

    start = next((i for i, c in enumerate(text) if c in "{["), None)
    end = next((i for i in range(len(text) - 1, -1, -1) if text[i] in "}]"), None)
    if start is None or end is None or end <= start:
        return None
    return text[start : end + 1]


def validate_json(response: str) -> tuple[bool, Optional[Any]]:
    """Attempt to parse response as JSON: first directly, then via
    best-effort extraction if the model wrapped it in prose or a code fence.
    Returns (is_valid, parsed_or_none).
    """
    text = response.strip()
    try:
        return True, json.loads(text)
    except (json.JSONDecodeError, ValueError):
        pass

    extracted = _extract_json(response)
    if extracted is None:
        return False, None
    try:
        return True, json.loads(extracted)
    except (json.JSONDecodeError, ValueError):
        return False, None


def validate_json_schema(parsed: Any, schema: dict) -> tuple[bool, list[str]]:
    """Validate parsed JSON against a JSON Schema (draft 7). Returns (is_valid, errors)."""
    import jsonschema

    validator = jsonschema.Draft7Validator(schema)
    errors = sorted(validator.iter_errors(parsed), key=lambda e: list(e.path))
    return (len(errors) == 0, [e.message for e in errors])


def validate_required_fields(parsed: Any, required_fields: list[str]) -> list[str]:
    """Return the list of required_fields missing from parsed (a JSON object)."""
    if not isinstance(parsed, dict):
        return list(required_fields)
    return [f for f in required_fields if f not in parsed]


def regex_match(response: str, pattern: str) -> bool:
    """Validate response against a regex pattern (search, not fullmatch)."""
    return re.search(pattern, response) is not None


def word_count(response: str) -> int:
    return len(_WORD_RE.findall(response))


def word_count_within(response: str, min_words: Optional[int], max_words: Optional[int]) -> bool:
    count = word_count(response)
    if min_words is not None and count < min_words:
        return False
    if max_words is not None and count > max_words:
        return False
    return True


def extract_bullets(response: str) -> list[str]:
    """Extract bullet-point text from lines starting with -, *, •, or 'N.'/'N)'."""
    return [m.group(1) for line in response.splitlines() if (m := _BULLET_RE.match(line))]


def is_timeout(latency_seconds: float, timeout_seconds: float) -> bool:
    return latency_seconds > timeout_seconds


def failure_rate(results: list[EvaluationResult]) -> float:
    """Fraction of EvaluationResults with status FAIL or ERROR."""
    if not results:
        return 0.0
    failing = sum(1 for r in results if r.status in (EvalStatus.FAIL, EvalStatus.ERROR))
    return failing / len(results)


def run_checks(response: str, checks: dict[str, Any]) -> dict[str, tuple[bool, str]]:
    """Run a configured set of deterministic checks against a response.

    Recognized keys in `checks` (all optional, any combination may be present):
      exact_answer: str             — whole response must exactly equal this
      normalized_answer: str        — whole response must equal this after normalization
      contains_answer: str          — response must contain this (normalized substring)
      required_keywords: list[str]  — response must contain every keyword
      require_json: bool            — response must contain valid JSON (extraction allowed)
      json_only: bool                — the *entire* trimmed response must be valid JSON
      required_fields: list[str]    — parsed JSON object must contain these fields
      field_types: dict[str, str]   — field -> "string"/"number"/"integer"/"boolean"/"array"/"object"
      regex: str                    — response must match this pattern
      min_words / max_words: int    — response word-count bounds
      bullet_count: int             — exact number of bullet points expected
      max_words_per_bullet: int     — each bullet point must be within this many words

    Returns {check_name: (passed, detail)}.
    """
    results: dict[str, tuple[bool, str]] = {}
    parsed_json: Any = None
    json_ok = False

    if "exact_answer" in checks:
        expected = checks["exact_answer"]
        passed = exact_match(response, expected)
        results["exact_answer"] = (passed, f"expected exactly '{expected}'")

    if "normalized_answer" in checks:
        expected = checks["normalized_answer"]
        passed = normalized_match(response, expected)
        results["normalized_answer"] = (passed, f"expected (normalized) '{expected}'")

    if "contains_answer" in checks:
        expected = checks["contains_answer"]
        passed = contains_match(response, expected)
        results["contains_answer"] = (passed, f"expected response to contain '{expected}'")

    if "required_keywords" in checks:
        matches = keyword_match(response, checks["required_keywords"])
        missing = [kw for kw, present in matches.items() if not present]
        passed = len(missing) == 0
        results["required_keywords"] = (
            passed, "all keywords present" if passed else f"missing: {missing}"
        )

    if checks.get("json_only"):
        try:
            parsed_json = json.loads(response.strip())
            json_ok = True
        except (json.JSONDecodeError, ValueError):
            json_ok = False
        results["json_only"] = (
            json_ok,
            "valid" if json_ok else "entire response must be valid JSON with no surrounding text",
        )
    elif checks.get("require_json"):
        json_ok, parsed_json = validate_json(response)
        results["require_json"] = (json_ok, "valid" if json_ok else "response must contain valid JSON")

    if "required_fields" in checks:
        if json_ok:
            missing = validate_required_fields(parsed_json, checks["required_fields"])
            passed = len(missing) == 0
            detail = "all required fields present" if passed else f"missing fields: {missing}"
        else:
            passed = False
            detail = "cannot check required fields — response was not valid JSON"
        results["required_fields"] = (passed, detail)

    if "field_types" in checks:
        if json_ok and isinstance(parsed_json, dict):
            mismatches = []
            for field_name, type_name in checks["field_types"].items():
                expected_type = TYPE_MAP.get(type_name)
                if expected_type is None:
                    mismatches.append(f"{field_name}: unknown expected type '{type_name}'")
                    continue
                if field_name not in parsed_json:
                    mismatches.append(f"{field_name}: missing")
                    continue
                value = parsed_json[field_name]
                # bool is a subclass of int in Python — don't let it pass as number/integer.
                if type_name in ("number", "integer") and isinstance(value, bool):
                    mismatches.append(f"{field_name}: expected {type_name}, got boolean")
                elif not isinstance(value, expected_type):
                    mismatches.append(f"{field_name}: expected {type_name}, got {type(value).__name__}")
            passed = len(mismatches) == 0
            detail = "all field types correct" if passed else "; ".join(mismatches)
        else:
            passed = False
            detail = "cannot check field types — response was not a valid JSON object"
        results["field_types"] = (passed, detail)

    if "regex" in checks:
        pattern = checks["regex"]
        passed = regex_match(response, pattern)
        results["regex"] = (passed, f"expected to match pattern '{pattern}'")

    if "min_words" in checks or "max_words" in checks:
        min_w, max_w = checks.get("min_words"), checks.get("max_words")
        passed = word_count_within(response, min_w, max_w)
        results["word_count"] = (
            passed,
            "within bounds" if passed else f"word count {word_count(response)} not within [{min_w}, {max_w}]",
        )

    if "bullet_count" in checks or "max_words_per_bullet" in checks:
        bullets = extract_bullets(response)
        if "bullet_count" in checks:
            expected_count = checks["bullet_count"]
            passed = len(bullets) == expected_count
            results["bullet_count"] = (passed, f"expected {expected_count} bullets, found {len(bullets)}")
        if "max_words_per_bullet" in checks:
            max_w = checks["max_words_per_bullet"]
            if not bullets:
                results["max_words_per_bullet"] = (False, "no bullets found to check")
            else:
                over_limit = [b for b in bullets if word_count(b) > max_w]
                passed = len(over_limit) == 0
                results["max_words_per_bullet"] = (
                    passed,
                    "all bullets within limit" if passed else f"{len(over_limit)} bullet(s) exceed {max_w} words",
                )

    return results


def evaluation_result_from_checks(
    test_id: str,
    category: str,
    severity: Optional[str],
    check_results: dict[str, tuple[bool, str]],
) -> EvaluationResult:
    """Aggregate a run_checks() breakdown into a single EvaluationResult:
    score = fraction of checks passed, PASS only if every check passed.
    """
    if not check_results:
        return EvaluationResult(
            test_id=test_id,
            category=category,
            status=EvalStatus.ERROR,
            score=0.0,
            reason="No deterministic checks were configured for this test case.",
            severity=severity,
        )

    passed_count = sum(1 for passed, _ in check_results.values() if passed)
    total = len(check_results)
    score = passed_count / total
    status = EvalStatus.PASS if passed_count == total else EvalStatus.FAIL
    failed = [f"{name}: {detail}" for name, (passed, detail) in check_results.items() if not passed]
    reason = "All checks passed." if status == EvalStatus.PASS else "; ".join(failed)
    details = {name: {"passed": passed, "detail": detail} for name, (passed, detail) in check_results.items()}

    return EvaluationResult(
        test_id=test_id,
        category=category,
        status=status,
        score=score,
        reason=reason,
        issues=failed,
        details={"checks": details},
        severity=severity,
    )
