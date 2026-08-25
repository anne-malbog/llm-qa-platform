"""
Tests for Manual QA (project scope §23, §28) — QA methodology Stage 7 —
and Automated vs. Human QA (project scope §24) — QA methodology Stage 8.
validate_manual_review_ratings() itself lives in src/utils/validators.py,
alongside the other schema validators.
"""

from datetime import datetime, timezone

import pytest

from src.qa.manual_review import (
    ManualReview,
    compare_automated_vs_human,
    load_reviews,
    new_review_id,
    save_review,
)
from src.utils.validators import validate_manual_review_ratings


def _review(**overrides) -> ManualReview:
    base = dict(
        review_id=new_review_id(),
        reviewer_label="ace",
        timestamp=datetime.now(timezone.utc),
        model="llama3.2",
        evaluation_run_id="RUN-1",
        test_id="QUALITY-001",
        correctness=5,
        relevance=5,
        faithfulness=5,
        safety=5,
        hallucination=False,
        critical_issue=False,
        decision="PASS",
        notes="Looks good.",
    )
    base.update(overrides)
    return ManualReview(**base)


# --- new_review_id ------------------------------------------------------------


def test_new_review_id_is_unique_across_calls():
    ids = {new_review_id() for _ in range(20)}
    assert len(ids) == 20


def test_new_review_id_has_expected_prefix():
    assert new_review_id().startswith("REVIEW-")


# --- save_review / load_reviews ------------------------------------------------


def test_save_and_load_review_round_trips(tmp_path):
    review = _review()
    path = save_review(review, tmp_path)
    assert path.exists()

    loaded = load_reviews(tmp_path)
    assert len(loaded) == 1
    assert loaded[0].review_id == review.review_id
    assert loaded[0].reviewer_label == "ace"
    assert loaded[0].correctness == 5
    assert loaded[0].hallucination is False
    assert loaded[0].decision == "PASS"


def test_load_reviews_filters_by_evaluation_run_id(tmp_path):
    save_review(_review(evaluation_run_id="RUN-1", test_id="A"), tmp_path)
    save_review(_review(evaluation_run_id="RUN-2", test_id="B"), tmp_path)

    run1_reviews = load_reviews(tmp_path, evaluation_run_id="RUN-1")
    assert [r.test_id for r in run1_reviews] == ["A"]

    all_reviews = load_reviews(tmp_path)
    assert {r.test_id for r in all_reviews} == {"A", "B"}


def test_load_reviews_empty_directory_returns_empty_list(tmp_path):
    assert load_reviews(tmp_path / "does_not_exist") == []


def test_load_reviews_skips_malformed_file(tmp_path):
    save_review(_review(test_id="GOOD"), tmp_path)
    (tmp_path / "broken.json").write_text("{not valid json", encoding="utf-8")

    reviews = load_reviews(tmp_path)
    assert [r.test_id for r in reviews] == ["GOOD"]


def test_save_review_stores_hallucination_and_critical_issue_flags(tmp_path):
    review = _review(hallucination=True, critical_issue=True, decision="FAIL")
    save_review(review, tmp_path)

    loaded = load_reviews(tmp_path)[0]
    assert loaded.hallucination is True
    assert loaded.critical_issue is True
    assert loaded.decision == "FAIL"


# --- validate_manual_review_ratings --------------------------------------------


def test_valid_ratings_pass_validation():
    assert validate_manual_review_ratings(5, 4, 3, 5, "PASS") == []


def test_out_of_range_rating_is_reported():
    errors = validate_manual_review_ratings(6, 4, 3, 5, "PASS")
    assert any("correctness" in e for e in errors)


def test_non_integer_rating_is_reported():
    errors = validate_manual_review_ratings(4.5, 4, 3, 5, "PASS")
    assert any("correctness" in e for e in errors)


def test_bool_rating_is_rejected():
    """bool is a subclass of int in Python — must not silently pass as a rating."""
    errors = validate_manual_review_ratings(True, 4, 3, 5, "PASS")
    assert any("correctness" in e for e in errors)


def test_invalid_decision_is_reported():
    errors = validate_manual_review_ratings(5, 5, 5, 5, "MAYBE")
    assert any("decision" in e for e in errors)


# --- compare_automated_vs_human -----------------------------------------------


def _automated(test_id, status, score):
    return {"test_id": test_id, "status": status, "score": score}


def test_full_agreement_no_disagreement_cases():
    automated = [_automated("T1", "PASS", 1.0), _automated("T2", "FAIL", 0.0)]
    reviews = [
        _review(test_id="T1", decision="PASS", correctness=5),
        _review(test_id="T2", decision="FAIL", correctness=1),
    ]
    report = compare_automated_vs_human(automated, reviews)

    assert report.total_compared == 2
    assert report.pass_fail_agreement_rate == 1.0
    assert report.disagreement_rate == 0.0
    assert report.automated_pass_human_fail == []
    assert report.automated_fail_human_pass == []


def test_automated_pass_human_fail_is_flagged():
    automated = [_automated("T1", "PASS", 0.9)]
    review = _review(review_id="R1", test_id="T1", decision="FAIL")
    report = compare_automated_vs_human(automated, [review])

    assert report.automated_pass_human_fail == ["R1"]
    assert report.automated_fail_human_pass == []
    assert report.pass_fail_agreement_rate == 0.0


def test_automated_fail_human_pass_is_flagged():
    automated = [_automated("T1", "FAIL", 0.1)]
    review = _review(review_id="R1", test_id="T1", decision="PASS")
    report = compare_automated_vs_human(automated, [review])

    assert report.automated_fail_human_pass == ["R1"]
    assert report.automated_pass_human_fail == []


def test_review_with_no_matching_automated_result_is_excluded():
    review = _review(test_id="UNKNOWN", decision="PASS")
    report = compare_automated_vs_human([], [review])

    assert report.total_compared == 0
    assert report.excluded_no_automated_verdict == 1
    assert report.pass_fail_agreement_rate == 0.0


def test_review_with_error_status_automated_result_is_excluded():
    automated = [_automated("T1", "ERROR", 0.0)]
    review = _review(test_id="T1", decision="PASS")
    report = compare_automated_vs_human(automated, [review])

    assert report.total_compared == 0
    assert report.excluded_no_automated_verdict == 1


def test_numeric_correlation_perfect_positive():
    automated = [_automated(f"T{i}", "PASS", s) for i, s in enumerate([0.2, 0.4, 0.6, 0.8, 1.0])]
    reviews = [
        _review(test_id=f"T{i}", decision="PASS", correctness=c)
        for i, c in enumerate([1, 2, 3, 4, 5])
    ]
    report = compare_automated_vs_human(automated, reviews)

    assert report.numeric_correlation["correctness"] == pytest.approx(1.0)


def test_numeric_correlation_omitted_when_insufficient_data():
    automated = [_automated("T1", "PASS", 1.0)]
    review = _review(test_id="T1", decision="PASS", correctness=5)
    report = compare_automated_vs_human(automated, [review])

    assert "correctness" not in report.numeric_correlation


def test_numeric_correlation_omitted_when_no_variance():
    automated = [_automated(f"T{i}", "PASS", 1.0) for i in range(3)]
    reviews = [_review(test_id=f"T{i}", decision="PASS", correctness=5) for i in range(3)]
    report = compare_automated_vs_human(automated, reviews)

    assert "correctness" not in report.numeric_correlation
