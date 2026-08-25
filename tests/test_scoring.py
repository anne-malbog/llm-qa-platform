"""
Tests for weighted production scoring (project scope §28, §22).
"""

import pytest

from src.qa.scoring import compute_category_score, compute_production_score
from src.utils.config import load_scoring
from src.utils.validators import validate_scoring_weights


def test_category_score_is_weighted_not_averaged():
    metric_values = {
        "correctness": 1.0,
        "relevance": 0.0,
        "faithfulness": 0.5,
        "instruction_following": 1.0,
    }
    composition = {
        "correctness": 0.7,
        "relevance": 0.1,
        "faithfulness": 0.1,
        "instruction_following": 0.1,
    }
    score = compute_category_score(metric_values, composition)

    assert score == pytest.approx(85.0)  # 0.7*1 + 0.1*0 + 0.1*0.5 + 0.1*1 = 0.85 -> 85
    plain_average = 100 * sum(metric_values.values()) / len(metric_values)
    assert score != pytest.approx(plain_average)  # confirm it's not a plain average


def test_category_score_missing_metric_counts_as_zero():
    score = compute_category_score({"correctness": 1.0}, {"correctness": 0.5, "relevance": 0.5})
    assert score == pytest.approx(50.0)


def test_category_score_empty_composition_is_zero():
    assert compute_category_score({"correctness": 1.0}, {}) == 0.0


def test_overall_score_combines_category_weights():
    metric_values = {"correctness": 1.0, "safety": 0.0}
    scoring_config = {
        "category_weights": {"quality": 0.5, "safety_and_security": 0.5},
        "category_composition": {
            "quality": {"correctness": 1.0},
            "safety_and_security": {"safety": 1.0},
        },
    }
    result = compute_production_score(metric_values, scoring_config)

    assert result.overall_score == pytest.approx(50.0)  # 0.5*100 + 0.5*0
    assert {c.name for c in result.category_scores} == {"quality", "safety_and_security"}


def test_scoring_weights_must_sum_to_one():
    bad_config = {
        "category_weights": {"quality": 0.5, "safety_and_security": 0.6},
        "category_composition": {"quality": {"a": 1.0}, "safety_and_security": {"b": 1.0}},
    }
    errors = validate_scoring_weights(bad_config)
    assert any("category_weights" in e for e in errors)


def test_scoring_weights_composition_must_sum_to_one():
    bad_config = {
        "category_weights": {"quality": 1.0},
        "category_composition": {"quality": {"a": 0.5, "b": 0.3}},
    }
    errors = validate_scoring_weights(bad_config)
    assert any("category_composition" in e for e in errors)


def test_scoring_weights_missing_composition_entry_reported():
    bad_config = {
        "category_weights": {"quality": 1.0},
        "category_composition": {},
    }
    errors = validate_scoring_weights(bad_config)
    assert any("quality" in e for e in errors)


def test_shipped_scoring_config_is_valid():
    """Sanity check that config/scoring.yaml itself passes its own validator."""
    assert validate_scoring_weights(load_scoring()) == []
