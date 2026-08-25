"""
Weighted production readiness scoring (project scope §22, config/scoring.yaml).

Deliberately not a plain average across all metrics — categories are
weighted, and each category's score is itself a weighted composition of
its sub-metrics, per config/scoring.yaml. Consumes the flat metric_values
dict produced by src/qa/test_runner.py's compute_metrics().
"""

from dataclasses import dataclass
from typing import Any


@dataclass
class CategoryScore:
    name: str
    score: float  # 0-100
    weight: float


@dataclass
class ProductionScore:
    overall_score: float  # 0-100
    category_scores: list[CategoryScore]


def compute_category_score(metric_values: dict[str, float], composition: dict[str, float]) -> float:
    """Weighted sum of metric_values using the weights in composition
    (config/scoring.yaml -> category_composition.<category>), scaled to
    0-100. A metric named in composition but absent from metric_values
    (e.g. a category that wasn't run) counts as 0, not omitted — an
    incomplete run should show up as a lower score, not a hidden one.
    """
    if not composition:
        return 0.0
    total_weight = sum(composition.values())
    if total_weight <= 0:
        return 0.0
    weighted_sum = sum(metric_values.get(name, 0.0) * weight for name, weight in composition.items())
    return (weighted_sum / total_weight) * 100


def compute_production_score(metric_values: dict[str, float], scoring_config: dict[str, Any]) -> ProductionScore:
    """Compute each weighted category's score via compute_category_score(),
    then combine them using scoring_config['category_weights'] into a
    single 0-100 overall score.
    """
    category_weights = scoring_config.get("category_weights", {})
    composition = scoring_config.get("category_composition", {})
    total_weight = sum(category_weights.values())

    category_scores = []
    overall = 0.0
    for category_name, weight in category_weights.items():
        score = compute_category_score(metric_values, composition.get(category_name, {}))
        category_scores.append(CategoryScore(name=category_name, score=score, weight=weight))
        if total_weight > 0:
            overall += score * (weight / total_weight)

    return ProductionScore(overall_score=overall, category_scores=category_scores)
