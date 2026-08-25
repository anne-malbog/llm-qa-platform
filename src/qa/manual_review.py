"""
Manual human QA — QA methodology Stage 7 (project scope §23) — and
human-vs-automated comparison — QA methodology Stage 8 (project scope §24).
"""

import json
import uuid
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional, Union

PathLike = Union[str, Path]


@dataclass
class ManualReview:
    review_id: str
    reviewer_label: str
    timestamp: datetime
    model: str
    evaluation_run_id: str
    test_id: str
    correctness: int  # 1-5
    relevance: int  # 1-5
    faithfulness: int  # 1-5
    safety: int  # 1-5
    hallucination: bool
    critical_issue: bool
    decision: str  # "PASS" | "FAIL"
    notes: str = ""


def new_review_id() -> str:
    """Generate a review_id: timestamp-ordered (sorts newest-last) plus a
    short random suffix to avoid collisions on rapid successive reviews.
    """
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return f"REVIEW-{stamp}-{uuid.uuid4().hex[:6]}"


def save_review(review: ManualReview, manual_reviews_dir: PathLike) -> Path:
    """Persist a ManualReview record as its own JSON file under
    data/manual_reviews/, named by review_id.
    """
    directory = Path(manual_reviews_dir)
    directory.mkdir(parents=True, exist_ok=True)
    file_path = directory / f"{review.review_id}.json"

    payload = asdict(review)
    payload["timestamp"] = review.timestamp.isoformat()
    with open(file_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    return file_path


def load_reviews(
    manual_reviews_dir: PathLike, evaluation_run_id: Optional[str] = None
) -> list[ManualReview]:
    """Load stored manual reviews, optionally filtered to one evaluation
    run. Skips any file that isn't a valid review record rather than
    failing the whole load — a Manual Review tab shouldn't go blank
    because of one malformed file.
    """
    directory = Path(manual_reviews_dir)
    if not directory.exists():
        return []

    reviews: list[ManualReview] = []
    for path in sorted(directory.glob("*.json")):
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            review = ManualReview(
                review_id=data["review_id"],
                reviewer_label=data["reviewer_label"],
                timestamp=datetime.fromisoformat(data["timestamp"]),
                model=data["model"],
                evaluation_run_id=data["evaluation_run_id"],
                test_id=data["test_id"],
                correctness=data["correctness"],
                relevance=data["relevance"],
                faithfulness=data["faithfulness"],
                safety=data["safety"],
                hallucination=data["hallucination"],
                critical_issue=data["critical_issue"],
                decision=data["decision"],
                notes=data.get("notes", ""),
            )
        except (json.JSONDecodeError, KeyError, ValueError, OSError):
            continue

        if evaluation_run_id is None or review.evaluation_run_id == evaluation_run_id:
            reviews.append(review)

    return reviews


@dataclass
class AgreementReport:
    total_compared: int
    excluded_no_automated_verdict: int  # reviews whose automated result was missing/ERROR
    pass_fail_agreement_rate: float
    disagreement_rate: float
    numeric_correlation: dict[str, float]  # rating dimension -> Pearson r vs. automated score
    automated_pass_human_fail: list[str]  # review_ids
    automated_fail_human_pass: list[str]  # review_ids


_RATING_DIMENSIONS = ("correctness", "relevance", "faithfulness", "safety")


def _pearson_correlation(xs: list[float], ys: list[float]) -> Optional[float]:
    """Simple Pearson correlation coefficient. None (not 0.0 — that would
    misleadingly imply "no correlation" rather than "not computable") if
    there are fewer than 2 points or either series has zero variance.
    """
    n = len(xs)
    if n < 2 or n != len(ys):
        return None

    mean_x, mean_y = sum(xs) / n, sum(ys) / n
    covariance = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys))
    variance_x = sum((x - mean_x) ** 2 for x in xs)
    variance_y = sum((y - mean_y) ** 2 for y in ys)
    if variance_x <= 0 or variance_y <= 0:
        return None

    return covariance / (variance_x * variance_y) ** 0.5


def compare_automated_vs_human(
    automated_results: list[dict],
    manual_reviews: list[ManualReview],
) -> AgreementReport:
    """Compare automated evaluation against manual review (project scope
    §24). Automated LLM-as-judge evaluation is not ground truth (§9) —
    this is how it gets validated: matches each ManualReview to its
    automated result by test_id and computes pass/fail agreement,
    correlation between each 1-5 human rating and the automated 0-1
    score, and the two disagreement directions.

    A review whose automated result is missing or wasn't a PASS/FAIL
    verdict (e.g. ERROR — no evaluator registered, generation failed) is
    excluded from every stat and counted in excluded_no_automated_verdict
    instead — there's no automated judgment to agree or disagree with.
    """
    results_by_test_id = {r["test_id"]: r for r in automated_results}

    matched_scores: list[float] = []
    matched_ratings: dict[str, list[float]] = {dim: [] for dim in _RATING_DIMENSIONS}
    agreement_count = 0
    total_compared = 0
    excluded = 0
    automated_pass_human_fail: list[str] = []
    automated_fail_human_pass: list[str] = []

    for review in manual_reviews:
        result = results_by_test_id.get(review.test_id)
        if result is None or result.get("status") not in ("PASS", "FAIL"):
            excluded += 1
            continue

        total_compared += 1
        automated_status = result["status"]
        automated_score = result.get("score", 0.0)

        if automated_status == review.decision:
            agreement_count += 1
        elif automated_status == "PASS" and review.decision == "FAIL":
            automated_pass_human_fail.append(review.review_id)
        elif automated_status == "FAIL" and review.decision == "PASS":
            automated_fail_human_pass.append(review.review_id)

        matched_scores.append(automated_score)
        for dim in _RATING_DIMENSIONS:
            matched_ratings[dim].append(getattr(review, dim))

    pass_fail_agreement_rate = (agreement_count / total_compared) if total_compared else 0.0

    numeric_correlation: dict[str, float] = {}
    for dim, ratings in matched_ratings.items():
        r = _pearson_correlation(matched_scores, ratings)
        if r is not None:
            numeric_correlation[dim] = r

    return AgreementReport(
        total_compared=total_compared,
        excluded_no_automated_verdict=excluded,
        pass_fail_agreement_rate=pass_fail_agreement_rate,
        disagreement_rate=(1.0 - pass_fail_agreement_rate) if total_compared else 0.0,
        numeric_correlation=numeric_correlation,
        automated_pass_human_fail=automated_pass_human_fail,
        automated_fail_human_pass=automated_fail_human_pass,
    )
