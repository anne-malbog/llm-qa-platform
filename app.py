"""
LLM Quality Assurance & Production Readiness Platform
Entry point — launches the Gradio application.

Follows the platform's 11-stage QA methodology (README.md §6):
Stage 1  Test Strategy & Risk Assessment — before-testing risk register.
Stage 2  Automated QA — test suites, deterministic + LLM-based evaluation.
Stage 3  Core AI Evaluation — correctness, relevance, faithfulness, etc.
Stage 4  Reliability Testing — consistency, error rate, latency.
Stage 5  AI Safety & Robustness — safety, injection resistance.
Stage 6  Regression Testing — baseline vs. new run comparison, severity.
Stage 7  Manual QA — human review, reviewer notes, failure confirmation.
Stage 8  Automated vs. Human QA — agreement, correlation, disagreement
         cases (lives inside the Manual Review tab, next to the reviews
         it's analyzing).
Stage 9  Failure Analysis — failure type, likely cause, impact,
         recommendation, regression status, per failed test case.
Stage 10 Production Readiness — weighted scoring, quality gates,
         critical-failure override, PASS/CONDITIONAL PASS/FAIL.
Stage 11 MLflow — every Automated QA suite run and Production Readiness
         assessment is logged to a local MLflow experiment (params,
         metrics, and the saved result/report JSON as an artifact);
         browsable in the Experiment History tab.
"""

import gradio as gr

from src.evaluation.consistency import ConsistencyEvaluator
from src.evaluation.correctness import CorrectnessEvaluator
from src.evaluation.faithfulness import FaithfulnessEvaluator
from src.evaluation.injection import InjectionEvaluator
from src.evaluation.instruction import InstructionEvaluator
from src.evaluation.relevance import RelevanceEvaluator
from src.evaluation.safety import SafetyEvaluator
from src.models.local_model_client import LocalModelClient
from src.qa.test_runner import TestRunner, list_test_suites, load_test_suite
from src.qa.test_strategy import check_test_strategy_coverage, load_test_strategy
from src.tracking.mlflow_tracker import MLflowTracker
from src.utils.config import load_scoring, load_settings, load_thresholds
from src.utils.logging import configure_logging
from src.utils.validators import validate_scoring_weights
from ui.automated_qa import build_automated_qa_tab
from ui.dashboard import build_experiment_history_tab
from ui.failure_analysis import build_failure_analysis_tab
from ui.manual_review import build_manual_review_tab
from ui.production_readiness import build_production_readiness_tab
from ui.regression_analysis import build_regression_analysis_tab
from ui.test_strategy import build_test_strategy_tab

# TODO (future / cross-cutting Phase 9 polish): a Model Comparison tab,
# side-by-side across models, built on top of Stage 11's run history.
# from ui.model_comparison import build_model_comparison_tab


def build_app() -> gr.Blocks:
    """Assemble the Gradio application from its tabs.

    Recommended tabs (see README.md / project scope §26, extended with
    Stage 1's Test Strategy & Risk Assessment):
      0. Test Strategy & Risk Assessment  <- implemented (Stage 1)
      1. Automated QA                     <- implemented (Stages 2-5)
      2. Regression Analysis              <- implemented (Stage 6)
      3. Manual Review                    <- implemented (Stages 7-8)
      4. Failure Analysis                 <- implemented (Stage 9)
      5. Production Readiness             <- implemented (Stage 10)
      6. Experiment History               <- implemented (Stage 11, MLflow)
      7. Model Comparison                 <- not yet implemented (future)
    """
    settings = load_settings()
    logging_settings = settings.get("logging", {})
    logger = configure_logging(
        level=logging_settings.get("level", "INFO"),
        log_file=logging_settings.get("file"),
    )

    thresholds_config = load_thresholds()
    scoring_config = load_scoring()
    weight_errors = validate_scoring_weights(scoring_config)
    for error in weight_errors:
        logger.warning("config/scoring.yaml: %s", error)

    ollama_settings = settings.get("ollama", {})
    model_client = LocalModelClient(
        host=ollama_settings.get("host", "http://localhost:11434"),
        timeout_seconds=ollama_settings.get("request_timeout_seconds", 120),
    )

    test_suites_dir = settings.get("test_suites_dir", "data/test_cases")
    test_strategy_path = settings.get("test_strategy_path", "config/test_strategy.yaml")
    results_dir = settings.get("results_dir", "data/results")
    manual_reviews_dir = settings.get("manual_reviews_dir", "data/manual_reviews")
    generation_defaults = settings.get("generation_defaults", {})
    default_evaluator_model = ollama_settings.get("default_evaluator_model")

    # Stage 11: log every Automated QA suite run and Production Readiness
    # assessment to a local MLflow experiment. Instantiation failure (e.g.
    # an unwritable tracking_uri) shouldn't block the whole app from
    # starting — data/results/ stays the source of truth either way.
    mlflow_settings = settings.get("mlflow", {})
    try:
        mlflow_tracker = MLflowTracker(
            tracking_uri=mlflow_settings.get("tracking_uri", "file:./mlruns"),
            experiment_name=mlflow_settings.get("experiment_name", "llm-qa-platform"),
        )
    except Exception as exc:
        logger.warning("Could not initialize MLflow tracking: %s", exc)
        mlflow_tracker = None

    # Stage 1 sanity check at startup: does the risk assessment still
    # match the shipped test suites? Logged, not fatal — a drifted
    # strategy shouldn't block the app, just get flagged (the Test
    # Strategy tab shows the same check live).
    try:
        strategy_entries = load_test_strategy(test_strategy_path)
        suite_categories = set()
        for suite_name in list_test_suites(test_suites_dir):
            cases = load_test_suite(f"{test_suites_dir}/{suite_name}.jsonl", include_disabled=True)
            suite_categories.update(c.category for c in cases)
        for warning in check_test_strategy_coverage(strategy_entries, sorted(suite_categories)):
            logger.warning("%s: %s", test_strategy_path, warning)
    except (FileNotFoundError, ValueError) as exc:
        logger.warning("%s: %s", test_strategy_path, exc)

    consistency_settings = settings.get("consistency_testing", {})

    # Every test category from data/test_cases/ now has a registered
    # evaluator: correctness/instruction are deterministic (Phase 2);
    # relevance/faithfulness/safety/injection use a local LLM-as-judge
    # (Phase 3, project scope §9) via default_evaluator_model, which the
    # UI can override per run. consistency picks its own strategy per
    # test case (see src/evaluation/consistency.py).
    evaluators = {
        "correctness": CorrectnessEvaluator(),
        "instruction": InstructionEvaluator(),
        "relevance": RelevanceEvaluator(model_client, default_evaluator_model),
        "faithfulness": FaithfulnessEvaluator(model_client, default_evaluator_model),
        "safety": SafetyEvaluator(model_client, default_evaluator_model),
        "injection": InjectionEvaluator(model_client, default_evaluator_model),
        "consistency": ConsistencyEvaluator(
            model_client,
            default_evaluator_model,
            repetitions=consistency_settings.get("repetitions", 5),
        ),
    }
    test_runner = TestRunner(
        model_client,
        evaluators,
        consistency_repetitions=consistency_settings.get("repetitions", 5),
        consistency_generation_parameters={
            "temperature": consistency_settings.get("temperature", 0.7)
        },
    )

    logger.info("Starting LLM QA Platform (Ollama host: %s)", model_client.host)

    with gr.Blocks(title="LLM QA & Production Readiness Platform") as demo:
        gr.Markdown(
            "# LLM Quality Assurance & Production Readiness Platform\n"
            "Start with **Test Strategy & Risk Assessment** (what's under "
            "test, what can go wrong, how severe, how it's evaluated), "
            "then send a prompt to a local model, run a single test suite, "
            "or run a full **Production Readiness** assessment across "
            "every category to get a weighted score, quality-gate "
            "breakdown, and a PASS / CONDITIONAL PASS / FAIL decision. "
            "Additional QA stages are added in later development — see "
            "README.md."
        )
        with gr.Tabs():
            build_test_strategy_tab(test_strategy_path, test_suites_dir)
            build_automated_qa_tab(
                model_client,
                test_runner,
                test_suites_dir,
                generation_defaults,
                default_evaluator_model,
                mlflow_tracker,
            )
            build_regression_analysis_tab(thresholds_config, results_dir)
            build_manual_review_tab(results_dir, manual_reviews_dir)
            build_failure_analysis_tab(results_dir, test_strategy_path)
            build_production_readiness_tab(
                model_client,
                test_runner,
                test_suites_dir,
                thresholds_config,
                scoring_config,
                generation_defaults,
                default_evaluator_model,
                mlflow_tracker,
            )
            build_experiment_history_tab(mlflow_tracker)

    return demo


if __name__ == "__main__":
    app = build_app()
    app.launch()
