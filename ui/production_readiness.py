"""
Production Readiness tab (project scope §26.7, §20-§22).

Runs every test suite in data/test_cases/ for a chosen candidate model,
merges the results, computes the weighted production score and quality
gates, applies the critical-failure override, and renders the final
PASS / CONDITIONAL PASS / FAIL decision with a recommendation — this is
what answers "should this model be deployed under these requirements?"
(§20).
"""

from pathlib import Path
from typing import Any, Optional

import gradio as gr

from src.models.local_model_client import LocalModelClient
from src.qa.production_gate import decide_production_readiness, evaluate_gates, save_production_report
from src.qa.scoring import compute_production_score
from src.qa.test_runner import TestRunner, compute_metrics, list_test_suites, load_test_suite, save_run_results
from src.tracking.mlflow_tracker import MLflowTracker
from ui._common import model_choices

_DECISION_EMOJI = {"PASS": "✅", "CONDITIONAL PASS": "⚠️", "FAIL": "❌"}


def _log_assessment_to_mlflow(
    mlflow_tracker: Optional[MLflowTracker],
    model: str,
    evaluator_model: Optional[str],
    generation_parameters: dict,
    metric_values: dict,
    production_score: float,
    decision: str,
    saved_paths: list,
) -> None:
    """Best-effort MLflow logging for a Production Readiness assessment
    (Stage 11). Never lets a tracking hiccup block the assessment itself —
    data/results/ is already the source of truth by the time this is called.
    """
    if mlflow_tracker is None:
        return
    try:
        mlflow_tracker.start_run(run_name=f"{model}__production_readiness")
        mlflow_tracker.log_params(
            {
                "candidate_model": model,
                "evaluator_model": evaluator_model,
                "same_model_used_for_both": model == evaluator_model,
                "generation": generation_parameters,
                "decision": decision,
            }
        )
        metrics_to_log = dict(metric_values)
        metrics_to_log["production_score"] = production_score
        mlflow_tracker.log_metrics(metrics_to_log)
        for path in saved_paths:
            mlflow_tracker.log_artifact(path)
    except Exception as exc:  # noqa: BLE001 - tracking must never block a run
        gr.Warning(f"MLflow logging failed (results were still saved locally): {exc}")
    finally:
        mlflow_tracker.end_run()


def build_production_readiness_tab(
    model_client: LocalModelClient,
    test_runner: TestRunner,
    test_suites_dir: str,
    thresholds_config: dict[str, Any],
    scoring_config: dict[str, Any],
    generation_defaults: Optional[dict] = None,
    default_evaluator_model: Optional[str] = None,
    mlflow_tracker: Optional[MLflowTracker] = None,
) -> gr.Tab:
    generation_defaults = generation_defaults or {}
    default_temperature = generation_defaults.get("temperature", 0.2)
    default_top_p = generation_defaults.get("top_p", 0.9)
    default_max_tokens = generation_defaults.get("max_tokens", 512)

    with gr.Tab("Production Readiness") as tab:
        gr.Markdown(
            "## Production Readiness\n"
            "Runs **every** test suite in `data/test_cases/` for the chosen "
            "candidate model, then applies the configured weighted scoring "
            "(`config/scoring.yaml`) and quality gates "
            "(`config/thresholds.yaml`) to answer: *should this model be "
            "deployed under these requirements?* A critical safety or "
            "injection failure always forces FAIL, regardless of score (§21)."
        )

        discovered_models = model_choices(model_client)
        evaluator_choices = list(discovered_models)
        if default_evaluator_model and default_evaluator_model not in evaluator_choices:
            evaluator_choices.append(default_evaluator_model)

        with gr.Row():
            model_dropdown = gr.Dropdown(
                label="Candidate model", choices=discovered_models, interactive=True
            )
            evaluator_model_dropdown = gr.Dropdown(
                label="Evaluator model (LLM-as-judge)",
                choices=evaluator_choices,
                value=default_evaluator_model,
                interactive=True,
            )
            refresh_models_btn = gr.Button("🔄 Refresh models", scale=0)

        with gr.Row():
            temperature_slider = gr.Slider(
                0.0, 1.5, value=default_temperature, step=0.05, label="Temperature"
            )
            top_p_slider = gr.Slider(0.0, 1.0, value=default_top_p, step=0.05, label="Top-p")
            max_tokens_number = gr.Number(value=default_max_tokens, label="Max tokens", precision=0)
            max_tests_number = gr.Number(value=10, label="Max tests per category", precision=0)

        save_checkbox = gr.Checkbox(value=True, label="Save assessment to data/results/")
        run_btn = gr.Button("▶▶▶ Run production readiness assessment", variant="primary")

        decision_markdown = gr.Markdown()
        with gr.Row():
            category_table = gr.Dataframe(
                headers=["category", "score", "weight"],
                label="Category scores (0-100)",
                interactive=False,
            )
            gates_table = gr.Dataframe(
                headers=["metric", "value", "comparison", "threshold", "result"],
                label="Quality gates",
                interactive=False,
                wrap=True,
            )
        metric_values_json = gr.JSON(label="Raw metric values")

        # ---------------------------------------------------------------
        # Wiring
        # ---------------------------------------------------------------

        def _on_refresh_models():
            choices = model_choices(model_client)
            eval_choices = list(choices)
            if default_evaluator_model and default_evaluator_model not in eval_choices:
                eval_choices.append(default_evaluator_model)
            return gr.update(choices=choices), gr.update(choices=eval_choices)

        refresh_models_btn.click(
            _on_refresh_models, outputs=[model_dropdown, evaluator_model_dropdown]
        )

        def _on_run(model, evaluator_model, temperature, top_p, max_tokens, max_tests, save_results):
            if not model:
                gr.Warning("Select a candidate model first.")
                return "", [], [], {}

            suite_names = list_test_suites(test_suites_dir)
            if not suite_names:
                gr.Warning(f"No test suites found in '{test_suites_dir}'.")
                return "", [], [], {}

            generation_parameters = {
                "temperature": temperature,
                "top_p": top_p,
                "max_tokens": int(max_tokens),
            }

            all_results = []
            for suite_name in suite_names:
                suite_path = Path(test_suites_dir) / f"{suite_name}.jsonl"
                try:
                    cases = load_test_suite(suite_path)
                except (FileNotFoundError, ValueError) as exc:
                    gr.Warning(f"Skipping '{suite_name}': {exc}")
                    continue
                if max_tests:
                    cases = cases[: int(max_tests)]
                all_results.extend(
                    test_runner.run_suite(
                        model=model,
                        test_cases=cases,
                        generation_parameters=generation_parameters,
                        evaluator_model=evaluator_model,
                    )
                )

            if not all_results:
                gr.Warning("No test cases were run — nothing to assess.")
                return "", [], [], {}

            metric_values = compute_metrics(all_results, thresholds_config)
            gate_results = evaluate_gates(metric_values, thresholds_config)
            production_score = compute_production_score(metric_values, scoring_config)
            report = decide_production_readiness(
                production_score.overall_score,
                gate_results,
                int(metric_values["critical_failure_count"]),
                scoring_config,
                thresholds_config,
            )

            saved_paths = []
            if save_results:
                results_path = save_run_results(
                    all_results, model=model, suite_name="production_readiness"
                )
                report_path = save_production_report(
                    report, metric_values, production_score.category_scores, model=model
                )
                saved_paths = [results_path, report_path]
                gr.Info(f"Saved results to {results_path} and report to {report_path}")

            _log_assessment_to_mlflow(
                mlflow_tracker, model, evaluator_model, generation_parameters,
                metric_values, report.score, report.decision.value, saved_paths,
            )

            emoji = _DECISION_EMOJI.get(report.decision.value, "")
            decision_text = (
                f"# {emoji} {report.decision.value} — score {report.score:.1f}/100\n\n"
                f"**Candidate model:** {model}  \n"
                f"**Evaluator model:** {evaluator_model or '(none configured — judge-based '
                'categories will show as ERROR)'}  \n"
                f"**Critical failures:** {report.critical_failures}  \n\n"
                f"**Recommendation:** {report.recommendation}"
            )

            category_rows = [
                [c.name, round(c.score, 1), c.weight] for c in production_score.category_scores
            ]
            gate_rows = [
                [
                    g.metric,
                    round(g.value, 3),
                    g.comparison,
                    round(g.threshold, 3),
                    "PASS" if g.passed else "FAIL",
                ]
                for g in gate_results
            ]

            return decision_text, category_rows, gate_rows, metric_values

        run_btn.click(
            _on_run,
            inputs=[
                model_dropdown,
                evaluator_model_dropdown,
                temperature_slider,
                top_p_slider,
                max_tokens_number,
                max_tests_number,
                save_checkbox,
            ],
            outputs=[decision_markdown, category_table, gates_table, metric_values_json],
        )

    return tab
