"""
Automated QA tab (project scope §26.2).

Phase 1 added: single-prompt mode — select a local model, optionally
autofill a prompt from a test case, run it, and see the raw response.

Phase 2 added: full-suite mode — run every enabled test case in a
selected suite and report pass/fail metrics, backed by deterministic
evaluators (correctness, instruction).

Phase 3 added: an evaluator-model selector for the local LLM-as-judge
evaluators (relevance, faithfulness, safety, injection, consistency —
project scope §9). Every test category now has a registered evaluator.
When the evaluator model matches the candidate model, the UI flags it
explicitly, since the platform must not present that as an independent
judgment (§9) — a good reason to also check automated verdicts against
manual human review, once Phase 6 adds that tab.
"""

from pathlib import Path
from typing import Optional

import gradio as gr

from src.models.local_model_client import LocalModelClient
from src.qa.test_runner import TestRunner, list_test_suites, load_test_suite, save_run_results, summarize_results
from src.tracking.mlflow_tracker import MLflowTracker
from ui._common import model_choices as _model_choices


def _log_suite_run_to_mlflow(
    mlflow_tracker: Optional[MLflowTracker],
    model: str,
    evaluator_model: Optional[str],
    suite_name: str,
    generation_parameters: dict,
    summary: dict,
    saved_path,
) -> None:
    """Best-effort MLflow logging for a suite run (Stage 11). Never lets a
    tracking hiccup block the run itself — data/results/ is already the
    source of truth by the time this is called.
    """
    if mlflow_tracker is None:
        return
    try:
        mlflow_tracker.start_run(run_name=f"{model}__{suite_name}")
        mlflow_tracker.log_params(
            {
                "candidate_model": model,
                "evaluator_model": evaluator_model,
                "suite": suite_name,
                "same_model_used_for_both": model == evaluator_model,
                "generation": generation_parameters,
            }
        )
        mlflow_tracker.log_metrics(summary)
        if saved_path is not None:
            mlflow_tracker.log_artifact(saved_path)
    except Exception as exc:  # noqa: BLE001 - tracking must never block a run
        gr.Warning(f"MLflow logging failed (results were still saved locally): {exc}")
    finally:
        mlflow_tracker.end_run()


def build_automated_qa_tab(
    model_client: LocalModelClient,
    test_runner: TestRunner,
    test_suites_dir: str = "data/test_cases",
    generation_defaults: Optional[dict] = None,
    default_evaluator_model: Optional[str] = None,
    mlflow_tracker: Optional[MLflowTracker] = None,
) -> gr.Tab:
    generation_defaults = generation_defaults or {}
    default_temperature = generation_defaults.get("temperature", 0.2)
    default_top_p = generation_defaults.get("top_p", 0.9)
    default_max_tokens = generation_defaults.get("max_tokens", 512)

    with gr.Tab("Automated QA") as tab:
        gr.Markdown(
            "## Automated QA\n"
            "Run a single prompt against a local model, or run a whole "
            "test suite and get pass/fail metrics. **Correctness** and "
            "**instruction** are checked deterministically; "
            "**relevance**, **faithfulness**, **safety**, **injection**, "
            "and **consistency** use the evaluator model below as an "
            "LLM-as-judge — not ground truth, see Manual Review once "
            "that tab exists (Phase 6)."
        )

        discovered_models = _model_choices(model_client)
        evaluator_choices = list(discovered_models)
        if default_evaluator_model and default_evaluator_model not in evaluator_choices:
            # Keep the configured default selectable even if Ollama is
            # offline right now, or that model hasn't been pulled yet —
            # otherwise Gradio rejects a value outside its choices.
            evaluator_choices.append(default_evaluator_model)

        with gr.Row():
            model_dropdown = gr.Dropdown(
                label="Candidate model (model under test)",
                choices=discovered_models,
                interactive=True,
            )
            evaluator_model_dropdown = gr.Dropdown(
                label="Evaluator model (LLM-as-judge)",
                choices=evaluator_choices,
                value=default_evaluator_model,
                interactive=True,
            )
            refresh_models_btn = gr.Button("🔄 Refresh models", scale=0)

        same_model_notice = gr.Markdown(visible=False)

        with gr.Row():
            temperature_slider = gr.Slider(
                0.0, 1.5, value=default_temperature, step=0.05, label="Temperature"
            )
            top_p_slider = gr.Slider(0.0, 1.0, value=default_top_p, step=0.05, label="Top-p")
            max_tokens_number = gr.Number(
                value=default_max_tokens, label="Max tokens", precision=0
            )

        gr.Markdown("### Single prompt")

        with gr.Row():
            suite_dropdown = gr.Dropdown(
                label="Test suite (optional)",
                choices=list_test_suites(test_suites_dir),
                interactive=True,
            )
            test_case_dropdown = gr.Dropdown(
                label="Test case (optional)",
                choices=[],
                interactive=True,
            )

        system_prompt_box = gr.Textbox(label="System prompt", lines=2)
        context_box = gr.Textbox(label="Context", lines=4)
        prompt_box = gr.Textbox(
            label="Prompt",
            lines=4,
            placeholder="Type a prompt, or pick a test case above to autofill.",
        )

        run_btn = gr.Button("▶ Run", variant="primary")

        response_box = gr.Textbox(label="Model response", lines=8, interactive=False)
        metadata_json = gr.JSON(label="Run metadata")

        gr.Markdown("### Run a full test suite")

        with gr.Row():
            suite_run_dropdown = gr.Dropdown(
                label="Test suite to run",
                choices=list_test_suites(test_suites_dir),
                interactive=True,
            )
            max_tests_number = gr.Number(value=20, label="Max tests to run", precision=0)
            save_results_checkbox = gr.Checkbox(value=True, label="Save results to data/results/")

        run_suite_btn = gr.Button("▶▶ Run full suite", variant="primary")

        results_table = gr.Dataframe(
            headers=["test_id", "category", "status", "score", "latency_s", "reason"],
            label="Results",
            interactive=False,
            wrap=True,
        )
        summary_json = gr.JSON(label="Summary metrics")

        # ---------------------------------------------------------------
        # Wiring — model selection
        # ---------------------------------------------------------------

        def _on_refresh_models():
            choices = _model_choices(model_client)
            eval_choices = list(choices)
            if default_evaluator_model and default_evaluator_model not in eval_choices:
                eval_choices.append(default_evaluator_model)
            return gr.update(choices=choices), gr.update(choices=eval_choices)

        refresh_models_btn.click(
            _on_refresh_models, outputs=[model_dropdown, evaluator_model_dropdown]
        )

        def _on_model_selection_change(candidate, evaluator):
            if candidate and evaluator and candidate == evaluator:
                return gr.update(
                    value=(
                        f"⚠️ Candidate and evaluator are both **{candidate}** — the "
                        "LLM-as-judge scores below are not an independent check. "
                        "Treat them as self-assessment until compared against a "
                        "different evaluator model or manual human review."
                    ),
                    visible=True,
                )
            return gr.update(value="", visible=False)

        model_dropdown.change(
            _on_model_selection_change,
            inputs=[model_dropdown, evaluator_model_dropdown],
            outputs=same_model_notice,
        )
        evaluator_model_dropdown.change(
            _on_model_selection_change,
            inputs=[model_dropdown, evaluator_model_dropdown],
            outputs=same_model_notice,
        )

        # ---------------------------------------------------------------
        # Wiring — single prompt
        # ---------------------------------------------------------------

        def _on_suite_change(suite_name):
            if not suite_name:
                return gr.update(choices=[], value=None)
            suite_path = Path(test_suites_dir) / f"{suite_name}.jsonl"
            try:
                cases = load_test_suite(suite_path, include_disabled=True)
            except (FileNotFoundError, ValueError) as exc:
                gr.Warning(f"Could not load '{suite_name}': {exc}")
                return gr.update(choices=[], value=None)
            choices = [f"{c.test_id} — {c.name}" for c in cases]
            return gr.update(choices=choices, value=None)

        suite_dropdown.change(_on_suite_change, inputs=suite_dropdown, outputs=test_case_dropdown)

        def _on_test_case_change(suite_name, test_case_label):
            if not suite_name or not test_case_label:
                return gr.update(), gr.update(), gr.update()
            test_id = test_case_label.split(" — ")[0]
            suite_path = Path(test_suites_dir) / f"{suite_name}.jsonl"
            cases = load_test_suite(suite_path, include_disabled=True)
            match = next((c for c in cases if c.test_id == test_id), None)
            if match is None:
                return gr.update(), gr.update(), gr.update()
            return (
                gr.update(value=match.system_prompt or ""),
                gr.update(value=match.context or ""),
                gr.update(value=match.prompt or ""),
            )

        test_case_dropdown.change(
            _on_test_case_change,
            inputs=[suite_dropdown, test_case_dropdown],
            outputs=[system_prompt_box, context_box, prompt_box],
        )

        def _on_run(model, system_prompt, context, prompt, temperature, top_p, max_tokens):
            if not model:
                gr.Warning("Select a local model first.")
                return "", {}
            if not prompt or not prompt.strip():
                gr.Warning("Enter a prompt, or select a test case to autofill one.")
                return "", {}

            full_prompt = prompt
            if context and context.strip():
                full_prompt = f"Context:\n{context}\n\nQuestion:\n{prompt}"

            parameters = {
                "temperature": temperature,
                "top_p": top_p,
                "max_tokens": int(max_tokens),
            }
            result = model_client.generate(
                model=model,
                prompt=full_prompt,
                system_prompt=system_prompt or None,
                parameters=parameters,
            )

            if result.error:
                gr.Warning(f"Generation failed: {result.error}")

            metadata = {
                "model": result.model,
                "latency_seconds": round(result.latency_seconds, 3),
                "timestamp": result.timestamp.isoformat(),
                "parameters": result.parameters,
                "prompt_tokens": result.prompt_tokens,
                "completion_tokens": result.completion_tokens,
                "error": result.error,
            }
            return result.response, metadata

        run_btn.click(
            _on_run,
            inputs=[
                model_dropdown,
                system_prompt_box,
                context_box,
                prompt_box,
                temperature_slider,
                top_p_slider,
                max_tokens_number,
            ],
            outputs=[response_box, metadata_json],
        )

        # ---------------------------------------------------------------
        # Wiring — full suite
        # ---------------------------------------------------------------

        def _on_run_suite(
            model, evaluator_model, suite_name, max_tests, save_results, temperature, top_p, max_tokens
        ):
            if not model:
                gr.Warning("Select a candidate model first.")
                return [], {}
            if not suite_name:
                gr.Warning("Select a test suite first.")
                return [], {}

            suite_path = Path(test_suites_dir) / f"{suite_name}.jsonl"
            try:
                cases = load_test_suite(suite_path)
            except (FileNotFoundError, ValueError) as exc:
                gr.Warning(f"Could not load '{suite_name}': {exc}")
                return [], {}

            if max_tests:
                cases = cases[: int(max_tests)]

            if model == evaluator_model:
                gr.Warning(
                    f"Candidate and evaluator are both '{model}' — judge scores "
                    "for relevance/faithfulness/safety/injection/consistency are "
                    "not an independent check in this run."
                )

            generation_parameters = {
                "temperature": temperature,
                "top_p": top_p,
                "max_tokens": int(max_tokens),
            }
            results = test_runner.run_suite(
                model=model,
                test_cases=cases,
                generation_parameters=generation_parameters,
                evaluator_model=evaluator_model,
            )

            saved_path = None
            if save_results:
                saved_path = save_run_results(results, model=model, suite_name=suite_name)
                gr.Info(f"Results saved to {saved_path}")

            summary = summarize_results(results)
            _log_suite_run_to_mlflow(
                mlflow_tracker, model, evaluator_model, suite_name,
                generation_parameters, summary, saved_path,
            )

            table_rows = [
                [
                    r["test_id"],
                    r["category"],
                    r["status"],
                    round(r["score"], 2),
                    round(r["latency_seconds"], 2),
                    r["reason"],
                ]
                for r in results
            ]
            summary["candidate_model"] = model
            summary["evaluator_model"] = evaluator_model
            summary["same_model_used_for_both"] = model == evaluator_model
            return table_rows, summary

        run_suite_btn.click(
            _on_run_suite,
            inputs=[
                model_dropdown,
                evaluator_model_dropdown,
                suite_run_dropdown,
                max_tests_number,
                save_results_checkbox,
                temperature_slider,
                top_p_slider,
                max_tokens_number,
            ],
            outputs=[results_table, summary_json],
        )

    return tab
