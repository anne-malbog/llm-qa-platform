"""
Failure Analysis tab — QA methodology Stage 9.

Turns every FAIL/ERROR in a saved run into a structured finding: failure
type, likely cause, severity, impact (from Stage 1's risk register), a
recommendation, and — if a baseline run is picked — whether the failure
is NEW or PRE_EXISTING (cross-checked against Stage 6's regression
logic). A triage aid, not a substitute for reading the actual response.
"""

from typing import Any

import gradio as gr

from src.qa.failure_analysis import analyze_failures, summarize_findings
from src.qa.test_strategy import load_test_strategy
from ui._common import list_saved_runs, load_run_payload

_FINDINGS_HEADERS = [
    "test_id",
    "severity",
    "status",
    "failure_type",
    "likely_cause",
    "impact",
    "recommendation",
    "regression_status",
]


def build_failure_analysis_tab(
    results_dir: str = "data/results",
    test_strategy_path: str = "config/test_strategy.yaml",
) -> gr.Tab:
    with gr.Tab("Failure Analysis") as tab:
        gr.Markdown(
            "## Failure Analysis\n"
            "Turns every FAIL/ERROR from a saved run into a structured "
            "finding: failure type, likely cause, severity, impact (from "
            "Stage 1's risk assessment), a recommendation, and — if you "
            "pick a baseline run — whether it's NEW or PRE_EXISTING "
            "(via Stage 6's regression logic). A triage aid, not a "
            "substitute for reading the actual response."
        )

        with gr.Row():
            run_dropdown = gr.Dropdown(
                label="Run to analyze", choices=list_saved_runs(results_dir), interactive=True
            )
            baseline_dropdown = gr.Dropdown(
                label="Baseline run (optional — for regression status)",
                choices=[""] + list_saved_runs(results_dir),
                interactive=True,
            )
            refresh_btn = gr.Button("🔄 Refresh runs", scale=0)

        analyze_btn = gr.Button("🔍 Analyze failures", variant="primary")

        summary_markdown = gr.Markdown()
        findings_table = gr.Dataframe(
            headers=_FINDINGS_HEADERS,
            label="Findings (worst severity first)",
            interactive=False,
            wrap=True,
        )

        # ---------------------------------------------------------------
        # Wiring
        # ---------------------------------------------------------------

        def _on_refresh():
            choices = list_saved_runs(results_dir)
            return gr.update(choices=choices), gr.update(choices=[""] + choices)

        refresh_btn.click(_on_refresh, outputs=[run_dropdown, baseline_dropdown])

        def _on_analyze(run_file, baseline_file):
            if not run_file:
                gr.Warning("Select a run to analyze.")
                return "", []

            try:
                payload = load_run_payload(results_dir, run_file)
            except (OSError, ValueError) as exc:
                gr.Warning(f"Could not load '{run_file}': {exc}")
                return "", []

            baseline_results = None
            if baseline_file:
                try:
                    baseline_results = load_run_payload(results_dir, baseline_file).get("results", [])
                except (OSError, ValueError) as exc:
                    gr.Warning(f"Could not load baseline '{baseline_file}': {exc}")

            try:
                strategy_entries = load_test_strategy(test_strategy_path)
            except (FileNotFoundError, ValueError) as exc:
                gr.Warning(f"Could not load test strategy: {exc}")
                strategy_entries = []

            findings = analyze_failures(payload.get("results", []), strategy_entries, baseline_results)

            if not findings:
                return "✅ No failures found in this run.", []

            summary: dict[str, Any] = summarize_findings(findings)
            summary_text = (
                f"**{summary['total_findings']} finding(s).**  \n"
                f"By severity: {summary['by_severity']}.  \n"
                f"By category: {summary['by_category']}."
            )
            if baseline_file:
                summary_text += f"  \nBy regression status: {summary['by_regression_status']}."

            rows = [
                [
                    f.test_id,
                    f.severity,
                    f.status,
                    f.failure_type,
                    f.likely_cause,
                    f.impact,
                    f.recommendation,
                    f.regression_status,
                ]
                for f in findings
            ]
            return summary_text, rows

        analyze_btn.click(
            _on_analyze,
            inputs=[run_dropdown, baseline_dropdown],
            outputs=[summary_markdown, findings_table],
        )

    return tab
