"""
Regression Analysis tab (project scope §26.6, §19) — QA methodology
Stage 6.

Select a baseline run and a comparison run (both saved JSON files from
Automated QA / Production Readiness, under data/results/); display
metric changes, detected regressions, severity, and affected
categories.
"""

import json
from typing import Any

import gradio as gr

from src.qa.regression import detect_regressions
from src.qa.test_runner import compute_metrics
from ui._common import list_saved_runs as _list_saved_runs
from ui._common import load_run_payload


def build_regression_analysis_tab(
    thresholds_config: dict[str, Any], results_dir: str = "data/results"
) -> gr.Tab:
    with gr.Tab("Regression Analysis") as tab:
        gr.Markdown(
            "## Regression Analysis\n"
            "Compare a **baseline** run against a **new** run — a "
            "different model, version, generation config, or system "
            "prompt — and detect meaningful regressions per the "
            "configured thresholds (`config/thresholds.yaml` "
            "regression_thresholds). Runs come from files saved by "
            f"Automated QA / Production Readiness in `{results_dir}/` — "
            "run and save at least two before comparing here."
        )

        with gr.Row():
            baseline_dropdown = gr.Dropdown(
                label="Baseline run", choices=_list_saved_runs(results_dir), interactive=True
            )
            new_run_dropdown = gr.Dropdown(
                label="New run", choices=_list_saved_runs(results_dir), interactive=True
            )
            refresh_btn = gr.Button("🔄 Refresh runs", scale=0)

        compare_btn = gr.Button("▶ Compare runs", variant="primary")

        summary_markdown = gr.Markdown()
        deltas_table = gr.Dataframe(
            headers=["metric", "baseline", "new", "change", "severity"],
            label="All tracked metrics",
            interactive=False,
            wrap=True,
        )
        affected_markdown = gr.Markdown()

        # ---------------------------------------------------------------
        # Wiring
        # ---------------------------------------------------------------

        def _on_refresh():
            choices = _list_saved_runs(results_dir)
            return gr.update(choices=choices), gr.update(choices=choices)

        refresh_btn.click(_on_refresh, outputs=[baseline_dropdown, new_run_dropdown])

        def _on_compare(baseline_file, new_file):
            if not baseline_file or not new_file:
                gr.Warning("Select both a baseline and a new run.")
                return "", [], ""
            if baseline_file == new_file:
                gr.Warning("Baseline and new run are the same file — comparing it to itself.")

            try:
                baseline_results = load_run_payload(results_dir, baseline_file).get("results", [])
                new_results = load_run_payload(results_dir, new_file).get("results", [])
            except (OSError, json.JSONDecodeError) as exc:
                gr.Warning(f"Could not load a run file: {exc}")
                return "", [], ""

            baseline_metrics = compute_metrics(baseline_results, thresholds_config)
            new_metrics = compute_metrics(new_results, thresholds_config)
            report = detect_regressions(
                baseline_metrics, new_metrics, thresholds_config.get("regression_thresholds", {})
            )

            rows = [
                [
                    d.metric,
                    round(d.baseline_value, 3),
                    round(d.new_value, 3),
                    f"{d.change:+.1%}" if d.is_relative else f"{d.change:+.3f}",
                    d.severity.value if d.severity else "—",
                ]
                for d in report.deltas
            ]

            if report.regressions:
                affected = sorted({d.metric for d in report.regressions})
                affected_text = "### ⚠️ Affected categories/metrics\n" + ", ".join(
                    f"`{m}`" for m in affected
                )
            else:
                affected_text = "### ✅ No affected categories"

            return report.summary, rows, affected_text

        compare_btn.click(
            _on_compare,
            inputs=[baseline_dropdown, new_run_dropdown],
            outputs=[summary_markdown, deltas_table, affected_markdown],
        )

    return tab
