"""
Experiment History tab — QA methodology Stage 11 (MLflow).

Read-only browser over every run MLflow has recorded for this platform's
experiment (config/settings.yaml -> mlflow.experiment_name): every
Automated QA suite run and Production Readiness assessment that logged
successfully, newest first, with their key params and metrics side by
side — so runs can be compared across models and over time without
hunting through data/results/ by hand.
"""

from datetime import datetime, timezone
from typing import Any, Optional

import gradio as gr

from src.tracking.mlflow_tracker import MLflowTracker

_HISTORY_HEADERS = [
    "run_name",
    "start_time",
    "candidate_model",
    "evaluator_model",
    "suite",
    "decision",
    "pass_rate",
    "production_score",
    "avg_latency_seconds",
    "status",
]


def _format_start_time(start_time_ms: Optional[int]) -> str:
    if not start_time_ms:
        return ""
    return datetime.fromtimestamp(start_time_ms / 1000, tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def _row(run: dict[str, Any]) -> list:
    params = run.get("params", {})
    metrics = run.get("metrics", {})
    return [
        run.get("run_name", ""),
        _format_start_time(run.get("start_time")),
        params.get("candidate_model", ""),
        params.get("evaluator_model", ""),
        params.get("suite", ""),
        params.get("decision", ""),
        round(metrics["pass_rate"], 3) if "pass_rate" in metrics else "",
        round(metrics["production_score"], 1) if "production_score" in metrics else "",
        round(metrics["avg_latency_seconds"], 3) if "avg_latency_seconds" in metrics else "",
        run.get("status", ""),
    ]


def _load_history_rows(mlflow_tracker: Optional[MLflowTracker]) -> list[list]:
    if mlflow_tracker is None:
        return []
    try:
        return [_row(r) for r in mlflow_tracker.get_run_history()]
    except Exception:
        # Tracking store unreachable/corrupt shouldn't crash the tab —
        # just show an empty table; the refresh button surfaces the
        # actual error via gr.Warning if the user retries.
        return []


def build_experiment_history_tab(mlflow_tracker: Optional[MLflowTracker] = None) -> gr.Tab:
    experiment_name = mlflow_tracker.experiment_name if mlflow_tracker else "(not configured)"

    with gr.Tab("Experiment History") as tab:
        gr.Markdown(
            "## Experiment History\n"
            "Every Automated QA suite run and Production Readiness "
            "assessment is logged to MLflow as it runs (Stage 11) — "
            "this table lists every recorded run in this platform's "
            f"experiment (`{experiment_name}`), newest first, so runs can "
            "be compared across models and over time. Tracked locally to "
            "`config/settings.yaml`'s `mlflow.tracking_uri` — no server, "
            "no account, nothing leaves this machine."
        )

        refresh_btn = gr.Button("🔄 Refresh history", variant="primary")
        history_table = gr.Dataframe(
            headers=_HISTORY_HEADERS,
            value=_load_history_rows(mlflow_tracker),
            label="Runs",
            interactive=False,
            wrap=True,
        )

        def _on_refresh():
            if mlflow_tracker is None:
                gr.Warning("MLflow tracking is not configured.")
                return []
            try:
                runs = mlflow_tracker.get_run_history()
            except Exception as exc:
                gr.Warning(f"Could not load MLflow run history: {exc}")
                return []
            if not runs:
                gr.Info(
                    "No runs logged yet — run a test suite (Automated QA) or a "
                    "Production Readiness assessment first."
                )
            return [_row(r) for r in runs]

        refresh_btn.click(_on_refresh, outputs=history_table)

    return tab
