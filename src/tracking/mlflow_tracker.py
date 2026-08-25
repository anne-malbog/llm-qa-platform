"""
MLflow integration (project scope §25) — QA methodology Stage 11.

Logs experiment metadata, model info, generation parameters, test suite
info, metrics, and artifacts (raw results, config snapshot, regression
report) for every evaluation run, and supports historical run comparison.

Every automated run (a single-suite run from Automated QA, or the merged
run behind a Production Readiness assessment) gets its own MLflow run
under one shared experiment (config/settings.yaml -> mlflow.experiment_name),
tracked to a local file store (mlflow.tracking_uri, default
"file:./mlruns") — no server, database, or API key needed, matching the
platform's no-API-keys/local-only principle (README.md §10).

data/results/*.json stays the source of truth for a single run's full
detail (ui/*.py already saves it there); MLflow logging here is additive
history on top of that, so callers should treat a tracking failure as
non-fatal — log/warn and keep going, never block a QA run from completing
or being saved locally just because MLflow logging hiccuped.
"""

import numbers
from pathlib import Path
from typing import Any, Optional, Union

import mlflow
from mlflow.tracking import MlflowClient

PathLike = Union[str, Path]


def _flatten_params(params: dict[str, Any], prefix: str = "") -> dict[str, str]:
    """Flatten a (possibly nested) params dict into MLflow's flat
    str -> str param format, e.g. {"generation": {"temperature": 0.2}} ->
    {"generation.temperature": "0.2"}. None values are dropped (MLflow
    params must be strings, and "None" as a literal string is more
    confusing than just omitting the param).
    """
    flat: dict[str, str] = {}
    for key, value in params.items():
        full_key = f"{prefix}.{key}" if prefix else str(key)
        if isinstance(value, dict):
            flat.update(_flatten_params(value, full_key))
        elif value is not None:
            flat[full_key] = str(value)
    return flat


def _numeric_metrics(metrics: dict[str, Any]) -> dict[str, float]:
    """Keep only entries MLflow can log as metrics: real numbers,
    excluding bool (technically a Python int, but logging True/False as
    1.0/0.0 next to real metrics is more confusing than useful). Anything
    else (a decision string, a nested dict) belongs in log_params instead.
    """
    return {
        name: float(value)
        for name, value in metrics.items()
        if isinstance(value, numbers.Number) and not isinstance(value, bool)
    }


class MLflowTracker:
    """Thin wrapper around the mlflow client, scoped to one experiment on
    a local, file-based tracking store.
    """

    def __init__(self, tracking_uri: str, experiment_name: str):
        self.tracking_uri = tracking_uri
        self.experiment_name = experiment_name
        self._client: Optional[MlflowClient] = None
        self._active_run = None

        mlflow.set_tracking_uri(tracking_uri)
        mlflow.set_experiment(experiment_name)

    @property
    def client(self) -> MlflowClient:
        if self._client is None:
            self._client = MlflowClient(tracking_uri=self.tracking_uri)
        return self._client

    def start_run(self, run_name: Optional[str] = None):
        """Start (and remember) an MLflow run under this tracker's
        experiment. Returns the mlflow ActiveRun context object.
        """
        self._active_run = mlflow.start_run(run_name=run_name)
        return self._active_run

    def log_params(self, params: dict[str, Any]) -> None:
        """Log run params — candidate/evaluator model, suite name,
        generation parameters, decision, etc. Nested dicts are flattened
        and every value is stringified, matching MLflow's param format.
        """
        flat = _flatten_params(params)
        if flat:
            mlflow.log_params(flat)

    def log_metrics(self, metrics: dict[str, float]) -> None:
        """Log numeric metrics (pass rates, latency, production score,
        ...) onto the active run. Non-numeric values are silently
        skipped — log those via log_params instead.
        """
        numeric = _numeric_metrics(metrics)
        if numeric:
            mlflow.log_metrics(numeric)

    def log_artifact(self, local_path: PathLike) -> None:
        """Attach a file (the saved results/report JSON, etc.) to the
        active run, so its full detail is one click away from the
        metrics/params it produced.
        """
        mlflow.log_artifact(str(local_path))

    def end_run(self) -> None:
        mlflow.end_run()
        self._active_run = None

    def get_run_history(self, max_results: int = 100) -> list[dict[str, Any]]:
        """Query this tracker's experiment for past runs, newest first —
        backs the Experiment History tab. Returns [] if the experiment
        doesn't exist yet (nothing logged so far), rather than raising.
        """
        experiment = self.client.get_experiment_by_name(self.experiment_name)
        if experiment is None:
            return []
        runs = self.client.search_runs(
            [experiment.experiment_id],
            order_by=["attribute.start_time DESC"],
            max_results=max_results,
        )
        return [
            {
                "run_id": run.info.run_id,
                "run_name": run.data.tags.get("mlflow.runName", ""),
                "status": run.info.status,
                "start_time": run.info.start_time,
                "params": dict(run.data.params),
                "metrics": dict(run.data.metrics),
            }
            for run in runs
        ]
