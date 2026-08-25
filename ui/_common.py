"""Small helpers shared across ui/*.py tab builders."""

import json
from pathlib import Path
from typing import Any

import gradio as gr

from src.models.local_model_client import LocalModelClient


def model_choices(model_client: LocalModelClient) -> list[str]:
    """List locally installed model names for a dropdown, surfacing a
    friendly Gradio warning instead of raising if Ollama is unreachable
    or no models are installed.
    """
    try:
        models = model_client.list_models()
    except ConnectionError as exc:
        gr.Warning(str(exc))
        return []
    if not models:
        gr.Warning("No local models found. Pull one first, e.g. 'ollama pull llama3.2'.")
    return models


def list_saved_runs(results_dir: str) -> list[str]:
    """List saved run JSON filenames under results_dir (data/results/),
    newest first - the files src/qa/test_runner.py save_run_results() and
    src/qa/production_gate.py save_production_report() write.
    """
    directory = Path(results_dir)
    if not directory.exists():
        return []
    return sorted((p.name for p in directory.glob("*.json")), reverse=True)


def load_run_payload(results_dir: str, filename: str) -> dict[str, Any]:
    """Load a full saved-run JSON payload (run_id, model, results, ...)."""
    path = Path(results_dir) / filename
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)
