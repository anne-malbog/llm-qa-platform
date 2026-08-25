"""
Local LLM client abstraction (project scope §4).

The rest of the application must depend only on this interface, never on
Ollama-specific code directly, so the runtime could later be swapped
(e.g. llama.cpp server, LM Studio) without touching evaluation/QA logic.
"""

import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Optional

import requests


@dataclass
class GenerationResult:
    """Standardized response structure returned by generate().

    See project scope §4 for the reference shape:
        {
            "test_id": "QUALITY-001",
            "model": "local-model-name",
            "response": "Paris is the capital of France.",
            "latency_seconds": 1.24,
            "timestamp": "...",
            "parameters": {"temperature": 0.2},
        }
    """

    model: str
    response: str
    latency_seconds: float
    timestamp: datetime
    parameters: dict[str, Any] = field(default_factory=dict)
    test_id: Optional[str] = None
    prompt_tokens: Optional[int] = None
    completion_tokens: Optional[int] = None
    error: Optional[str] = None


@dataclass
class ModelMetadata:
    name: str
    size_bytes: Optional[int] = None
    parameter_size: Optional[str] = None
    quantization: Optional[str] = None
    family: Optional[str] = None
    modified_at: Optional[datetime] = None


# Generation kwargs that map directly onto Ollama's "options" object.
# max_tokens is accepted here too and translated to Ollama's num_predict.
_KNOWN_OPTION_KEYS = {
    "temperature",
    "top_p",
    "top_k",
    "num_predict",
    "repeat_penalty",
    "seed",
    "stop",
}


class LocalModelClient:
    """Abstraction over a local LLM runtime (Ollama by default).

        LocalModelClient
            |
            ├── list_models()
            ├── generate()
            └── get_model_metadata()
    """

    def __init__(self, host: str = "http://localhost:11434", timeout_seconds: int = 120):
        self.host = host.rstrip("/")
        self.timeout_seconds = timeout_seconds

    def _connection_error(self, exc: Exception) -> ConnectionError:
        return ConnectionError(
            f"Could not reach Ollama at {self.host}. Is 'ollama serve' running "
            f"and reachable? ({exc})"
        )

    def list_models(self) -> list[str]:
        """Return the names of locally available models, via GET /api/tags."""
        try:
            resp = requests.get(f"{self.host}/api/tags", timeout=self.timeout_seconds)
            resp.raise_for_status()
        except requests.exceptions.RequestException as exc:
            raise self._connection_error(exc) from exc

        data = resp.json()
        return [m["name"] for m in data.get("models", [])]

    def generate(
        self,
        model: str,
        prompt: str,
        system_prompt: Optional[str] = None,
        parameters: Optional[dict[str, Any]] = None,
        test_id: Optional[str] = None,
    ) -> GenerationResult:
        """Generate a response from a local model for a single prompt, via
        POST /api/generate. Does not raise on model/HTTP errors — those are
        captured in GenerationResult.error so a test runner can record a
        FAIL instead of crashing an evaluation run.
        """
        parameters = dict(parameters or {})

        options = {k: v for k, v in parameters.items() if k in _KNOWN_OPTION_KEYS}
        if "max_tokens" in parameters and "num_predict" not in options:
            options["num_predict"] = parameters["max_tokens"]

        payload: dict[str, Any] = {
            "model": model,
            "prompt": prompt,
            "stream": False,
            "options": options,
        }
        if system_prompt:
            payload["system"] = system_prompt

        timestamp = datetime.now(timezone.utc)
        start = time.perf_counter()
        try:
            resp = requests.post(
                f"{self.host}/api/generate", json=payload, timeout=self.timeout_seconds
            )
            resp.raise_for_status()
            data = resp.json()
        except requests.exceptions.RequestException as exc:
            latency = time.perf_counter() - start
            return GenerationResult(
                model=model,
                response="",
                latency_seconds=latency,
                timestamp=timestamp,
                parameters=parameters,
                test_id=test_id,
                error=str(exc),
            )

        latency = time.perf_counter() - start
        return GenerationResult(
            model=model,
            response=data.get("response", ""),
            latency_seconds=latency,
            timestamp=timestamp,
            parameters=parameters,
            test_id=test_id,
            prompt_tokens=data.get("prompt_eval_count"),
            completion_tokens=data.get("eval_count"),
        )

    def get_model_metadata(self, model: str) -> ModelMetadata:
        """Return metadata about a locally installed model, via POST /api/show."""
        try:
            resp = requests.post(
                f"{self.host}/api/show", json={"name": model}, timeout=self.timeout_seconds
            )
            resp.raise_for_status()
        except requests.exceptions.RequestException as exc:
            raise self._connection_error(exc) from exc

        data = resp.json()
        details = data.get("details", {})
        return ModelMetadata(
            name=model,
            parameter_size=details.get("parameter_size"),
            quantization=details.get("quantization_level"),
            family=details.get("family"),
        )
