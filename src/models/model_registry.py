"""
Model registry — tracks which locally installed models are configured for
use as candidates under test and/or as the LLM-as-judge evaluator
(project scope §5, §9).
"""

from dataclasses import dataclass
from enum import Enum


class ModelRole(str, Enum):
    CANDIDATE = "candidate"
    EVALUATOR = "evaluator"
    BOTH = "both"


@dataclass
class RegisteredModel:
    name: str
    role: ModelRole
    notes: str = ""


class ModelRegistry:
    """Discovers installed models via LocalModelClient and exposes the
    subset configured/usable as candidates and evaluators.
    """

    def __init__(self, model_client):
        self.model_client = model_client

    def discover(self) -> list[str]:
        """Return locally installed model names.

        TODO (Phase 1): delegate to LocalModelClient.list_models().
        """
        raise NotImplementedError

    def candidates(self) -> list[RegisteredModel]:
        """TODO (Phase 1): models available for evaluation as the system under test."""
        raise NotImplementedError

    def evaluators(self) -> list[RegisteredModel]:
        """TODO (Phase 3): models available to act as the LLM-as-judge evaluator."""
        raise NotImplementedError

    def same_model_warning(self, candidate: str, evaluator: str) -> bool:
        """Return True if candidate and evaluator are the same model, so the
        UI/experiment metadata can flag it explicitly (project scope §9).
        """
        return candidate == evaluator
