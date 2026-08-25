"""
Shared evaluation types and base class (project scope §7-§17).
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Optional


class EvalStatus(str, Enum):
    PASS = "PASS"
    FAIL = "FAIL"
    ERROR = "ERROR"


@dataclass
class EvaluationResult:
    """Structured result produced by any evaluator (deterministic or LLM-based).

    Mirrors the per-test record described in project scope §7:
    test id, model, prompt, context, response, scores, pass/fail,
    failure reason, severity, latency, timestamp.
    """

    test_id: str
    category: str
    status: EvalStatus
    score: float  # normalized 0.0-1.0
    reason: str = ""
    issues: list[str] = field(default_factory=list)
    details: dict[str, Any] = field(default_factory=dict)
    severity: Optional[str] = None


class BaseEvaluator(ABC):
    """Common interface for deterministic and LLM-based evaluators."""

    category: str = "base"

    @abstractmethod
    def evaluate(
        self, test_case, generation_result, evaluator_model: Optional[str] = None
    ) -> EvaluationResult:
        """Evaluate a single model response against its test case.

        Args:
            test_case: the QA test case definition (see project scope §6).
            generation_result: the GenerationResult produced by
                LocalModelClient.generate().
            evaluator_model: for LLM-as-judge evaluators (relevance,
                faithfulness, safety, injection — see llm_judge.py), the
                local model to judge with; overrides the evaluator's own
                configured default when given. Deterministic evaluators
                (correctness, instruction) accept and ignore it, so
                TestRunner can call every evaluator the same way.
        """
        raise NotImplementedError
