"""Evaluator abstract interface and factory with a lightweight custom evaluator."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field

from src.core.settings import Settings


@dataclass
class EvalInput:
    """Input for a single evaluation case."""

    query: str
    retrieved_ids: list[str]
    golden_ids: list[str] = field(default_factory=list)
    generated_answer: str = ""


@dataclass
class EvalMetrics:
    """Evaluation metrics for a single case or aggregated."""

    hit_rate: float = 0.0
    mrr: float = 0.0
    precision: float = 0.0
    recall: float = 0.0
    extra: dict = field(default_factory=dict)


class BaseEvaluator(ABC):
    """Abstract interface for evaluation backends."""

    @abstractmethod
    def evaluate(self, inputs: list[EvalInput]) -> EvalMetrics:
        """Evaluate retrieval/generation quality.

        Args:
            inputs: List of evaluation cases.

        Returns:
            Aggregated evaluation metrics.
        """
        ...


class CustomEvaluator(BaseEvaluator):
    """Lightweight evaluator computing hit_rate, MRR, precision, recall."""

    def evaluate(self, inputs: list[EvalInput]) -> EvalMetrics:
        if not inputs:
            return EvalMetrics()

        total_hits = 0
        total_rr = 0.0
        total_precision = 0.0
        total_recall = 0.0
        n = len(inputs)

        for case in inputs:
            retrieved = case.retrieved_ids
            golden = set(case.golden_ids)

            if not golden:
                n -= 1
                continue

            # Hit rate
            hits = len(set(retrieved) & golden)
            if hits > 0:
                total_hits += 1

            # MRR
            for rank, rid in enumerate(retrieved, start=1):
                if rid in golden:
                    total_rr += 1.0 / rank
                    break

            # Precision / Recall
            retrieved_set = set(retrieved)
            if retrieved_set:
                total_precision += len(retrieved_set & golden) / len(retrieved_set)
            if golden:
                total_recall += len(retrieved_set & golden) / len(golden)

        if n == 0:
            return EvalMetrics()

        return EvalMetrics(
            hit_rate=total_hits / n,
            mrr=total_rr / n,
            precision=total_precision / n,
            recall=total_recall / n,
        )


class EvaluatorFactory:
    """Factory for creating Evaluator instances based on settings."""

    _registry: dict[str, type[BaseEvaluator]] = {"custom": CustomEvaluator}

    @classmethod
    def register(cls, provider: str, impl_class: type[BaseEvaluator]) -> None:
        cls._registry[provider] = impl_class

    @classmethod
    def create(cls, settings: Settings) -> BaseEvaluator:
        backends = settings.evaluation.backends
        if not backends:
            return CustomEvaluator()

        # Return first configured evaluator for now; Composite can combine multiple
        provider = backends[0]
        if provider not in cls._registry:
            raise ValueError(
                f"Unknown Evaluator provider: '{provider}'. "
                f"Available: {list(cls._registry.keys())}"
            )
        return cls._registry[provider]()
