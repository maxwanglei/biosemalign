"""Agreement between two raters: Cohen's kappa, three-class and binary."""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence

from pydantic import Field

from biosemalign.schemas.base import BioSemAlignModel

__all__ = ["KappaResult", "binary_kappa", "cohen_kappa"]


class KappaResult(BioSemAlignModel):
    """Cohen's kappa with what it was computed from.

    When chance agreement is certain (both raters used one and the same
    category throughout), kappa is undefined: ``kappa`` is None and
    ``degenerate`` is True.
    """

    n: int
    categories: list[str]
    observed: float
    expected: float
    kappa: float | None
    degenerate: bool = False
    confusion: dict[str, dict[str, int]] = Field(
        default_factory=dict, description="Counts by first rater's label, then second's."
    )


def cohen_kappa(first: Sequence[str], second: Sequence[str]) -> KappaResult:
    """Cohen's kappa of two raters labelling the same items in the same order."""
    if len(first) != len(second):
        raise ValueError("both raters must label the same number of items")
    if not first:
        raise ValueError("kappa needs at least one labelled item")
    n = len(first)
    categories = sorted(set(first) | set(second))
    observed = sum(1 for a, b in zip(first, second, strict=True) if a == b) / n
    left, right = Counter(first), Counter(second)
    expected = sum(left[c] * right[c] for c in categories) / (n * n)
    confusion = {a: dict.fromkeys(categories, 0) for a in categories}
    for a, b in zip(first, second, strict=True):
        confusion[a][b] += 1
    degenerate = expected >= 1.0
    kappa = None if degenerate else (observed - expected) / (1 - expected)
    return KappaResult(
        n=n,
        categories=categories,
        observed=observed,
        expected=expected,
        kappa=kappa,
        degenerate=degenerate,
        confusion=confusion,
    )


def binary_kappa(
    first: Sequence[str], second: Sequence[str], *, negative: str = "exclude"
) -> KappaResult:
    """Kappa after collapsing every label but ``negative`` to ``include``."""

    def collapse(labels: Sequence[str]) -> list[str]:
        return [label if label == negative else "include" for label in labels]

    return cohen_kappa(collapse(first), collapse(second))
