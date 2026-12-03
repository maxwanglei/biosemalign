"""Vocabulary-qualified codes and their equivalence groups (v0.5).

Kept apart from the knowledge package so that provenance — which records what
each workflow tier matched — can use them without importing the package.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import Field, model_validator

from biosemalign.schemas.base import BioSemAlignModel

__all__ = ["EquivalenceGroup", "QualifiedCode", "RefinementOutcome"]


class QualifiedCode(BioSemAlignModel):
    """A concept identified by vocabulary and code, e.g. ``UNII:GEB06NHM23``."""

    vocabulary: str = Field(min_length=1)
    concept_code: str = Field(min_length=1)
    label: str | None = None


class EquivalenceGroup(BioSemAlignModel):
    """Exact matches that permitted equivalence keys resolve to one entity.

    ``members`` holds the matched concepts themselves (never expanded with
    proxies). When cross-vocabulary collisions are linked into the target
    family via permitted identity keys, ``linked`` carries those target-family
    via concepts without merging groups or overlapping ``members``.
    """

    members: list[QualifiedCode] = Field(min_length=1)
    linked: list[QualifiedCode] = Field(
        default_factory=list,
        description=(
            "Target-family concepts reached from this group's members via permitted "
            "identity equivalence keys (populated for cross-vocabulary collisions; "
            "never overlaps members)."
        ),
    )
    sources: list[str] = Field(
        default_factory=list,
        description=(
            "Independent sources asserting the matched names, canonicalized so that a "
            "redistributed atom counts once under its originating source."
        ),
    )
    conflict: bool = Field(
        default=False,
        description=(
            "True when the group holds two codes from one vocabulary — or, when the "
            "profile names conflict vocabularies, two codes from that pool."
        ),
    )

    @model_validator(mode="after")
    def _no_member_linked_overlap(self) -> EquivalenceGroup:
        member_keys = {(m.vocabulary.casefold(), m.concept_code) for m in self.members}
        overlap = [
            f"{c.vocabulary}:{c.concept_code}"
            for c in self.linked
            if (c.vocabulary.casefold(), c.concept_code) in member_keys
        ]
        if overlap:
            raise ValueError(f"equivalence group linked codes must not overlap members: {overlap}")
        return self


class RefinementOutcome(BioSemAlignModel):
    """Whether slot-based refinement narrowed a coarse anchor to a single specific concept."""

    status: Literal["unique", "none", "multiple", "not_applicable"]
    anchor: QualifiedCode | None = None
    slots_checked: dict[str, Any] = Field(default_factory=dict)
    candidates: list[QualifiedCode] = Field(default_factory=list)
    selected: QualifiedCode | None = None
    detail: str
