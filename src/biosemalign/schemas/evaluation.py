"""Versioned contracts for reproducible benchmark evaluation."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import Field, field_validator

from biosemalign.schemas.base import BioSemAlignModel, VersionedModel

__all__ = ["GoldConceptSet", "GoldMapping", "GoldSetMember"]


class GoldMapping(VersionedModel):
    """One expert-adjudicated benchmark case.

    ``case_id`` is the join key. Reported biomedical values are not unique, so
    matching gold and predictions by ``source_value`` can silently discard or
    double-count repeated observations. ``context`` preserves the evidence
    available to the annotator without making that evidence part of the join.
    """

    case_id: str = Field(description="Stable, unique identifier for this benchmark case.")
    source_value: str = Field(description="The source value shown to the alignment system.")
    context: dict[str, Any] = Field(
        default_factory=dict,
        description="Source context available when the gold answer was adjudicated.",
    )
    expected_concept_ids: list[str] = Field(
        description="Expected target identifiers; empty means no valid mapping."
    )
    category: str | None = Field(
        default=None,
        description="Benchmark slice used for category-level reporting.",
    )
    stratum: str | None = Field(
        default=None,
        description=(
            "Grouping for a differential-resolution audit, such as whether the report "
            "carries the studied outcome. Resolution quality should not differ by it."
        ),
    )
    note: str | None = None

    @field_validator("case_id")
    @classmethod
    def _require_stable_case_id(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("must not be blank")
        if value != value.strip():
            raise ValueError("must not contain surrounding whitespace")
        return value

    @field_validator("source_value")
    @classmethod
    def _require_nonblank_source_value(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("must not be blank")
        return value

    @field_validator("expected_concept_ids")
    @classmethod
    def _require_distinct_concept_ids(cls, values: list[str]) -> list[str]:
        if any(not value.strip() for value in values):
            raise ValueError("expected concept identifiers must not be blank")
        if len(values) != len(set(values)):
            raise ValueError("expected concept identifiers must be unique")
        return values


class GoldSetMember(BioSemAlignModel):
    """One member of a reference concept set.

    ``narrow`` members are the core of the set; ``broad`` members belong only
    to its wider reading. The broad set is therefore every member, the
    narrow set only the narrow ones, as in an SMQ's narrow and broad scopes.
    """

    vocabulary: str = Field(min_length=1)
    concept_code: str = Field(min_length=1)
    label: str | None = None
    scope: Literal["narrow", "broad"] = "narrow"
    stratum: str | None = Field(
        default=None, description="Clinical stratum, such as a histological subtype."
    )
    note: str | None = None

    @property
    def key(self) -> str:
        return f"{self.vocabulary}:{self.concept_code}"


class GoldConceptSet(VersionedModel):
    """A reference concept set for evaluating proposed phenotype sets.

    Gold sets come from a clinician, from adjudicated rater sheets, or from a
    standardised query such as a MedDRA SMQ. They are evaluation data only:
    nothing in them may enter a lexicon bundle or a model prompt.
    """

    gold_set_id: str = Field(min_length=1)
    name: str = Field(min_length=1, description="The clinical idea the set represents.")
    terminology: str = Field(min_length=1)
    terminology_release: str | None = None
    level: str | None = None
    source: Literal["clinician", "rater", "adjudicated", "smq", "other"] = "other"
    source_detail: str | None = Field(
        default=None, description="Where the set came from, e.g. an SMQ code and release."
    )
    members: list[GoldSetMember] = Field(default_factory=list)
    notes: str | None = None

    @field_validator("members")
    @classmethod
    def _unique_members(cls, members: list[GoldSetMember]) -> list[GoldSetMember]:
        keys = [member.key for member in members]
        repeated = sorted({key for key in keys if keys.count(key) > 1})
        if repeated:
            raise ValueError(f"members are listed more than once: {repeated}")
        return members

    def codes(self, scope: Literal["narrow", "broad"]) -> set[str]:
        """``Vocabulary:code`` keys of the narrow set, or of the whole (broad) set."""
        return {m.key for m in self.members if scope == "broad" or m.scope == "narrow"}

    def strata(self) -> dict[str, set[str]]:
        """Member keys by stratum; members without one are left out."""
        grouped: dict[str, set[str]] = {}
        for member in self.members:
            if member.stratum:
                grouped.setdefault(member.stratum, set()).add(member.key)
        return grouped
