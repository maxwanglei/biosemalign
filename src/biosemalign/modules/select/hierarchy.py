"""Hierarchy-driven concept-set selector (`hierarchy`, §5.4, WP6, WP9).

Each member's scope and relation follow from its recorded path: descendants
are narrow, ancestors broad, anything else related and broad. With
``group_classes``, a path that climbs to a group concept and walks back down
— a sibling under the same MedDRA HLT, say — gets ``group_scope`` and
``group_relation`` instead. ``member_classes`` keeps every concept but
excludes, with a reason, those of another class.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from pydantic import Field, ValidationError

from biosemalign.enums import ConceptStatus, RelationshipType
from biosemalign.exceptions import ConfigurationError
from biosemalign.knowledge.router import KnowledgeRouter
from biosemalign.modules.base import OpContext
from biosemalign.modules.registry import register
from biosemalign.profiles.schema import TaskProfile
from biosemalign.schemas.base import BioSemAlignModel
from biosemalign.schemas.codes import QualifiedCode
from biosemalign.schemas.expansion import ExpansionMember, ExpansionSet
from biosemalign.schemas.phenotyping import ConceptSetMember, ConceptSetProposal, ConceptSetScope
from biosemalign.schemas.provenance import ModelProvenance
from biosemalign.schemas.sau import SemanticAlignmentUnit

__all__ = ["HierarchySelector", "HierarchySelectorOptions", "hierarchy_selector_factory"]


class HierarchySelectorOptions(BioSemAlignModel):
    """Options of the ``hierarchy`` selector; all default to the WP6 behaviour."""

    group_classes: list[str] = Field(default_factory=list)
    group_scope: ConceptSetScope = "narrow"
    group_relation: RelationshipType = RelationshipType.RELATED_NOT_EQUIVALENT
    member_classes: list[str] | None = None


class HierarchySelector:
    """Classify anchor and expanded concepts using recorded hierarchy paths."""

    op_id = "hierarchy"
    version = "0.2.0"
    uses_model = False
    requires_network = False

    def __init__(
        self,
        knowledge: KnowledgeRouter | None,
        profile: TaskProfile,
        options: HierarchySelectorOptions | None = None,
    ) -> None:
        self.knowledge = knowledge
        self.profile = profile
        self.settings = options or HierarchySelectorOptions()
        spec = profile.target_spec()
        self._group_classes = {spec.canonical_class(c) or c for c in self.settings.group_classes}
        self._member_classes = (
            {spec.canonical_class(c) or c for c in self.settings.member_classes}
            if self.settings.member_classes is not None
            else None
        )
        self._canonical = spec.canonical_class

    @property
    def options(self) -> dict[str, Any]:
        """Options set away from their defaults, so earlier provenance is unchanged."""
        return self.settings.model_dump(mode="json", exclude_defaults=True)

    def provenance(self) -> ModelProvenance:
        return ModelProvenance(backend="deterministic", model_name=f"hierarchy@{self.version}")

    def select(self, sau: SemanticAlignmentUnit, expansion: ExpansionSet) -> ConceptSetProposal:
        members: list[ConceptSetMember] = []
        seen: set[tuple[str, str]] = set()

        for anchor in expansion.anchors:
            key = (anchor.vocabulary.casefold(), anchor.concept_code)
            if key in seen:
                continue
            seen.add(key)
            label = anchor.label or anchor.concept_code
            concept_class: str | None = None
            status = ConceptStatus.UNKNOWN
            if self.knowledge is not None:
                concept = self.knowledge.provider_for(anchor.vocabulary).lookup(anchor.concept_code)
                if concept is not None:
                    label = concept.preferred_label
                    concept_class = concept.concept_class
                    status = concept.status
            outside = self._outside_member_classes(concept_class)
            members.append(
                ConceptSetMember(
                    vocabulary=anchor.vocabulary,
                    concept_code=anchor.concept_code,
                    label=label,
                    concept_class=concept_class,
                    status=status,
                    included=outside is None,
                    relation=RelationshipType.EXACT,
                    scope="narrow",
                    reason=outside or "Direct match for the target phenotype idea.",
                    anchor=anchor,
                    hops=0,
                    path=[],
                    via_operator=expansion.expander,
                )
            )

        for exp in expansion.members:
            key = (exp.concept.vocabulary.casefold(), exp.concept.candidate_id)
            if key in seen:
                continue
            seen.add(key)
            relation, scope, reason = self._classify(exp)
            outside = self._outside_member_classes(exp.concept.concept_class)
            members.append(
                ConceptSetMember(
                    vocabulary=exp.concept.vocabulary,
                    concept_code=exp.concept.candidate_id,
                    label=exp.concept.preferred_label,
                    concept_class=exp.concept.concept_class,
                    status=exp.concept.status,
                    included=outside is None,
                    relation=relation,
                    scope=scope,
                    reason=outside or reason,
                    anchor=exp.anchor,
                    hops=exp.hops,
                    path=list(exp.path),
                    via_operator=exp.via_operator,
                    from_model_suggestion=exp.from_model_suggestion,
                )
            )

        return ConceptSetProposal(
            sau_id=sau.sau_id,
            idea=sau.mention.text,
            target_terminology=sau.task.target_terminology,
            level=sau.task.desired_granularity,
            members=members,
            rationale=(
                f"Proposed {len(members)} member(s) from terminology expansion ({expansion.expander}); "
                "requires human approval before export."
            ),
            requested_human_review=True,
        )

    def _outside_member_classes(self, concept_class: str | None) -> str | None:
        """The exclusion reason for a concept of another class, else None."""
        if self._member_classes is None or self._canonical(concept_class) in self._member_classes:
            return None
        return (
            f"Excluded: concept class {concept_class or 'unknown'} is not a member class "
            f"{sorted(self._member_classes)}."
        )

    def _classify(self, member: ExpansionMember) -> tuple[RelationshipType, ConceptSetScope, str]:
        group = self._group_turn(member)
        if group is not None:
            preds = " -> ".join(step.predicate for step in member.path)
            return (
                self.settings.group_relation,
                self.settings.group_scope,
                f"Shares the group {group.label or group.concept_code} with the anchor "
                f"via {preds} ({member.hops} hop(s)).",
            )
        return _classify_member(member)

    def _group_turn(self, member: ExpansionMember) -> QualifiedCode | None:
        """The group concept a path climbs to and walks down from, if it has one."""
        if not self._group_classes or not member.path:
            return None
        directions = [step.direction for step in member.path]
        if "outgoing" not in directions or "incoming" not in directions:
            return None
        turn = directions.index("incoming")
        if any(d != "outgoing" for d in directions[:turn]) or any(
            d != "incoming" for d in directions[turn:]
        ):
            return None
        group = member.path[turn - 1].to_code
        if self.knowledge is None:
            return None
        concept = self.knowledge.provider_for(group.vocabulary).lookup(group.concept_code)
        if concept is None or self._canonical(concept.concept_class) not in self._group_classes:
            return None
        return group


def _classify_member(
    member: ExpansionMember,
) -> tuple[RelationshipType, ConceptSetScope, str]:
    directions = {step.direction for step in member.path}
    preds = " -> ".join(step.predicate for step in member.path)
    if directions == {"incoming"}:
        return (
            RelationshipType.TARGET_NARROWER_THAN_SOURCE,
            "narrow",
            f"Subtype/descendant reached from anchor via {preds} ({member.hops} hop(s)).",
        )
    if directions == {"outgoing"}:
        return (
            RelationshipType.TARGET_BROADER_THAN_SOURCE,
            "broad",
            f"Broader ancestor reached from anchor via {preds} ({member.hops} hop(s)).",
        )
    return (
        RelationshipType.RELATED_NOT_EQUIVALENT,
        "broad",
        f"Related candidate reached via {member.via_operator} ({preds or 'proxy'}).",
    )


def hierarchy_selector_factory(context: OpContext, options: Mapping[str, Any]) -> HierarchySelector:
    try:
        parsed = HierarchySelectorOptions.model_validate(dict(options))
    except ValidationError as exc:
        raise ConfigurationError(
            f"operator 'hierarchy' selector options are invalid: {exc}"
        ) from exc
    return HierarchySelector(context.knowledge, context.profile, parsed)


register("select", "hierarchy", hierarchy_selector_factory)
