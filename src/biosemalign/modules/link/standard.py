"""Standard linker operator (`standard`), unifying merge and concordance."""

from __future__ import annotations

from collections.abc import Collection, Iterable, Mapping, Sequence
from typing import Any, Literal

from pydantic import Field

from biosemalign.enums import ConcordanceState, RetrievalChannel
from biosemalign.exceptions import ConfigurationError
from biosemalign.knowledge.providers.lexicon import LexiconProvider
from biosemalign.knowledge.router import KnowledgeRouter
from biosemalign.modules.base import CandidateSet, OpContext
from biosemalign.modules.link.concordance import assess_concordance
from biosemalign.modules.link.enrichment import enrich_candidates
from biosemalign.modules.link.fusion import RRF_K, fuse_candidate_sets
from biosemalign.modules.link.package_builder import build_knowledge_package
from biosemalign.profiles.schema import TaskProfile
from biosemalign.schemas.base import BioSemAlignModel
from biosemalign.schemas.codes import EquivalenceGroup, QualifiedCode
from biosemalign.schemas.knowledge import (
    CandidateConcept,
    ConcordanceAssessment,
    KnowledgePackage,
    RetrievalEvidence,
)
from biosemalign.schemas.sau import SemanticAlignmentUnit

__all__ = ["MergeStrategy", "StandardLinker", "_standard_factory"]

MergeStrategy = Literal["priority", "rrf"]


class _StandardOptions(BioSemAlignModel):
    merge: MergeStrategy = "priority"
    k: int = Field(default=RRF_K, ge=1, description="RRF constant; larger flattens rank weight.")
    concordance: bool = False
    equivalence_keys: list[str] | None = Field(
        default=None,
        description=(
            "Key types allowed to establish equivalence when concordance is true. "
            "Default: every vocabulary served by the bundle, or target terminology."
        ),
    )
    conflict_vocabularies: list[str] | None = Field(
        default=None,
        description=(
            "Vocabularies whose duplicate codes make a group a conflict, as one pool, "
            "e.g. ['RxNorm', 'RxNorm Extension']. Default: duplicates in any vocabulary."
        ),
    )


class StandardLinker:
    """Unified linker: deduplicates, merges (priority or RRF), enriches, and optionally assesses concordance."""

    op_id = "standard"
    version = "0.3.0"
    uses_model = False

    def __init__(
        self,
        knowledge: KnowledgeRouter,
        profile: TaskProfile,
        *,
        merge: MergeStrategy = "priority",
        k: int = RRF_K,
        concordance: bool = False,
        equivalence_keys: Collection[str] | None = None,
        conflict_vocabularies: Collection[str] | None = None,
    ) -> None:
        self.knowledge = knowledge
        self.profile = profile
        self.merge = merge
        self.k = k
        self.concordance = concordance
        self.store = knowledge.lexicon
        default_keys = (
            self.store.manifest.default_equivalence_keys()
            if self.store is not None
            else [profile.target.terminology]
        )
        self.equivalence_keys = sorted(set(equivalence_keys or default_keys)) if concordance else []
        self.conflict_vocabularies = (
            sorted(set(conflict_vocabularies))
            if concordance and conflict_vocabularies is not None
            else None
        )
        self.source_aliases = dict(self.store.manifest.source_aliases) if self.store else {}

    @property
    def options(self) -> dict[str, Any]:
        opts: dict[str, Any] = {"merge": self.merge, "concordance": self.concordance}
        if self.merge == "rrf":
            opts["k"] = self.k
        if self.concordance:
            opts["equivalence_keys"] = list(self.equivalence_keys)
            if self.conflict_vocabularies is not None:
                opts["conflict_vocabularies"] = list(self.conflict_vocabularies)
        return opts

    def link(
        self, sau: SemanticAlignmentUnit, candidate_sets: Sequence[CandidateSet]
    ) -> KnowledgePackage:
        maximum = self.profile.limits.candidates
        target = self.profile.target.terminology
        fused = fuse_candidate_sets(
            candidate_sets,
            merge=self.merge,
            maximum=maximum,
            target_vocabulary=target,
            k=self.k,
        )
        assessment = (
            assess_concordance(
                (
                    candidate
                    for result in candidate_sets
                    if result.origin == "match"
                    for candidate in result.candidates
                ),
                equivalence_keys=self.equivalence_keys,
                key_lookup=self._keys if self.store is not None else None,
                source_aliases=self.source_aliases,
                conflict_vocabularies=self.conflict_vocabularies,
            )
            if self.concordance
            else None
        )
        progressive = not (
            assessment is not None and assessment.state is ConcordanceState.CROSS_VOCAB_COLLISION
        )
        enriched = enrich_candidates(
            fused,
            provider=self.knowledge.primary_provider(),
            profile=self.profile,
            progressive=progressive,
        )
        present = {candidate.vocabulary.casefold() for candidate in fused}
        for vocabulary in self.profile.target.source_terminologies:
            if vocabulary.casefold() in present:
                enriched = enrich_candidates(
                    enriched,
                    provider=self.knowledge.provider_for(vocabulary),
                    profile=self.profile,
                    progressive=progressive,
                )
        if assessment is not None and assessment.state is ConcordanceState.CROSS_VOCAB_COLLISION:
            enriched, assessment = self._link_groups(enriched, assessment)

        package = build_knowledge_package(
            sau_id=sau.sau_id,
            candidates=enriched,
            profile=self.profile,
            resource_provenance=self.knowledge.resource_provenance(),
        )
        if assessment is None:
            return package
        return package.model_copy(update={"concordance": assessment})

    def _link_groups(
        self,
        enriched: list[CandidateConcept],
        assessment: ConcordanceAssessment,
    ) -> tuple[list[CandidateConcept], ConcordanceAssessment]:
        if self.store is None:
            return enriched, assessment
        spec = self.profile.target_spec()
        target_id = self.store.vocabulary_id(self.profile.target.terminology)
        if target_id is None:
            return enriched, assessment
        family = [v for v in self.store.family(target_id) if spec.in_family(v)]
        if not family:
            return enriched, assessment
        has_family = [
            any(spec.in_family(m.vocabulary) for m in g.members) for g in assessment.groups
        ]
        if not any(has_family) or all(has_family):
            return enriched, assessment

        all_members = {
            (m.vocabulary.casefold(), m.concept_code) for g in assessment.groups for m in g.members
        }
        unlinked_indices = sorted(
            (i for i, has in enumerate(has_family) if not has),
            key=lambda i: (len(assessment.groups[i].members), i),
        )
        planned: dict[int, dict[tuple[str, str], tuple[str, str, str, str]]] = {}
        all_reached: dict[tuple[str, str], tuple[str, str, str, str]] = {}
        for idx in unlinked_indices:
            members = [(m.vocabulary, m.concept_code) for m in assessment.groups[idx].members]
            hits = self.store.family_links(members, family=family, key_types=self.equivalence_keys)
            surviving = {
                k: v
                for k, v in hits.items()
                if (k[0].casefold(), k[1]) not in all_members
                and self.knowledge.serves_locally(k[0])
            }
            if not surviving:
                return enriched, assessment
            planned[idx] = surviving
            for key, prov in surviving.items():
                all_reached.setdefault(key, prov)
            if len(all_reached) > self.profile.limits.candidates:
                return enriched, assessment

        by_key = {(c.vocabulary.casefold(), c.candidate_id): c for c in enriched}
        added_by_vocab: dict[str, list[CandidateConcept]] = {}
        for (fv, fc), (mv, mc, kt, kv) in sorted(all_reached.items()):
            query = f"{mv}:{mc} via {kt}:{kv}"
            provider = self.knowledge.provider_for(fv)
            existing = by_key.get((fv.casefold(), fc))
            if existing is not None:
                if RetrievalChannel.OFFICIAL_CROSSWALK not in existing.channels:
                    existing.retrieval_evidence.append(
                        RetrievalEvidence(
                            channel=RetrievalChannel.OFFICIAL_CROSSWALK,
                            query=query,
                            provider=provider.provider_name,
                            score=100.0,
                            rank=1,
                            source_vocabulary=existing.vocabulary,
                        )
                    )
                continue
            if not isinstance(provider, LexiconProvider):
                continue
            built = provider.candidates_for_codes(
                [fc],
                channel=RetrievalChannel.OFFICIAL_CROSSWALK,
                query=query,
            )
            added_by_vocab.setdefault(fv, []).extend(built)

        all_added: list[CandidateConcept] = []
        for fv, added in added_by_vocab.items():
            enrich_candidates(
                added,
                provider=self.knowledge.provider_for(fv),
                profile=self.profile,
                progressive=False,
            )
            for candidate in added:
                by_key[(candidate.vocabulary.casefold(), candidate.candidate_id)] = candidate
            all_added.extend(added)

        updated_groups: list[EquivalenceGroup] = []
        for idx, group in enumerate(assessment.groups):
            if idx not in planned:
                updated_groups.append(group)
                continue
            linked: list[QualifiedCode] = []
            for fv, fc in sorted(planned[idx]):
                cand = by_key.get((fv.casefold(), fc))
                if cand is not None:
                    linked.append(
                        QualifiedCode(
                            vocabulary=cand.vocabulary,
                            concept_code=cand.candidate_id,
                            label=cand.preferred_label,
                        )
                    )
            if not linked:
                return enriched, assessment
            updated_groups.append(
                EquivalenceGroup(
                    members=group.members,
                    linked=linked,
                    sources=group.sources,
                    conflict=group.conflict,
                )
            )
        new_enriched = [*enriched, *all_added]
        return new_enriched, assessment.model_copy(update={"groups": updated_groups})

    def _keys(
        self, members: Iterable[tuple[str, str]]
    ) -> Mapping[tuple[str, str], set[tuple[str, str]]]:
        assert self.store is not None
        return self.store.keys(members)


def _standard_factory(context: OpContext, options: Mapping[str, Any]) -> StandardLinker:
    if context.knowledge is None:
        raise ConfigurationError("operator 'standard' needs the pipeline's knowledge router")
    parsed = _StandardOptions.model_validate(options)
    return StandardLinker(
        context.knowledge,
        context.profile,
        merge=parsed.merge,
        k=parsed.k,
        concordance=parsed.concordance,
        equivalence_keys=parsed.equivalence_keys,
        conflict_vocabularies=parsed.conflict_vocabularies,
    )
