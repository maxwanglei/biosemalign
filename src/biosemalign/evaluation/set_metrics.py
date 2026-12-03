"""Set-level evaluation of phenotype concept sets against a gold set.

A proposed set is scored twice: its narrow members against the gold narrow
set, and all its included members against the whole gold set (the broad
reading). Stage ``expansion`` scores the candidate pool instead (Stage (a):
did retrieval reach the gold members at all?), and ``cumulative_recall``
shows what each expander added, in the order the profile ran them.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any, Literal, Protocol

from pydantic import Field

from biosemalign.schemas.base import BioSemAlignModel
from biosemalign.schemas.evaluation import GoldConceptSet

__all__ = [
    "ChannelRecall",
    "ConceptSetEvaluation",
    "SetScores",
    "evaluate_concept_set",
    "set_scores",
    "stratum_macro_f1",
]

Stage = Literal["expansion", "proposal", "approved"]


class _ConceptStore(Protocol):
    def concepts(self, vocabulary_id: str, codes: Iterable[str]) -> Mapping[str, Any]: ...


class SetScores(BioSemAlignModel):
    """Counts and scores of one predicted set against one gold set.

    A score whose denominator is zero is None rather than 0 or 1: precision
    of an empty prediction, recall of an empty gold set.
    """

    tp: int
    fp: int
    fn: int
    precision: float | None
    recall: float | None
    f1: float | None


class ChannelRecall(BioSemAlignModel):
    """Recall of the pool once a channel's members are added to those before it."""

    channel: str
    members: int = Field(description="Pool members this channel added.")
    recall: float | None


class ConceptSetEvaluation(BioSemAlignModel):
    """Evaluation of one concept-set artifact against one gold set."""

    gold_set_id: str
    artifact_id: str
    stage: Stage
    narrow: SetScores
    broad: SetScores
    stratum_macro_f1: float | None = None
    strata: dict[str, SetScores] = Field(default_factory=dict)
    cumulative_recall: list[ChannelRecall] = Field(default_factory=list)
    pool_size: int
    model_disagreements: int = 0
    gold_not_in_bundle: list[str] | None = None
    predicted_not_in_bundle: list[str] | None = None


def set_scores(*, gold: set[str], predicted: set[str]) -> SetScores:
    tp = len(gold & predicted)
    fp = len(predicted - gold)
    fn = len(gold - predicted)
    precision = tp / (tp + fp) if predicted else None
    recall = tp / (tp + fn) if gold else None
    f1: float | None
    if precision is None or recall is None:
        f1 = None
    elif precision + recall == 0:
        f1 = 0.0
    else:
        f1 = 2 * precision * recall / (precision + recall)
    return SetScores(tp=tp, fp=fp, fn=fn, precision=precision, recall=recall, f1=f1)


def stratum_macro_f1(
    *, gold: Mapping[str, set[str]], predicted: Mapping[str, set[str]]
) -> tuple[float | None, dict[str, SetScores]]:
    """Mean F1 over the gold strata; predicted strata the gold lacks are ignored."""
    per_stratum = {
        stratum: set_scores(gold=members, predicted=set(predicted.get(stratum, set())))
        for stratum, members in sorted(gold.items())
    }
    if not per_stratum:
        return None, {}
    values = [scores.f1 or 0.0 for scores in per_stratum.values()]
    return sum(values) / len(values), per_stratum


def _key(vocabulary: str, code: str) -> str:
    return f"{vocabulary}:{code}"


def _pool(artifact: Any) -> list[tuple[str, str]]:
    """``(key, channel)`` of every pool member: anchors first, then expansion order."""
    pool: list[tuple[str, str]] = []
    seen: set[str] = set()
    for anchor in artifact.expansion.anchors:
        key = _key(anchor.vocabulary, anchor.concept_code)
        if key not in seen:
            seen.add(key)
            pool.append((key, "anchors"))
    for member in artifact.expansion.members:
        key = _key(member.concept.vocabulary, member.concept.candidate_id)
        if key not in seen:
            seen.add(key)
            pool.append((key, member.via_operator))
    return pool


def _predicted(artifact: Any, stage: Stage) -> list[Any]:
    if stage == "approved":
        if getattr(artifact, "review", None) is None and not hasattr(artifact, "approved_by"):
            raise ValueError("the artifact has not been reviewed; evaluate stage 'proposal'")
        members = (
            artifact.members if hasattr(artifact, "approved_by") else artifact.approved_members
        )
        return [m for m in members if m.included]
    return [m for m in artifact.decision.members if m.included]


def evaluate_concept_set(
    gold: GoldConceptSet,
    artifact: Any,
    *,
    stage: Stage = "proposal",
    store: _ConceptStore | None = None,
) -> ConceptSetEvaluation:
    """Score a :class:`~biosemalign.schemas.phenotyping.ConceptSetArtifact` against ``gold``.

    ``stage`` picks what is scored: the candidate pool (``expansion``), the
    proposed members (``proposal``), or the members a reviewer approved
    (``approved``; also accepts an exported ``ConceptSet``). With ``store``
    (a lexicon store), codes absent from the bundle are listed; a gold set
    from another release shows up there.
    """
    gold_narrow, gold_broad = gold.codes("narrow"), gold.codes("broad")
    pool = _pool(artifact) if hasattr(artifact, "expansion") else []
    if stage == "expansion":
        keys = {key for key, _ in pool}
        narrow_predicted, broad_predicted = keys, keys
        members: list[Any] = []
    else:
        members = _predicted(artifact, stage)
        narrow_predicted = {
            _key(m.vocabulary, m.concept_code) for m in members if m.scope == "narrow"
        }
        broad_predicted = {_key(m.vocabulary, m.concept_code) for m in members}

    predicted_strata: dict[str, set[str]] = {}
    for member in members:
        stratum = getattr(member, "stratum", None)
        if stratum:
            predicted_strata.setdefault(stratum, set()).add(
                _key(member.vocabulary, member.concept_code)
            )
    # A set whose members carry no strata was not stratified: nothing to score.
    macro, per_stratum = (
        stratum_macro_f1(gold=gold.strata(), predicted=predicted_strata)
        if predicted_strata
        else (None, {})
    )

    cumulative: list[ChannelRecall] = []
    reached: set[str] = set()
    for channel in dict.fromkeys(channel for _, channel in pool):
        added = [key for key, owner in pool if owner == channel]
        reached |= set(added)
        cumulative.append(
            ChannelRecall(
                channel=channel,
                members=len(added),
                recall=len(reached & gold_broad) / len(gold_broad) if gold_broad else None,
            )
        )

    gold_missing: list[str] | None = None
    predicted_missing: list[str] | None = None
    if store is not None:
        gold_missing = _absent(store, gold_broad)
        predicted_missing = _absent(store, broad_predicted)
    return ConceptSetEvaluation(
        gold_set_id=gold.gold_set_id,
        artifact_id=str(getattr(artifact, "artifact_id", "")),
        stage=stage,
        narrow=set_scores(gold=gold_narrow, predicted=narrow_predicted),
        broad=set_scores(gold=gold_broad, predicted=broad_predicted),
        stratum_macro_f1=macro,
        strata=per_stratum,
        cumulative_recall=cumulative,
        pool_size=len(pool),
        model_disagreements=sum(1 for m in members if getattr(m, "model_disagreement", False)),
        gold_not_in_bundle=gold_missing,
        predicted_not_in_bundle=predicted_missing,
    )


def _absent(store: _ConceptStore, keys: set[str]) -> list[str]:
    by_vocabulary: dict[str, set[str]] = {}
    for key in keys:
        vocabulary, _, code = key.partition(":")
        by_vocabulary.setdefault(vocabulary, set()).add(code)
    missing: list[str] = []
    for vocabulary, codes in by_vocabulary.items():
        found = store.concepts(vocabulary, codes)
        missing.extend(_key(vocabulary, code) for code in codes if code not in found)
    return sorted(missing)
