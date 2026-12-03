"""Concept-set evaluation: gold sets, set metrics, rater agreement, blinded pools."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from biosemalign.enums import RelationshipType
from biosemalign.evaluation.agreement import binary_kappa, cohen_kappa
from biosemalign.evaluation.pool import (
    POOL_COLUMNS,
    build_pool,
    gold_from_sheet,
    read_sheet,
    write_pool,
)
from biosemalign.evaluation.set_metrics import (
    SetScores,
    evaluate_concept_set,
    set_scores,
    stratum_macro_f1,
)
from biosemalign.schemas import ROOT_CONTRACTS
from biosemalign.schemas.evaluation import GoldConceptSet, GoldSetMember


def _gold(*members: tuple[str, str, str | None]) -> GoldConceptSet:
    return GoldConceptSet(
        gold_set_id="toy-gold",
        name="toy gland cancer",
        terminology="ToyTerm",
        source="clinician",
        members=[
            GoldSetMember(vocabulary="ToyTerm", concept_code=code, scope=scope, stratum=stratum)  # type: ignore[arg-type]
            for code, scope, stratum in members
        ],
    )


# -- schema --------------------------------------------------------------------


def test_gold_concept_set_is_a_root_contract_with_unique_members() -> None:
    assert GoldConceptSet in ROOT_CONTRACTS
    gold = _gold(("1", "narrow", None), ("2", "broad", None))
    assert gold.codes("narrow") == {"ToyTerm:1"}
    assert gold.codes("broad") == {"ToyTerm:1", "ToyTerm:2"}
    with pytest.raises(ValidationError, match="more than once"):
        _gold(("1", "narrow", None), ("1", "broad", None))


# -- metrics -------------------------------------------------------------------


def test_set_scores_by_hand() -> None:
    scores = set_scores(gold={"a", "b", "c", "d"}, predicted={"a", "b", "x"})
    assert (scores.tp, scores.fp, scores.fn) == (2, 1, 2)
    assert scores.precision == pytest.approx(2 / 3)
    assert scores.recall == pytest.approx(0.5)
    assert scores.f1 == pytest.approx(2 * (2 / 3) * 0.5 / (2 / 3 + 0.5))
    empty = set_scores(gold={"a"}, predicted=set())
    assert (empty.precision, empty.recall, empty.f1) == (None, 0.0, None)
    nothing = set_scores(gold=set(), predicted=set())
    assert nothing == SetScores(tp=0, fp=0, fn=0, precision=None, recall=None, f1=None)
    miss = set_scores(gold={"a"}, predicted={"b"})
    assert miss.f1 == 0.0


def test_stratum_macro_f1_averages_gold_strata() -> None:
    value, per_stratum = stratum_macro_f1(
        gold={"MTC": {"a", "b"}, "DTC": {"c"}},
        predicted={"MTC": {"a"}, "DTC": {"c", "d"}, "OTHER": {"e"}},
    )
    assert per_stratum["MTC"].f1 == pytest.approx(2 / 3)
    assert per_stratum["DTC"].f1 == pytest.approx(2 / 3)
    assert value == pytest.approx(2 / 3)
    assert stratum_macro_f1(gold={}, predicted={"x": {"a"}}) == (None, {})


def _member(code: str, scope: str, operator: str, *, included: bool = True, **extra: Any) -> Any:
    from biosemalign.schemas.phenotyping import ConceptSetMember

    return ConceptSetMember(
        vocabulary="ToyTerm",
        concept_code=code,
        label=f"term {code}",
        relation=RelationshipType.EXACT,
        scope=scope,  # type: ignore[arg-type]
        reason="test",
        via_operator=operator,
        included=included,
        **extra,
    )


def _artifact_like(members: list[Any], pool: list[tuple[str, str]], anchors: list[str]) -> Any:
    """The parts of a ConceptSetArtifact that evaluation reads."""
    from types import SimpleNamespace

    from biosemalign.schemas.codes import QualifiedCode

    return SimpleNamespace(
        artifact_id="ART-toy",
        decision=SimpleNamespace(members=members),
        approved_members=[],
        review=None,
        expansion=SimpleNamespace(
            anchors=[QualifiedCode(vocabulary="ToyTerm", concept_code=c) for c in anchors],
            members=[
                SimpleNamespace(
                    concept=SimpleNamespace(vocabulary="ToyTerm", candidate_id=code),
                    via_operator=operator,
                )
                for code, operator in pool
            ],
        ),
    )


def test_evaluate_concept_set_scores_scopes_recall_by_channel_and_disagreement() -> None:
    gold = _gold(
        ("1", "narrow", None), ("2", "narrow", None), ("3", "broad", None), ("9", "broad", None)
    )
    artifact = _artifact_like(
        members=[
            _member("1", "narrow", "hierarchy"),
            _member("2", "broad", "hierarchy", model_disagreement=True),
            _member("3", "broad", "dense"),
            _member("4", "narrow", "dense"),
            _member("5", "narrow", "dense", included=False),
        ],
        pool=[("2", "hierarchy"), ("3", "dense"), ("4", "dense"), ("5", "dense")],
        anchors=["1"],
    )
    report = evaluate_concept_set(gold, artifact, stage="proposal")
    assert report.stage == "proposal"
    assert (report.narrow.tp, report.narrow.fp, report.narrow.fn) == (1, 1, 1)
    assert (report.broad.tp, report.broad.fp, report.broad.fn) == (3, 1, 1)
    assert report.pool_size == 5
    assert [(c.channel, c.recall) for c in report.cumulative_recall] == [
        ("anchors", 0.25),
        ("hierarchy", 0.5),
        ("dense", 0.75),
    ]
    assert report.model_disagreements == 1
    assert report.stratum_macro_f1 is None
    assert report.gold_not_in_bundle is None

    pool = evaluate_concept_set(gold, artifact, stage="expansion")
    assert (pool.broad.tp, pool.broad.fp) == (3, 2)
    with pytest.raises(ValueError, match="not been reviewed"):
        evaluate_concept_set(gold, artifact, stage="approved")


def test_evaluate_concept_set_checks_codes_against_the_bundle() -> None:
    gold = _gold(("1", "narrow", None), ("404", "broad", None))
    artifact = _artifact_like(
        [_member("1", "narrow", "hierarchy"), _member("7", "broad", "x")], [], ["1"]
    )

    class Store:
        def concepts(self, vocabulary: str, codes: Any) -> dict[str, Any]:
            return {code: object() for code in codes if code in {"1", "2"}}

    report = evaluate_concept_set(gold, artifact, stage="proposal", store=Store())  # type: ignore[arg-type]
    assert report.gold_not_in_bundle == ["ToyTerm:404"]
    assert report.predicted_not_in_bundle == ["ToyTerm:7"]


# -- agreement -----------------------------------------------------------------


def test_cohen_kappa_three_class_and_binary() -> None:
    first = ["narrow", "narrow", "broad", "exclude", "exclude", "broad"]
    second = ["narrow", "broad", "broad", "exclude", "narrow", "broad"]
    result = cohen_kappa(first, second)
    assert result.n == 6
    assert result.observed == pytest.approx(4 / 6)
    # Marginals: first narrow 2, broad 2, exclude 2; second narrow 2, broad 3, exclude 1.
    expected = (2 * 2 + 2 * 3 + 2 * 1) / 36
    assert result.expected == pytest.approx(expected)
    assert result.kappa == pytest.approx((4 / 6 - expected) / (1 - expected))
    assert result.confusion["exclude"]["narrow"] == 1
    assert result.categories == ["broad", "exclude", "narrow"]

    binary = binary_kappa(first, second)
    assert binary.categories == ["exclude", "include"]
    assert binary.observed == pytest.approx(5 / 6)


def test_cohen_kappa_degenerate_and_invalid_inputs() -> None:
    same = cohen_kappa(["narrow"] * 3, ["narrow"] * 3)
    assert same.expected == 1.0 and same.kappa is None and same.degenerate
    with pytest.raises(ValueError, match="same number"):
        cohen_kappa(["a"], ["a", "b"])
    with pytest.raises(ValueError, match="at least one"):
        cohen_kappa([], [])


# -- blinded pool and rater sheets -------------------------------------------------


def test_pool_is_deterministic_blinded_and_honours_exclusions(tmp_path: Path) -> None:
    artifact = _artifact_like(
        members=[],
        pool=[("2", "hierarchy"), ("3", "dense"), ("4", "llm_facets")],
        anchors=["1"],
    )
    labels = {"1": "Term one", "2": "Term two", "3": "Term three", "4": "Term four"}
    rows = build_pool([artifact], key="secret", labels=labels)
    again = build_pool([artifact], key="secret", labels=labels)
    assert rows == again
    assert {row["concept_code"] for row in rows} == {"1", "2", "3", "4"}
    assert set(rows[0]) == set(POOL_COLUMNS)
    # Nothing tells a rater which channel found a term.
    assert not any("hierarchy" in str(value) for row in rows for value in row.values())
    other = build_pool([artifact], key="other", labels=labels)
    assert [r["item_id"] for r in other] != [r["item_id"] for r in rows]
    seeded = build_pool([artifact], key="secret", seed=7, labels=labels)
    assert {r["item_id"] for r in seeded} == {r["item_id"] for r in rows}
    fewer = build_pool([artifact], key="secret", exclude={"ToyTerm:3"}, labels=labels)
    assert "3" not in {row["concept_code"] for row in fewer}
    with pytest.raises(ValueError, match="key"):
        build_pool([artifact], key="")

    sheet = tmp_path / "pool.csv"
    write_pool(sheet, rows)
    with sheet.open(newline="", encoding="utf-8") as handle:
        assert next(csv.reader(handle)) == list(POOL_COLUMNS)


def test_gold_from_sheet_round_trip(tmp_path: Path) -> None:
    artifact = _artifact_like(members=[], pool=[("2", "hierarchy"), ("3", "dense")], anchors=["1"])
    rows = build_pool([artifact], key="k", labels={})
    decisions = {"1": ("narrow", "MTC"), "2": ("broad", ""), "3": ("exclude", "")}
    for row in rows:
        row["rater_label"], row["rater_stratum"] = decisions[row["concept_code"]]
    sheet = tmp_path / "rated.csv"
    write_pool(sheet, rows)
    gold = gold_from_sheet(
        read_sheet(sheet), gold_set_id="rater-a", name="toy gland cancer", terminology="ToyTerm"
    )
    assert gold.source == "rater"
    assert {(m.concept_code, m.scope, m.stratum) for m in gold.members} == {
        ("1", "narrow", "MTC"),
        ("2", "broad", None),
    }
    rows[0]["rater_label"] = "maybe"
    write_pool(sheet, rows)
    with pytest.raises(ValueError, match="maybe"):
        gold_from_sheet(read_sheet(sheet), gold_set_id="x", name="x", terminology="ToyTerm")
    rows[0]["rater_label"] = ""
    write_pool(sheet, rows)
    with pytest.raises(ValueError, match="unlabelled"):
        gold_from_sheet(read_sheet(sheet), gold_set_id="x", name="x", terminology="ToyTerm")


def test_stratum_macro_f1_is_not_reported_when_the_set_carries_no_strata() -> None:
    gold = _gold(("1", "narrow", "MTC"), ("2", "narrow", "DTC"))
    artifact = _artifact_like(
        members=[_member("1", "narrow", "hierarchy"), _member("2", "narrow", "hierarchy")],
        pool=[("2", "hierarchy")],
        anchors=["1"],
    )
    report = evaluate_concept_set(gold, artifact, stage="proposal")
    assert report.narrow.f1 == 1.0
    assert report.stratum_macro_f1 is None
    assert report.strata == {}
