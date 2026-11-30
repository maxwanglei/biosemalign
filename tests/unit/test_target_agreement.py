"""Stage 2 tests: cross-group target agreement on cross-vocabulary collisions."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import pytest
from tests.lexicon_support import (
    AGREE_DIRECT,
    AGREE_HUB,
    AGREE_TWO_PINS,
    COLLISION,
    CONCORDANCE_TIERS,
    DISAGREE_ING,
    DISAGREE_TWO,
    agreement_bundle,
    concordance_profile,
    lexicon_pipeline,
    lexicon_profile,
)
from tests.unit.test_lexicon import _resign

from biosemalign import BioSemAlign, verify_artifact
from biosemalign.enums import (
    ConcordanceState,
    DecisionType,
    RetrievalChannel,
    RoutingStatus,
)
from biosemalign.knowledge.lexicon.contract import LexiconManifest
from biosemalign.schemas.artifact import AlignmentArtifact
from biosemalign.storage.parquet import decision_to_row


@pytest.fixture(scope="module")
def agreed(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, LexiconManifest]:
    return agreement_bundle(tmp_path_factory.mktemp("agreed"))


@pytest.fixture
def agree_cascade(agreed: tuple[Path, LexiconManifest], tmp_path: Path) -> BioSemAlign:
    bundle, manifest = agreed
    return lexicon_pipeline(tmp_path, bundle, manifest, profile=concordance_profile())


@pytest.mark.parametrize(
    ("mention", "expected_linked"),
    [
        (AGREE_DIRECT, ("RxNorm", "1101")),
        (AGREE_HUB, ("RxNorm", "1102")),
    ],
)
def test_target_agreement_resolves_direct_and_hub_collisions(
    agree_cascade: BioSemAlign,
    mention: str,
    expected_linked: tuple[str, str],
) -> None:
    with agree_cascade as pipeline:
        artifact: AlignmentArtifact = pipeline.align_artifact(pipeline.make_request(mention))
        profile = pipeline.profile

    assert artifact.decision.provenance.resolution is not None
    assert artifact.decision.provenance.resolution.resolved_by_tier == "concordant"
    assert artifact.decision.decision is DecisionType.MAPPED
    assert [c.concept_id for c in artifact.decision.selected_concepts] == ["1001"]
    assert artifact.decision.source_level_concept is not None
    assert artifact.decision.source_level_concept.concept_id == "3001"
    assert artifact.decision.routing_status is RoutingStatus.AUTO_ACCEPT
    assert artifact.decision.concordance_state is ConcordanceState.CROSS_VOCAB_COLLISION

    # matched_codes and CSV exact_matches record members only, never linked proxies
    matched = {(c.vocabulary, c.concept_code) for c in artifact.decision.matched_codes}
    assert matched == {("RxNorm", "3001")}
    assert expected_linked not in matched

    row = decision_to_row(artifact.decision)
    assert expected_linked[1] not in (row["exact_matches"] or "")
    assert "RxNorm:3001" in (row["exact_matches"] or "")
    assert "MeSH:D-AGREE" in (row["exact_matches"] or "")

    assert artifact.knowledge_package.concordance is not None
    mesh_group = next(
        g
        for g in artifact.knowledge_package.concordance.groups
        if any(m.vocabulary == "MeSH" for m in g.members)
    )
    assert [(c.vocabulary, c.concept_code) for c in mesh_group.linked] == [expected_linked]

    assert artifact.decision.rationale is not None
    assert "MeSH:D-AGREE" in artifact.decision.rationale
    assert "RxNorm:1001" in artifact.decision.rationale
    assert verify_artifact(artifact, profile=profile).valid


def test_target_agreement_can_be_disabled(
    agreed: tuple[Path, LexiconManifest], tmp_path: Path
) -> None:
    bundle, manifest = agreed
    with lexicon_pipeline(
        tmp_path, bundle, manifest, profile=concordance_profile(target_agreement=False)
    ) as pipeline:
        artifact = pipeline.align_artifact(pipeline.make_request(AGREE_DIRECT))
    assert artifact.decision.provenance.resolution is not None
    assert artifact.decision.provenance.resolution.attempts[0].reason == "lexical_collision"
    assert artifact.decision.provenance.resolution.resolved_by_tier == "fallback"


@pytest.mark.parametrize("mention", [DISAGREE_ING, DISAGREE_TWO, COLLISION])
def test_disagreeing_ambiguous_or_unlinked_collisions_pass(
    agree_cascade: BioSemAlign,
    mention: str,
) -> None:
    with agree_cascade as pipeline:
        artifact = pipeline.align_artifact(pipeline.make_request(mention))

    assert artifact.decision.provenance.resolution is not None
    first = artifact.decision.provenance.resolution.attempts[0]
    assert first.reason == "lexical_collision"
    assert artifact.decision.provenance.resolution.resolved_by_tier == "fallback"
    if mention == COLLISION:
        assert all(group.linked == [] for group in first.exact_matches)
        assert not any(
            RetrievalChannel.OFFICIAL_CROSSWALK in cand.channels
            for cand in artifact.knowledge_package.candidates
        )


def test_target_agreement_unions_sources_and_routes_two_exact_rxnorm_to_review(
    agree_cascade: BioSemAlign,
) -> None:
    with agree_cascade as pipeline:
        # concordant profile has authority_sources=[] by default, so union of two
        # distinct-source PIN groups (RxNorm + UNII) satisfies >= 2 independent sources
        artifact = pipeline.align_artifact(pipeline.make_request(AGREE_TWO_PINS))
        profile = pipeline.profile

    assert artifact.decision.provenance.resolution is not None
    assert artifact.decision.provenance.resolution.resolved_by_tier == "concordant"
    assert [c.concept_id for c in artifact.decision.selected_concepts] == ["1001"]
    assert artifact.decision.routing_status is RoutingStatus.HUMAN_REVIEW
    assert any("2 RxNorm concepts" in reason for reason in artifact.decision.routing_reasons)
    assert verify_artifact(artifact, profile=profile).valid


def test_narrowed_equivalence_keys_disable_hub_linking_only(
    agreed: tuple[Path, LexiconManifest], tmp_path: Path
) -> None:
    bundle, manifest = agreed
    tiers = copy.deepcopy(CONCORDANCE_TIERS)
    tiers[0]["link"] = {
        "op": "standard",
        "options": {"concordance": True, "equivalence_keys": ["RxNorm"]},
    }
    profile = lexicon_profile(tiers=tiers, secondary_resources=["UNII", "MeSH", "UMLS"])
    with lexicon_pipeline(tmp_path, bundle, manifest, profile=profile) as pipeline:
        direct = pipeline.align_artifact(pipeline.make_request(AGREE_DIRECT))
        hub = pipeline.align_artifact(pipeline.make_request(AGREE_HUB))

    assert direct.decision.provenance.resolution is not None
    assert direct.decision.provenance.resolution.resolved_by_tier == "concordant"
    assert hub.decision.provenance.resolution is not None
    assert hub.decision.provenance.resolution.attempts[0].reason == "lexical_collision"
    assert hub.decision.provenance.resolution.resolved_by_tier == "fallback"


def test_tampering_with_linked_evidence_fails_verification(
    agree_cascade: BioSemAlign,
) -> None:
    with agree_cascade as pipeline:
        artifact = pipeline.align_artifact(pipeline.make_request(AGREE_DIRECT))
    base: dict[str, Any] = artifact.model_dump(mode="json")

    def _mesh_group_index(payload: dict[str, Any]) -> int:
        return next(
            i
            for i, g in enumerate(payload["knowledge_package"]["concordance"]["groups"])
            if any(m["vocabulary"] == "MeSH" for m in g["members"])
        )

    # 1. Dropping group.linked while leaving derived CodeLink intact
    dropped = copy.deepcopy(base)
    idx = _mesh_group_index(dropped)
    dropped["knowledge_package"]["concordance"]["groups"][idx]["linked"] = []
    dropped["decision"]["provenance"]["resolution"]["attempts"][0]["exact_matches"][idx][
        "linked"
    ] = []
    assert not verify_artifact(_resign(dropped)).valid

    # 2. Forging a linked code absent from candidates
    absent = copy.deepcopy(base)
    idx = _mesh_group_index(absent)
    fake = {"vocabulary": "RxNorm", "concept_code": "999999", "label": "Absent"}
    absent["knowledge_package"]["concordance"]["groups"][idx]["linked"].append(fake)
    absent["decision"]["provenance"]["resolution"]["attempts"][0]["exact_matches"][idx][
        "linked"
    ].append(fake)
    result_absent = verify_artifact(_resign(absent))
    assert not result_absent.valid
    assert any("absent from the knowledge package" in err for err in result_absent.errors)

    # 3. Forging a linked code that overlaps a matched member
    overlap = copy.deepcopy(base)
    idx = _mesh_group_index(overlap)
    member = overlap["knowledge_package"]["concordance"]["groups"][idx]["members"][0]
    with pytest.raises(ValueError, match="overlap"):
        overlap_payload = copy.deepcopy(overlap)
        overlap_payload["knowledge_package"]["concordance"]["groups"][idx]["linked"].append(member)
        AlignmentArtifact.model_validate(_resign(overlap_payload))
    # Injecting member of *another* group bypasses local group validator -> caught by artifact check
    cross_overlap = copy.deepcopy(base)
    rx_member = next(
        m
        for g in cross_overlap["knowledge_package"]["concordance"]["groups"]
        for m in g["members"]
        if m["vocabulary"] == "RxNorm"
    )
    cross_overlap["knowledge_package"]["concordance"]["groups"][idx]["linked"] = [rx_member]
    cross_overlap["decision"]["provenance"]["resolution"]["attempts"][0]["exact_matches"][idx][
        "linked"
    ] = [rx_member]
    # ensure rx_member doesn't have OFFICIAL_CROSSWALK either or does — check overlap message first
    res_overlap = verify_artifact(_resign(cross_overlap))
    assert not res_overlap.valid
    assert any("overlap" in err for err in res_overlap.errors)

    # 4. Stripping OFFICIAL_CROSSWALK retrieval evidence from linked candidate
    no_ev = copy.deepcopy(base)
    for cand in no_ev["knowledge_package"]["candidates"]:
        if (cand["vocabulary"], cand["candidate_id"]) == ("RxNorm", "1101"):
            cand["retrieval_evidence"] = [
                {
                    "channel": "lexical",
                    "query": "fake",
                    "provider": "lexicon",
                    "score": 1.0,
                    "rank": 1,
                    "source_atom_id": None,
                    "source_vocabulary": "RxNorm",
                    "from_model_suggestion": False,
                }
            ]
    res_ev = verify_artifact(_resign(no_ev))
    assert not res_ev.valid
    assert any("OFFICIAL_CROSSWALK" in err for err in res_ev.errors)


def test_custom_non_builtin_spec_accepts_links_via_linked_and_rejects_outsider_via(
    agree_cascade: BioSemAlign,
) -> None:
    with agree_cascade as pipeline:
        artifact = pipeline.align_artifact(pipeline.make_request(AGREE_DIRECT))

    assert artifact.knowledge_package.concordance is not None
    assert any(g.linked for g in artifact.knowledge_package.concordance.groups)

    custom = copy.deepcopy(artifact.model_dump(mode="json"))
    custom["knowledge_package"]["links"]["target_spec"] = "custom_rxnorm@1.0"
    custom["knowledge_package"]["links"]["target_spec_sha256"] = "0" * 64
    assert verify_artifact(_resign(custom)).valid

    # Routing a group-1 link (source RxNorm:3001) through group-2's linked candidate (RxNorm:1101)
    # must fail even when target_spec is non-builtin and both codes exist in the package.
    bad_via = copy.deepcopy(custom)
    rx_link = next(
        lnk
        for lnk in bad_via["knowledge_package"]["links"]["links"]
        if lnk["source"]["vocabulary"] == "RxNorm" and lnk["source"]["concept_code"] == "3001"
    )
    rx_link["via"] = {
        "vocabulary": "RxNorm",
        "concept_code": "1101",
        "label": "ExampleAlpha sodium",
    }
    result = verify_artifact(_resign(bad_via))
    assert not result.valid
    assert any("joins codes no equivalence group joins" in err for err in result.errors)


def test_target_agreement_guards_single_source_candidate_budget_and_no_family(
    agreed: tuple[Path, LexiconManifest], tmp_path: Path
) -> None:
    from tests.lexicon_support import agreement_rows, build_bundle

    # 1. Candidate cap > limits.candidates aborts _link_groups unchanged on DISAGREE_TWO
    bundle, manifest = agreed
    limited = concordance_profile()
    limited.limits.candidates = 1
    with lexicon_pipeline(tmp_path / "cap", bundle, manifest, profile=limited) as pipeline:
        capped = pipeline.align_artifact(pipeline.make_request(DISAGREE_TWO))
    assert capped.decision.provenance.resolution is not None
    first = capped.decision.provenance.resolution.attempts[0]
    assert first.reason == "lexical_collision"
    assert all(group.linked == [] for group in first.exact_matches)

    # 2. Union of sources == {"RxNorm"} fails without authority_sources, succeeds with ["RxNorm"]
    # 3. Colliding non-family groups (MeSH vs UNII) leave linked == []
    rows = agreement_rows()
    rows["synonyms"].extend(
        [
            {
                "vocabulary_id": "RxNorm",
                "concept_code": "1101",
                "synonym": "RxOnlyCollide",
                "source": "",
            },
            {
                "vocabulary_id": "RxNorm",
                "concept_code": "1102",
                "synonym": "RxOnlyCollide",
                "source": "",
            },
            {
                "vocabulary_id": "MeSH",
                "concept_code": "D-AGREE-DIRECT",
                "synonym": "MeshUniiCollide",
                "source": "",
            },
            {
                "vocabulary_id": "UNII",
                "concept_code": "U-ALPHA",
                "synonym": "MeshUniiCollide",
                "source": "",
            },
        ]
    )
    extra_bundle, extra_manifest = build_bundle(tmp_path / "extra", **rows)
    with lexicon_pipeline(
        tmp_path / "no_auth", extra_bundle, extra_manifest, profile=concordance_profile()
    ) as pipe:
        single_src = pipe.align_artifact(pipe.make_request("RxOnlyCollide"))
        no_fam = pipe.align_artifact(pipe.make_request("MeshUniiCollide"))
    assert single_src.decision.provenance.resolution is not None
    assert single_src.decision.provenance.resolution.attempts[0].reason == "single_source"
    assert no_fam.decision.provenance.resolution is not None
    assert no_fam.decision.provenance.resolution.attempts[0].reason == "lexical_collision"
    assert all(
        group.linked == []
        for group in no_fam.decision.provenance.resolution.attempts[0].exact_matches
    )

    with lexicon_pipeline(
        tmp_path / "with_auth",
        extra_bundle,
        extra_manifest,
        profile=concordance_profile(authority_sources=["RxNorm"]),
    ) as auth_pipe:
        resolved = auth_pipe.align_artifact(auth_pipe.make_request("RxOnlyCollide"))
    assert resolved.decision.provenance.resolution is not None
    assert resolved.decision.provenance.resolution.resolved_by_tier == "concordant"
    assert [c.concept_id for c in resolved.decision.selected_concepts] == ["1001"]
