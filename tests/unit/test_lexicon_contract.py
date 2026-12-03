"""Lexicon contract 1.1: definitions, synonym source codes, typed synonyms, licence classes.

Every code and name here is invented.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import duckdb
import pytest

from biosemalign.enums import ResourceMode, RetrievalChannel
from biosemalign.exceptions import ConfigurationError, LexiconError
from biosemalign.knowledge.lexicon.build import build_lexicon, file_sha256
from biosemalign.knowledge.lexicon.contract import (
    LEXICON_CONTRACT_VERSION,
    LexiconDeclaration,
    LexiconManifest,
    VocabularyDeclaration,
    bundle_digest,
    merge_declarations,
)
from biosemalign.knowledge.lexicon.licensing import require_license_environment
from biosemalign.knowledge.providers.lexicon import LexiconProvider, LexiconStore
from biosemalign.settings import Settings
from biosemalign.workflows.coding.bulk import code_terms

DECLARATION = LexiconDeclaration.model_validate(
    {
        "vocabularies": [
            {"vocabulary_id": "ToyTerm", "release": "toy-1", "license_class": "open"},
            {"vocabulary_id": "ToyBridge", "release": "bridge-1"},
        ]
    }
)


def _write(directory: Path, name: str, rows: list[dict[str, Any]]) -> None:
    with (directory / f"{name}.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _concept(code: str, name: str, klass: str = "PT") -> dict[str, Any]:
    return {
        "vocabulary_id": "ToyTerm",
        "concept_code": code,
        "concept_name": name,
        "concept_class": klass,
    }


def _synonym(
    code: str, text: str, kind: str, source_code: str = "", vocabulary: str = "ToyTerm"
) -> dict[str, Any]:
    return {
        "vocabulary_id": vocabulary,
        "concept_code": code,
        "synonym": text,
        "synonym_type": kind,
        "source": "",
        "source_code": source_code,
    }


def _sources(root: Path) -> Path:
    source = root / "source"
    source.mkdir(parents=True)
    _write(
        source,
        "concepts",
        [
            _concept("100", "Toy finding alpha"),
            _concept("200", "Toy finding beta"),
            _concept("900", "Toy group", "HLT"),
            {
                "vocabulary_id": "ToyBridge",
                "concept_code": "B1",
                "concept_name": "Bridge alpha",
                "concept_class": "disease",
            },
        ],
    )
    _write(
        source,
        "synonyms",
        [
            # A same-code lower-level term repeats the preferred name; the
            # preferred row must keep its type.
            _synonym("100", "Toy finding alpha", "llt", "100"),
            _synonym("100", "Alpha lower term", "llt", "101"),
            _synonym("100", "Old alpha lower term", "llt_noncurrent", "102"),
            _synonym("100", "Alpha broad cousin", "broad"),
            _synonym("100", "Alpha narrow child", "narrow"),
            _synonym("100", "Alpha related idea", "related"),
            _synonym("200", "Beta exact twin", "exact"),
            _synonym("200", "Beta exact twin", "broad"),
        ],
    )
    _write(
        source,
        "relationships",
        [
            {
                "vocabulary_id_1": "ToyTerm",
                "concept_code_1": "100",
                "predicate": "is_a_primary",
                "vocabulary_id_2": "ToyTerm",
                "concept_code_2": "900",
            }
        ],
    )
    _write(
        source,
        "xrefs",
        [
            {
                "vocabulary_id": "ToyTerm",
                "concept_code": "100",
                "key_type": "TOY_LLT",
                "key_value": "101",
            },
            {
                "vocabulary_id": "ToyTerm",
                "concept_code": "100",
                "key_type": "CUI",
                "key_value": "C0001",
            },
            {
                "vocabulary_id": "ToyBridge",
                "concept_code": "B1",
                "key_type": "CUI",
                "key_value": "C0001",
            },
        ],
    )
    _write(
        source,
        "definitions",
        [
            {
                "vocabulary_id": "ToyTerm",
                "concept_code": "100",
                "definition": "An invented finding used in tests.",
                "source": "ToyDefs",
            },
            {
                "vocabulary_id": "ToyTerm",
                "concept_code": "100",
                "definition": "A second invented definition.",
                "source": "",
            },
        ],
    )
    return source


@pytest.fixture(scope="module")
def bundle(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, LexiconManifest]:
    root = tmp_path_factory.mktemp("contract11")
    out = root / "bundle"
    return out, build_lexicon(_sources(root), out, declaration=DECLARATION)


@pytest.fixture
def store(bundle: tuple[Path, LexiconManifest]) -> Any:
    opened = LexiconStore(bundle[0])
    yield opened
    opened.close()


def test_new_bundles_use_contract_1_1_and_count_definitions(
    bundle: tuple[Path, LexiconManifest],
) -> None:
    _, manifest = bundle
    assert manifest.contract_version == LEXICON_CONTRACT_VERSION == "1.1"
    assert manifest.row_counts["definitions"] == 2
    assert manifest.vocabulary("ToyTerm").license_class == "open"  # type: ignore[union-attr]


def test_definitions_are_served_and_filled_into_candidates(store: LexiconStore) -> None:
    assert store.definitions("ToyTerm", ["100", "200"]) == {
        "100": [
            ("A second invented definition.", "ToyTerm"),
            ("An invented finding used in tests.", "ToyDefs"),
        ]
    }
    provider = LexiconProvider(store, "ToyTerm", mode=ResourceMode.FROZEN)
    candidate = provider.lookup("100")
    assert candidate is not None
    assert [(d.text, d.source) for d in candidate.definitions] == [
        ("A second invented definition.", "ToyTerm"),
        ("An invented finding used in tests.", "ToyDefs"),
    ]
    beta = provider.lookup("200")
    assert beta is not None and beta.definitions == []


def test_exact_lookup_skips_broad_narrow_and_related_synonyms(store: LexiconStore) -> None:
    assert [h.concept_code for h in store.exact("Alpha lower term", ["ToyTerm"])] == ["100"]
    assert [h.concept_code for h in store.exact("Old alpha lower term", ["ToyTerm"])] == ["100"]
    for text in ("Alpha broad cousin", "Alpha narrow child", "Alpha related idea"):
        assert store.exact(text, ["ToyTerm"]) == []
    # The same name typed both exact and broad keeps the stronger type.
    assert [h.concept_code for h in store.exact("Beta exact twin", ["ToyTerm"])] == ["200"]
    # Typed synonyms stay searchable by ranked retrieval.
    assert "100" in [h.concept_code for h in store.bm25("broad cousin", ["ToyTerm"], 5)]


def test_preferred_name_outranks_a_lower_level_twin(store: LexiconStore) -> None:
    rows = store._rows(
        "SELECT synonym_type, source_code FROM synonyms WHERE vocabulary_id = 'ToyTerm' "
        "AND concept_code = '100' AND synonym = 'Toy finding alpha'"
    )
    assert rows == [("preferred", None)]


def test_matched_source_code_becomes_the_atom_id(store: LexiconStore) -> None:
    provider = LexiconProvider(store, "ToyTerm", mode=ResourceMode.FROZEN)
    (candidate,) = provider.search("Alpha lower term", top_k=5)
    (evidence,) = candidate.retrieval_evidence
    assert evidence.channel is RetrievalChannel.NORMALIZED_LOOKUP
    assert evidence.source_atom_id == "101"
    (preferred,) = provider.search("Toy finding alpha", top_k=5)
    assert preferred.retrieval_evidence[0].source_atom_id != "100"


def test_codes_for_key_finds_concepts_by_cross_reference(store: LexiconStore) -> None:
    assert store.codes_for_key("TOY_LLT", "101") == [("ToyTerm", "100")]
    assert store.codes_for_key("CUI", "C0001") == [("ToyBridge", "B1"), ("ToyTerm", "100")]
    assert store.codes_for_key("CUI", "C0001", vocabularies=["ToyTerm"]) == [("ToyTerm", "100")]
    # A concept's own identity is a key too.
    assert store.codes_for_key("ToyTerm", "200") == [("ToyTerm", "200")]
    assert store.codes_for_key("ToyTerm", "nope") == []
    assert store.codes_for_key("CUI", "C9999") == []


def test_incoming_edges_are_indexed(store: LexiconStore) -> None:
    indexes = {row[0] for row in store._rows("SELECT index_name FROM duckdb_indexes()")}
    assert "relationships_object" in indexes
    edges = store.incoming_relationships("ToyTerm", ["900"], ["is_a_primary"])
    assert [(e.subject, e.predicate) for e in edges] == [("100", "is_a_primary")]


def test_bulk_coding_skips_typed_synonyms_like_exact_lookup(
    bundle: tuple[Path, LexiconManifest], tmp_path: Path
) -> None:
    terms = tmp_path / "terms.csv"
    _write(
        terms.parent,
        "terms",
        [
            {"id": "1", "text": "Alpha lower term"},
            {"id": "2", "text": "Alpha broad cousin"},
            {"id": "3", "text": "Toy finding alpha"},
        ],
    )
    out = tmp_path / "coded"
    code_terms(bundle[0], terms, out, text_column="text", id_columns=["id"], target="ToyTerm")
    rows = duckdb.sql(
        f"SELECT normalized, concept_code, matched_preferred_name FROM '{out / 'codes.parquet'}' "
        "ORDER BY normalized"
    ).fetchall()
    assert rows == [("alpha lower term", "100", False), ("toy finding alpha", "100", True)]


def _downgrade_to_1_0(bundle: Path) -> None:
    """Rewrite a bundle as contract 1.0 wrote it: no definitions, no source codes."""
    manifest = LexiconManifest.model_validate_json((bundle / "manifest.json").read_text())
    index = bundle / manifest.index_file
    con = duckdb.connect(str(index))
    con.execute("DROP TABLE definitions")
    con.execute("DROP INDEX relationships_object")
    con.execute("DROP INDEX synonyms_normalized")
    con.execute("DROP INDEX synonyms_concept")
    con.execute("ALTER TABLE synonyms DROP COLUMN source_code")
    con.execute("CREATE INDEX synonyms_normalized ON synonyms (normalized)")
    con.execute("CREATE INDEX synonyms_concept ON synonyms (vocabulary_id, concept_code)")
    con.execute("CHECKPOINT")
    con.close()
    payload = manifest.model_dump(mode="json")
    payload["contract_version"] = "1.0"
    payload["index_sha256"] = file_sha256(index)
    payload["bundle_sha256"] = bundle_digest(
        contract_version="1.0",
        normalizer_version=manifest.normalizer_version,
        index_sha256=payload["index_sha256"],
        vocabularies=manifest.vocabularies,
        source_aliases=manifest.source_aliases,
    )
    (bundle / "manifest.json").write_text(json.dumps(payload))


def test_contract_1_0_bundles_still_open(tmp_path: Path) -> None:
    out = tmp_path / "bundle"
    build_lexicon(_sources(tmp_path), out, declaration=DECLARATION)
    _downgrade_to_1_0(out)
    store = LexiconStore(out)
    try:
        assert store.manifest.contract_version == "1.0"
        assert store.definitions("ToyTerm", ["100"]) == {}
        provider = LexiconProvider(store, "ToyTerm", mode=ResourceMode.FROZEN)
        (candidate,) = provider.search("Alpha lower term", top_k=5)
        assert candidate.definitions == []
        assert candidate.retrieval_evidence[0].source_atom_id is not None
        assert store.codes_for_key("TOY_LLT", "101") == [("ToyTerm", "100")]
    finally:
        store.close()


def test_definitions_are_validated(tmp_path: Path) -> None:
    source = _sources(tmp_path)
    _write(
        source,
        "definitions",
        [
            {"vocabulary_id": "ToyTerm", "concept_code": "404", "definition": "dangling"},
            {"vocabulary_id": "ToyTerm", "concept_code": "100", "definition": " "},
        ],
    )
    with pytest.raises(LexiconError) as excinfo:
        build_lexicon(source, tmp_path / "bundle", declaration=DECLARATION)
    message = str(excinfo.value)
    assert "definitions.definition: 1 blank value(s)" in message
    assert "definitions: 1 row(s) reference concepts absent from concepts" in message


def test_licence_class_is_left_out_of_old_manifest_digests() -> None:
    plain = VocabularyDeclaration(vocabulary_id="X", release="1")
    assert "license_class" not in plain.model_dump(mode="json")
    restricted = VocabularyDeclaration(vocabulary_id="X", release="1", license_class="restricted")
    assert restricted.model_dump(mode="json")["license_class"] == "restricted"
    with pytest.raises(ValueError):
        VocabularyDeclaration(vocabulary_id="X", release="1", license_class="secret")  # type: ignore[arg-type]


def test_merge_declarations_unions_vocabularies_and_rejects_conflicts() -> None:
    first = LexiconDeclaration.model_validate(
        {
            "vocabularies": [{"vocabulary_id": "A", "release": "1"}],
            "source_aliases": {"a": "A"},
        }
    )
    second = LexiconDeclaration.model_validate(
        {
            "vocabularies": [
                {"vocabulary_id": "A", "release": "1"},
                {"vocabulary_id": "B", "release": "2", "license_class": "restricted"},
            ],
            "source_aliases": {"b": "B", "a": "A"},
            "relationship_families": [["A", "B"]],
        }
    )
    merged = merge_declarations([first, second])
    assert [v.vocabulary_id for v in merged.vocabularies] == ["A", "B"]
    assert merged.source_aliases == {"a": "A", "b": "B"}
    assert merged.relationship_families == [["A", "B"]]
    assert merge_declarations([first]) == first

    clash = LexiconDeclaration.model_validate(
        {"vocabularies": [{"vocabulary_id": "a", "release": "other"}]}
    )
    with pytest.raises(LexiconError, match="declared differently"):
        merge_declarations([first, clash])
    alias_clash = LexiconDeclaration.model_validate(
        {"vocabularies": [{"vocabulary_id": "C", "release": "1"}], "source_aliases": {"a": "C"}}
    )
    with pytest.raises(LexiconError, match="source alias 'a'"):
        merge_declarations([first, alias_clash])
    with pytest.raises(LexiconError, match="at least one"):
        merge_declarations([])


@pytest.mark.parametrize(
    ("environment", "allowed"),
    [
        (None, False),
        ("local", False),
        ("institutional_server", True),
        ("hpc", True),
        ("restricted_enclave", True),
    ],
)
def test_restricted_vocabularies_need_a_restricted_environment(
    environment: str | None, allowed: bool
) -> None:
    manifest_vocabularies = [
        VocabularyDeclaration(vocabulary_id="Open", release="1", license_class="open"),
        VocabularyDeclaration(vocabulary_id="Closed", release="1", license_class="restricted"),
    ]
    settings = Settings(deployment_environment=environment)  # type: ignore[arg-type]
    if allowed:
        require_license_environment(manifest_vocabularies, settings)
    else:
        with pytest.raises(ConfigurationError, match="Closed"):
            require_license_environment(manifest_vocabularies, settings)
    # Open and undeclared licence classes never need one.
    require_license_environment(manifest_vocabularies[:1], Settings())
    require_license_environment([VocabularyDeclaration(vocabulary_id="U", release="1")], Settings())


def test_router_refuses_restricted_bundles_outside_restricted_environments(
    tmp_path: Path,
) -> None:
    from tests.lexicon_support import lexicon_profile
    from tests.support import synthetic_settings

    from biosemalign.knowledge.router import KnowledgeRouter

    declaration = DECLARATION.model_copy(
        update={
            "vocabularies": [
                DECLARATION.vocabularies[0].model_copy(update={"license_class": "restricted"}),
                DECLARATION.vocabularies[1],
            ]
        }
    )
    out = tmp_path / "bundle"
    manifest = build_lexicon(_sources(tmp_path), out, declaration=declaration)
    profile = lexicon_profile()
    for environment in (None, "local"):
        settings = synthetic_settings(
            tmp_path / "cache",
            lexicon_path=out,
            lexicon_sha256=manifest.bundle_sha256,
            deployment_environment=environment,
        )
        with pytest.raises(ConfigurationError, match="ToyTerm"):
            KnowledgeRouter(profile, settings=settings)
    settings = synthetic_settings(
        tmp_path / "cache",
        lexicon_path=out,
        lexicon_sha256=manifest.bundle_sha256,
        deployment_environment="hpc",
    )
    with KnowledgeRouter(profile, settings=settings) as router:
        assert router.lexicon is not None
    with pytest.raises(ConfigurationError, match="ToyTerm"):
        code_terms(out, tmp_path / "missing.csv", tmp_path / "coded", text_column="text")
