"""The MedDRA domain pack, on a synthetic MedDRA-shaped release (no MedDRA content)."""

from __future__ import annotations

import builtins
import io
import json
import zipfile
from pathlib import Path
from typing import Any

import duckdb
import pytest
from tests import meddra_support as toy

from biosemalign.exceptions import ConfigurationError, LexiconError
from biosemalign.knowledge.lexicon.build import build_lexicon, load_declaration
from biosemalign.settings import Settings

HPC = Settings(_env_file=None, deployment_environment="hpc")  # type: ignore[call-arg]


def _import(source: Path, output: Path, **options: Any) -> Any:
    from biosemalign.domains.meddra.tools.ascii_import import import_meddra

    return import_meddra(source, output, settings=options.pop("settings", HPC), **options)


def _table(directory: Path, name: str) -> list[tuple[Any, ...]]:
    return duckdb.sql(f"SELECT * FROM '{directory / name}.parquet' ORDER BY ALL").fetchall()


def _edges(directory: Path, predicate: str) -> set[tuple[str, str]]:
    return {
        (row[0], row[1])
        for row in duckdb.sql(
            f"SELECT concept_code_1, concept_code_2 FROM '{directory / 'relationships.parquet'}' "
            f"WHERE predicate = '{predicate}'"
        ).fetchall()
    }


@pytest.fixture(scope="module")
def imported(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Any]:
    root = tmp_path_factory.mktemp("meddra")
    source = toy.write_release(root / "release")
    output = root / "tables"
    return output, _import(source, output)


def test_import_writes_classes_names_and_lowest_level_terms(imported: tuple[Path, Any]) -> None:
    output, report = imported
    concepts = {row[1]: row for row in _table(output, "concepts")}
    assert {code: row[3] for code, row in concepts.items()} == {
        **dict.fromkeys(toy.SOCS, "SOC"),
        **dict.fromkeys(toy.HLGTS, "HLGT"),
        **dict.fromkeys(toy.HLTS, "HLT"),
        **dict.fromkeys(toy.PTS, "PT"),
    }
    assert concepts[toy.PT_CANCER][2] == "Toy gland cancer"
    assert {row[0] for row in concepts.values()} == {"MedDRA"}

    synonyms = {
        (row[1], row[2]): row
        for row in duckdb.sql(
            "SELECT vocabulary_id, concept_code, synonym, synonym_type, source_code "
            f"FROM '{output / 'synonyms.parquet'}'"
        ).fetchall()
    }
    assert synonyms[(toy.PT_CANCER, "Toy gland carcinoma")][3:] == ("llt", toy.LLT_CARCINOMA)
    assert synonyms[(toy.PT_CANCER, "Toy gland ca old term")][3:] == ("llt_noncurrent", toy.LLT_OLD)
    assert synonyms[(toy.PT_CANCER, "Toy gland cancer")][3:] == ("llt", toy.PT_CANCER)
    assert len(synonyms) == len(toy.LLTS)

    xrefs = {
        (row[3], row[1])
        for row in duckdb.sql(
            f"SELECT vocabulary_id, concept_code, key_type, key_value FROM '{output / 'xrefs.parquet'}'"
        ).fetchall()
        if row[2] == "MEDDRA_LLT"
    }
    assert xrefs == {(llt, pt) for llt, (_, pt, _) in toy.LLTS.items()}

    assert report.release == toy.RELEASE
    assert report.language == "English"


def test_import_keeps_the_primary_axis_in_the_predicate(imported: tuple[Path, Any]) -> None:
    output, _ = imported
    assert _edges(output, "is_a_primary") == {
        (toy.PT_CANCER, toy.HLT_MALIGNANT),
        (toy.PT_MEDULLARY, toy.HLT_MALIGNANT),
        (toy.PT_ADENOMA, toy.HLT_BENIGN),
        (toy.PT_MARKER, toy.HLT_FUNCTION),
        (toy.PT_METASTASES_TO, toy.HLT_METASTASES),
        (toy.PT_METASTATIC, toy.HLT_MALIGNANT),
    }
    assert _edges(output, "is_a_secondary") == {(toy.PT_MEDULLARY, toy.HLT_SECRETING)}
    assert _edges(output, "is_a") == {
        (toy.HLT_MALIGNANT, toy.HLGT_GLAND_NEOPLASMS),
        (toy.HLT_MALIGNANT, toy.HLGT_GLAND_DISORDERS),
        (toy.HLT_BENIGN, toy.HLGT_GLAND_NEOPLASMS),
        (toy.HLT_FUNCTION, toy.HLGT_INVESTIGATIONS),
        (toy.HLT_METASTASES, toy.HLGT_METASTASES),
        (toy.HLT_SECRETING, toy.HLGT_GLAND_DISORDERS),
        (toy.HLGT_GLAND_NEOPLASMS, toy.SOC_NEOPLASMS),
        (toy.HLGT_GLAND_DISORDERS, toy.SOC_ENDOCRINE),
        (toy.HLGT_INVESTIGATIONS, toy.SOC_INVESTIGATIONS),
        (toy.HLGT_METASTASES, toy.SOC_NEOPLASMS),
    }
    assert _edges(output, "primary_soc") == {(pt, soc) for pt, (_, soc) in toy.PTS.items()}
    assert _edges(output, "secondary_soc") == {
        (toy.PT_CANCER, toy.SOC_ENDOCRINE),
        (toy.PT_MEDULLARY, toy.SOC_ENDOCRINE),
        (toy.PT_METASTATIC, toy.SOC_ENDOCRINE),
    }


def test_import_report_counts_the_structure(imported: tuple[Path, Any]) -> None:
    output, report = imported
    assert report.class_counts == {"SOC": 3, "HLGT": 4, "HLT": 5, "PT": 6}
    assert (report.llt_current, report.llt_noncurrent) == (8, 1)
    assert report.pts_with_several_hlts == 1
    assert report.hlts_with_several_hlgts == 1
    assert report.hlgts_with_several_socs == 0
    assert report.pts_without_primary_path == 0
    assert report.ignored_files == [
        "intl_ord.asc",
        "meddra_history_english.asc",
        "smq_content.asc",
        "smq_list.asc",
    ]
    assert report.cross_check == {
        "hlt_pt": 0,
        "hlgt_hlt": 0,
        "soc_hlgt": 0,
        "hlt_names": 0,
        "hlgt_names": 0,
        "pt_primary_soc": 0,
    }
    written = json.loads((output / "import_report.json").read_text())
    assert written["pts_with_several_hlts"] == 1
    declaration = load_declaration(output / "vocabularies.yaml")
    (vocabulary,) = declaration.vocabularies
    assert (vocabulary.vocabulary_id, vocabulary.release) == ("MedDRA", toy.RELEASE)
    assert vocabulary.license_class == "restricted"


def test_import_never_opens_smq_files(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    opened: list[str] = []
    real_open = io.open
    real_zip_open = zipfile.ZipFile.open

    def spy(file: Any, *args: Any, **kwargs: Any) -> Any:
        opened.append(str(file))
        return real_open(file, *args, **kwargs)

    def zip_spy(self: zipfile.ZipFile, name: Any, *args: Any, **kwargs: Any) -> Any:
        opened.append(str(getattr(name, "filename", name)))
        return real_zip_open(self, name, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", spy)
    monkeypatch.setattr(io, "open", spy)
    monkeypatch.setattr(zipfile.ZipFile, "open", zip_spy)
    folder = toy.write_release(tmp_path / "folder")
    archive = toy.write_release(tmp_path / "zipped", as_zip=True)
    opened.clear()
    _import(folder, tmp_path / "out1")
    _import(archive, tmp_path / "out2")
    assert opened, "the spy saw no reads"
    assert not [name for name in opened if "smq" in Path(name).name]
    assert not [name for name in opened if "history" in Path(name).name]


def test_required_files_alone_give_the_same_tables(
    imported: tuple[Path, Any], tmp_path: Path
) -> None:
    full, _ = imported
    source = toy.write_release(tmp_path / "minimal", optional=False, smq=False)
    minimal = tmp_path / "tables"
    report = _import(source, minimal, release=toy.RELEASE)
    for name in ("concepts", "synonyms", "relationships", "xrefs"):
        assert _table(minimal, name) == _table(full, name), name
    assert report.cross_check == {"pt_primary_soc": 0}
    assert report.language is None


def test_zip_release_gives_the_same_tables(imported: tuple[Path, Any], tmp_path: Path) -> None:
    full, _ = imported
    archive = toy.write_release(tmp_path / "zipped", as_zip=True)
    output = tmp_path / "tables"
    report = _import(archive, output)
    for name in ("concepts", "synonyms", "relationships", "xrefs"):
        assert _table(output, name) == _table(full, name), name
    assert "smq_list.asc" in report.ignored_files


def test_imported_tables_build_a_bundle(imported: tuple[Path, Any], tmp_path: Path) -> None:
    output, _ = imported
    manifest = build_lexicon(
        output, tmp_path / "bundle", declaration=load_declaration(output / "vocabularies.yaml")
    )
    assert manifest.row_counts["concepts:MedDRA"] == 18
    assert manifest.vocabulary("MedDRA").license_class == "restricted"  # type: ignore[union-attr]


def test_cross_check_counts_disagreements(tmp_path: Path) -> None:
    source = toy.write_release(tmp_path / "release")
    with (source / "hlt_pt.asc").open("a", encoding="utf-8", newline="") as handle:
        handle.write(f"{toy.HLT_BENIGN}${toy.PT_MARKER}$\r\n")
    pt_lines = (source / "pt.asc").read_text(encoding="utf-8").splitlines(keepends=True)
    fields = pt_lines[0].split("$")
    fields[3] = toy.SOC_ENDOCRINE
    pt_lines[0] = "$".join(fields)
    (source / "pt.asc").write_text("".join(pt_lines), encoding="utf-8", newline="")
    report = _import(source, tmp_path / "tables")
    assert report.cross_check["hlt_pt"] == 1
    assert report.cross_check["pt_primary_soc"] == 1


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ("missing_mdhier", "mdhier.asc"),
        ("release_mismatch", "release 98.0 was requested"),
        ("dangling_llt", "point at PTs absent from pt.asc"),
        ("short_row", "expected 11 fields"),
    ],
)
def test_import_refuses_inconsistent_releases(tmp_path: Path, change: str, message: str) -> None:
    source = toy.write_release(tmp_path / "release")
    options: dict[str, Any] = {}
    if change == "missing_mdhier":
        (source / "mdhier.asc").unlink()
    elif change == "release_mismatch":
        options["release"] = "98.0"
    elif change == "dangling_llt":
        with (source / "llt.asc").open("a", encoding="utf-8", newline="") as handle:
            handle.write("10000499$Dangling$10009999$$$$$$$Y$$\r\n")
    else:
        with (source / "llt.asc").open("a", encoding="utf-8", newline="") as handle:
            handle.write("10000499$Short$\r\n")
    with pytest.raises(LexiconError, match=message):
        _import(source, tmp_path / "tables", **options)


def test_import_needs_a_release_and_an_empty_output(tmp_path: Path) -> None:
    source = toy.write_release(tmp_path / "release", optional=False)
    with pytest.raises(LexiconError, match="pass release"):
        _import(source, tmp_path / "tables")
    _import(source, tmp_path / "tables", release=toy.RELEASE)
    with pytest.raises(LexiconError, match="already holds"):
        _import(source, tmp_path / "tables", release=toy.RELEASE)
    _import(source, tmp_path / "tables", release=toy.RELEASE, overwrite=True)
    with pytest.raises(LexiconError, match="does not exist"):
        _import(tmp_path / "nowhere", tmp_path / "other", release=toy.RELEASE)


@pytest.mark.parametrize("environment", [None, "local"])
def test_import_refuses_outside_restricted_environments(
    tmp_path: Path, environment: str | None
) -> None:
    source = toy.write_release(tmp_path / "release")
    settings = Settings(_env_file=None, deployment_environment=environment)  # type: ignore[call-arg]
    with pytest.raises(ConfigurationError, match="MedDRA"):
        _import(source, tmp_path / "tables", settings=settings)
    assert not (tmp_path / "tables").exists()


# -- pack, spec and Arm 1 --------------------------------------------------------


@pytest.fixture(scope="module")
def toy_bundle(imported: tuple[Path, Any], tmp_path_factory: pytest.TempPathFactory) -> Any:
    output, _ = imported
    bundle = tmp_path_factory.mktemp("meddra_bundle") / "bundle"
    manifest = build_lexicon(
        output, bundle, declaration=load_declaration(output / "vocabularies.yaml")
    )
    return bundle, manifest


def _arm1_pipeline(toy_bundle: Any, tmp_path: Path, environment: str | None = "hpc") -> Any:
    from tests.support import synthetic_settings

    from biosemalign import BioSemAlign
    from biosemalign.profiles.loader import load_profile
    from biosemalign.storage.cache import ResponseCache

    bundle, manifest = toy_bundle
    settings = synthetic_settings(
        tmp_path / "cache",
        lexicon_path=bundle,
        lexicon_sha256=manifest.bundle_sha256,
        deployment_environment=environment,
    )
    return BioSemAlign(
        load_profile("meddra_arm1_hlt"),
        settings=settings,
        cache=ResponseCache(tmp_path / "cache", mode=settings.mode),
    )


def test_pack_registers_spec_profile_fields_and_tools() -> None:
    from biosemalign.knowledge.lexicon import get_lexicon_tool
    from biosemalign.plugins import BUILTIN_DOMAINS, loaded_domains
    from biosemalign.profiles.loader import available_profiles, load_profile
    from biosemalign.targets import builtin_specs
    from biosemalign.testing import check_domain_pack_contract, check_target_spec_contract

    assert BUILTIN_DOMAINS["meddra"] == "biosemalign.domains.meddra"
    profile = load_profile("meddra_arm1_hlt")
    assert "meddra" in loaded_domains()
    assert "meddra_arm1_hlt" in available_profiles()
    spec = builtin_specs()["meddra"]
    assert spec.subsumption == ["is_a_primary", "is_a_secondary", "is_a"]
    assert set(spec.granularities) == {"PT", "HLT", "HLGT", "SOC"}
    check_target_spec_contract(spec)
    check_domain_pack_contract("meddra")
    assert get_lexicon_tool("import_meddra").__name__ == "import_meddra"
    blinded = {f.name for f in profile.context.fields if f.blinded}
    assert blinded == {"indication", "drug_role"}


def test_arm1_groups_sibling_pts_under_the_anchor_hlt(toy_bundle: Any, tmp_path: Path) -> None:
    from biosemalign import verify_artifact

    with _arm1_pipeline(toy_bundle, tmp_path) as pipeline:
        artifact = pipeline.propose_concept_set(pipeline.make_request("Toy gland carcinoma"))
        profile = pipeline.profile
    members = {m.concept_code: m for m in artifact.decision.members}
    assert set(members) == {toy.PT_CANCER, toy.PT_MEDULLARY, toy.PT_METASTATIC}
    assert members[toy.PT_CANCER].relation.value == "EXACT"
    assert {m.scope for m in members.values()} == {"narrow"}
    assert [s.predicate for s in members[toy.PT_MEDULLARY].path] == [
        "is_a_primary",
        "is_a_primary",
    ]
    assert "Toy gland neoplasms malignant HLT" in members[toy.PT_MEDULLARY].reason
    assert verify_artifact(artifact, profile=profile).valid


def test_arm1_reaches_secondary_hlts_of_a_multiaxial_pt(toy_bundle: Any, tmp_path: Path) -> None:
    with _arm1_pipeline(toy_bundle, tmp_path) as pipeline:
        artifact = pipeline.propose_concept_set(pipeline.make_request("Toy MGC"))
    members = {m.concept_code: m for m in artifact.decision.members}
    # The medullary PT's primary HLT gives its siblings; its secondary HLT has no other PT.
    assert set(members) == {toy.PT_MEDULLARY, toy.PT_CANCER, toy.PT_METASTATIC}


def test_arm1_refuses_the_bundle_outside_restricted_environments(
    toy_bundle: Any, tmp_path: Path
) -> None:
    with pytest.raises(ConfigurationError, match="MedDRA"):
        _arm1_pipeline(toy_bundle, tmp_path, environment="local").__enter__()


# -- SMQ -> gold -------------------------------------------------------------------


def test_smq_becomes_a_gold_set_with_children_llts_and_scopes(tmp_path: Path) -> None:
    from biosemalign.domains.meddra.tools.smq_gold import smq_to_gold

    source = toy.write_release(tmp_path / "release")
    gold = smq_to_gold(source, toy.SMQ_PARENT, settings=HPC)
    assert gold.source == "smq"
    assert gold.terminology == "MedDRA"
    assert gold.terminology_release == toy.RELEASE
    assert {m.concept_code: m.scope for m in gold.members} == {
        toy.PT_CANCER: "narrow",  # narrow in the parent beats broad through the child's LLT
        toy.PT_MEDULLARY: "narrow",
        toy.PT_METASTATIC: "broad",
    }
    assert {m.concept_code: m.label for m in gold.members}[toy.PT_CANCER] == "Toy gland cancer"
    assert toy.SMQ_PARENT in (gold.source_detail or "")
    assert "1 inactive" in (gold.notes or "")

    child = smq_to_gold(source, "toy medullary TUMOURS (smq)", settings=HPC)
    assert {m.concept_code: m.scope for m in child.members} == {
        toy.PT_MEDULLARY: "narrow",
        toy.PT_CANCER: "broad",
    }
    assert "1 LLT" in (child.notes or "")

    out = tmp_path / "gold" / "smq.json"
    written = smq_to_gold(source, toy.SMQ_CHILD, output=out, settings=HPC)
    from biosemalign.schemas.evaluation import GoldConceptSet

    assert GoldConceptSet.model_validate_json(out.read_text()) == written


def test_smq_gold_refuses_bundles_unknown_smqs_and_open_environments(
    tmp_path: Path, toy_bundle: Any
) -> None:
    from biosemalign.domains.meddra.tools.smq_gold import smq_to_gold

    source = toy.write_release(tmp_path / "release")
    bundle, _ = toy_bundle
    with pytest.raises(LexiconError, match="bundle"):
        smq_to_gold(source, toy.SMQ_PARENT, output=bundle / "gold.json", settings=HPC)
    assert not (bundle / "gold.json").exists()
    with pytest.raises(LexiconError, match="no SMQ"):
        smq_to_gold(source, "Nothing (SMQ)", settings=HPC)
    with pytest.raises(ConfigurationError, match="MedDRA"):
        smq_to_gold(source, toy.SMQ_PARENT, settings=Settings(_env_file=None))  # type: ignore[call-arg]
    from biosemalign.knowledge.lexicon import get_lexicon_tool

    assert get_lexicon_tool("gold_meddra_smq") is smq_to_gold


def test_phenotyping_manifest_records_real_rules_and_no_remote_endpoints(
    toy_bundle: Any, tmp_path: Path
) -> None:
    from biosemalign.run_manifest import build_run_manifest
    from biosemalign.util import utc_now
    from biosemalign.workflows.phenotyping import PhenotypingWorkflow

    with _arm1_pipeline(toy_bundle, tmp_path) as pipeline:
        pipeline.propose_concept_set(pipeline.make_request("Toy gland carcinoma"))
        manifest = build_run_manifest(
            pipeline=pipeline,
            run_id="arm1",
            started_at=utc_now(),
            input_sha256="c" * 64,
            output_paths=[],
            record_counts={"proposed_members": 3},
        )
    assert manifest.resource_endpoints == {}
    assert manifest.validation_rules_version == PhenotypingWorkflow.rules_version
    assert manifest.routing_policy_version == PhenotypingWorkflow.rules_version
    assert [r.resource_name for r in manifest.resources] == ["MedDRA"]


# -- fixes from the Phase 1 review --------------------------------------------------


def test_embedding_and_audit_refuse_restricted_bundles_outside_restricted_environments(
    toy_bundle: Any, tmp_path: Path
) -> None:
    from biosemalign.knowledge.lexicon.audit import audit_bundle
    from biosemalign.knowledge.lexicon.embeddings import HashingEncoder, build_embedding_index

    bundle, _ = toy_bundle
    local = Settings(_env_file=None, deployment_environment="local")  # type: ignore[call-arg]
    with pytest.raises(ConfigurationError, match="MedDRA"):
        build_embedding_index(bundle, HashingEncoder(16), name="toy", settings=local)
    assert not list(bundle.glob("embeddings-toy*"))
    with pytest.raises(ConfigurationError, match="MedDRA"):
        audit_bundle(bundle, tmp_path / "audit", target="MedDRA", settings=local)


def test_smq_gold_skips_inactive_child_smq_links(tmp_path: Path) -> None:
    from biosemalign.domains.meddra.tools.smq_gold import smq_to_gold

    source = toy.write_release(tmp_path / "release")
    content = (source / "smq_content.asc").read_text(encoding="utf-8")
    link = f"{toy.SMQ_PARENT}${toy.SMQ_CHILD}$0$0$A$0$A$"
    assert link in content
    (source / "smq_content.asc").write_text(
        content.replace(link, f"{toy.SMQ_PARENT}${toy.SMQ_CHILD}$0$0$A$0$I$"),
        encoding="utf-8",
        newline="",
    )
    gold = smq_to_gold(source, toy.SMQ_PARENT, settings=HPC)
    assert toy.PT_MEDULLARY not in {m.concept_code for m in gold.members}
