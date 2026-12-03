"""The MedDRA phenotyping chain through the CLI, on a synthetic MedDRA-shaped release."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

from tests import meddra_support as toy
from typer.testing import CliRunner

from biosemalign.cli import app
from biosemalign.knowledge.lexicon.contract import LexiconManifest
from biosemalign.schemas.evaluation import GoldConceptSet
from biosemalign.schemas.manifest import ResearchRunManifest
from biosemalign.schemas.phenotyping import ConceptSetArtifact
from biosemalign.settings import reset_settings_cache

_runner = CliRunner()


class _Runner:
    """Each CLI run is its own process in real use, so settings are read afresh."""

    def invoke(self, *args: Any, **kwargs: Any) -> Any:
        reset_settings_cache()
        return _runner.invoke(*args, **kwargs)


runner = _Runner()


def _rate(sheet: Path, out: Path, labels: dict[str, str]) -> None:
    with sheet.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        row["rater_label"] = labels.get(row["concept_code"], "exclude")
    with out.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def test_meddra_chain_import_build_propose_pool_gold_evaluate(tmp_path: Path) -> None:
    release = toy.write_release(tmp_path / "release")
    tables, bundle = tmp_path / "tables", tmp_path / "bundle"
    env = {"BIOSEMALIGN_DEPLOYMENT_ENVIRONMENT": "hpc"}

    imported = runner.invoke(
        app,
        ["lexicon", "import", "meddra", "--source", str(release), "--output", str(tables)],
        env=env,
    )
    assert imported.exit_code == 0, imported.output
    assert "pts_with_several_hlts: 1" in imported.output
    assert "ignored: intl_ord.asc" in imported.output

    refused = runner.invoke(
        app,
        ["lexicon", "import", "meddra", "--source", str(release), "--output", str(tmp_path / "x")],
        env={"BIOSEMALIGN_DEPLOYMENT_ENVIRONMENT": "local"},
    )
    assert refused.exit_code == 2
    assert "MedDRA" in refused.output

    built = runner.invoke(
        app,
        [
            "lexicon",
            "build",
            "--source",
            str(tables),
            "--declaration",
            str(tables / "vocabularies.yaml"),
            "-o",
            str(bundle),
        ],
    )
    assert built.exit_code == 0, built.output
    manifest = LexiconManifest.model_validate_json((bundle / "manifest.json").read_text())
    env.update(
        {
            "BIOSEMALIGN_MODE": "FROZEN",
            "BIOSEMALIGN_CACHE_DIR": str(tmp_path / "cache"),
            "BIOSEMALIGN_LEXICON_PATH": str(bundle),
            "BIOSEMALIGN_LEXICON_SHA256": manifest.bundle_sha256,
        }
    )

    artifact_path, run_manifest = tmp_path / "arm1.json", tmp_path / "arm1.manifest.json"
    proposed = runner.invoke(
        app,
        [
            "phenotype",
            "propose",
            "-p",
            "meddra_arm1_hlt",
            "-t",
            "Toy gland carcinoma",
            "-o",
            str(artifact_path),
            "--manifest",
            str(run_manifest),
        ],
        env=env,
    )
    assert proposed.exit_code == 0, proposed.output
    artifact = ConceptSetArtifact.model_validate_json(artifact_path.read_text())
    assert {m.concept_code for m in artifact.decision.members} == {
        toy.PT_CANCER,
        toy.PT_MEDULLARY,
        toy.PT_METASTATIC,
    }
    recorded = ResearchRunManifest.model_validate_json(run_manifest.read_text())
    assert recorded.resource_endpoints == {}
    assert str(artifact_path) in recorded.output_sha256

    pool = tmp_path / "pool.csv"
    pooled = runner.invoke(
        app,
        ["phenotype", "pool", "-a", str(artifact_path), "--key", "k3y", "-o", str(pool)],
    )
    assert pooled.exit_code == 0, pooled.output
    assert "3 item(s)" in pooled.output
    rater_a, rater_b = tmp_path / "a.csv", tmp_path / "b.csv"
    _rate(pool, rater_a, {toy.PT_CANCER: "narrow", toy.PT_MEDULLARY: "narrow"})
    _rate(pool, rater_b, {toy.PT_CANCER: "narrow", toy.PT_MEDULLARY: "broad"})

    agreement = runner.invoke(app, ["evaluate-agreement", str(rater_a), str(rater_b)])
    assert agreement.exit_code == 0, agreement.output
    assert "items: 3" in agreement.output
    assert "binary kappa: 1.000" in agreement.output

    rater_gold = tmp_path / "gold_a.json"
    converted = runner.invoke(
        app,
        [
            "gold",
            "from-sheet",
            str(rater_a),
            "--id",
            "rater-a",
            "--name",
            "toy gland cancer",
            "--terminology",
            "MedDRA",
            "-o",
            str(rater_gold),
        ],
    )
    assert converted.exit_code == 0, converted.output
    assert len(GoldConceptSet.model_validate_json(rater_gold.read_text()).members) == 2

    smq_gold = tmp_path / "smq.json"
    smq = runner.invoke(
        app,
        [
            "gold",
            "import",
            "meddra_smq",
            "--source",
            str(release),
            "--opt",
            f"smq={toy.SMQ_PARENT}",
            "-o",
            str(smq_gold),
        ],
        env=env,
    )
    assert smq.exit_code == 0, smq.output
    assert "3 member(s)" in smq.output

    report_path = tmp_path / "report.json"
    evaluated = runner.invoke(
        app,
        [
            "evaluate-set",
            "--gold",
            str(smq_gold),
            "--artifact",
            str(artifact_path),
            "--bundle",
            "-o",
            str(report_path),
        ],
        env=env,
    )
    assert evaluated.exit_code == 0, evaluated.output
    report = json.loads(report_path.read_text())
    assert report["broad"]["tp"] == 3
    assert report["narrow"]["tp"] == 2
    assert report["gold_not_in_bundle"] == []
    assert "broad: P=1.000 R=1.000" in evaluated.output

    expansion = runner.invoke(
        app,
        [
            "evaluate-set",
            "--gold",
            str(smq_gold),
            "--artifact",
            str(artifact_path),
            "--stage",
            "expansion",
        ],
    )
    assert expansion.exit_code == 0, expansion.output
    assert "cumulative recall" in expansion.output


def test_lexicon_build_merges_repeated_declarations(tmp_path: Path) -> None:
    from tests.lexicon_support import DECLARATION, write_sources

    source = write_sources(tmp_path / "source")
    vocabularies = [v.model_dump(mode="json") for v in DECLARATION.vocabularies]
    first, second = tmp_path / "first.json", tmp_path / "second.json"
    first.write_text(
        json.dumps({"vocabularies": vocabularies[:2], "source_aliases": DECLARATION.source_aliases})
    )
    second.write_text(json.dumps({"vocabularies": vocabularies[2:]}))
    result = runner.invoke(
        app,
        [
            "lexicon",
            "build",
            "--source",
            str(source),
            "--declaration",
            str(first),
            "--declaration",
            str(second),
            "-o",
            str(tmp_path / "bundle"),
        ],
    )
    assert result.exit_code == 0, result.output
    manifest = LexiconManifest.model_validate_json(
        (tmp_path / "bundle" / "manifest.json").read_text()
    )
    assert [v.vocabulary_id for v in manifest.vocabularies] == ["RxNorm", "UNII", "MeSH", "UMLS"]

    unknown = runner.invoke(
        app,
        ["lexicon", "import", "nothing", "--source", str(source), "--output", str(tmp_path / "o")],
    )
    assert unknown.exit_code == 2
    assert "unavailable" in unknown.output
    bad_option = runner.invoke(
        app,
        [
            "lexicon",
            "import",
            "meddra",
            "--source",
            str(source),
            "-o",
            str(tmp_path / "o"),
            "--opt",
            "x",
        ],
    )
    assert bad_option.exit_code == 2
    assert "K=V" in bad_option.output
