"""Per-term results, the pass-on list, and cleaning passes of bulk coding."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import duckdb
import pytest
from tests.links_support import append_rows, write_csv, write_dictionary
from typer.testing import CliRunner

from biosemalign.cli import app
from biosemalign.exceptions import LexiconError
from biosemalign.knowledge.lexicon.build import build_lexicon, load_declaration
from biosemalign.modules.clean.builtin import AdapterCleaner, CleanerResult
from biosemalign.workflows.coding import code_terms, term_key

#: One name per situation Step 1 can meet.
NAMES = [
    "Alphamab",  # codes agree on one ingredient
    "Twoface",  # two codes, two different ingredients
    "Paralpha",  # one code whose own links lead to two different ingredients
    "Lonebrand",  # a code that reaches no ingredient
    "Lonebrand forte",  # another name of that code
    "deltaxin",  # a code outside the target family, with no link
    "nothing like a drug",  # no code
]

#: What the stand-in rule-based cleaner rewrites.
REWRITES = {
    "Lonebrand": "alphamab",  # unlinked, and the rewrite reaches an ingredient
    "Lonebrand forte": "lonebrand",  # unlinked, and the rewrite finds the code it already has
    "Twoface": "alphamab",  # ambiguous: must be left alone
    "Alphamab": "betaprofen",  # resolved: must be left alone
}


def _rewriter() -> AdapterCleaner:
    """A rule-based cleaner standing in for Step 2."""
    return AdapterCleaner(
        lambda text: CleanerResult(canonical_text=REWRITES.get(text)),
        op_id="test.rewrite",
        version="1.0",
    )


@pytest.fixture(scope="module")
def bundle(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The synthetic dictionary alone, plus names and keys for each result."""
    root = tmp_path_factory.mktemp("results")
    base = write_dictionary(root / "dictionary")
    append_rows(
        base / "synonyms.csv",
        [
            ("RxNorm", "10", "Twoface"),
            ("RxNorm", "11", "Twoface"),
            ("RxNorm", "44", "Lonebrand forte"),
            ("RxNorm", "10", "Amb"),
        ],
    )
    append_rows(
        base / "xrefs.csv",
        [
            ("UNII", "UNIIPARA01", "RxNorm", "10", "test"),
            ("UNII", "UNIIPARA01", "RxNorm", "11", "test"),
        ],
    )
    build_lexicon(
        base,
        root / "bundle",
        declaration=load_declaration(base / "vocabularies.yaml"),
        trigram_index=False,
    )
    return root / "bundle"


def _read(path: Path) -> list[dict[str, Any]]:
    relation = duckdb.sql(f"SELECT * FROM '{path}'")
    return [dict(zip(relation.columns, row, strict=True)) for row in relation.fetchall()]


def _terms(tmp_path: Path, names: list[str]) -> Path:
    path = tmp_path / "terms.csv"
    write_csv(path, [{"drugname": name} for name in names])
    return path


def test_each_term_gets_one_of_four_results(bundle: Path, tmp_path: Path) -> None:
    out = tmp_path / "coded"
    code_terms(bundle, _terms(tmp_path, NAMES), out, text_column="drugname")

    results = {
        t["normalized"]: (t["result"], t["result_pass"]) for t in _read(out / "terms.parquet")
    }
    assert results == {
        "alphamab": ("resolved", "exact"),
        "twoface": ("ambiguous", "exact"),
        "paralpha": ("ambiguous", "exact"),
        "lonebrand": ("unlinked", None),
        "lonebrand forte": ("unlinked", None),
        "deltaxin": ("unlinked", None),
        "nothing like a drug": ("uncoded", None),
    }
    passed_on = _read(out / "pass_on.parquet")
    assert [(p["normalized"], p["sample_text"], p["result"]) for p in passed_on] == [
        ("deltaxin", "deltaxin", "unlinked"),
        ("lonebrand", "Lonebrand", "unlinked"),
        ("lonebrand forte", "Lonebrand forte", "unlinked"),
        ("nothing like a drug", "nothing like a drug", "uncoded"),
        ("paralpha", "Paralpha", "ambiguous"),
        ("twoface", "Twoface", "ambiguous"),
    ]
    assert all(
        p["occurrences"] == 1 and p["term_key"] == term_key(p["normalized"]) for p in passed_on
    )
    assert not (out / "uncoded.parquet").exists()


def test_short_names_resolve_like_any_other(bundle: Path, tmp_path: Path) -> None:
    out = tmp_path / "coded"
    code_terms(bundle, _terms(tmp_path, ["Amb"]), out, text_column="drugname")
    [term] = _read(out / "terms.parquet")
    assert (term["normalized"], term["result"], term["target_ingredients"]) == (
        "amb",
        "resolved",
        ["RxNorm:10"],
    )


def test_overwrite_removes_the_old_uncoded_list(bundle: Path, tmp_path: Path) -> None:
    out = tmp_path / "coded"
    terms = _terms(tmp_path, ["Alphamab"])
    code_terms(bundle, terms, out, text_column="drugname")
    (out / "uncoded.parquet").write_bytes(b"left by an older coder")
    code_terms(bundle, terms, out, text_column="drugname", overwrite=True)
    assert not (out / "uncoded.parquet").exists()


def test_cleaning_runs_on_unlinked_and_uncoded_terms_only(bundle: Path, tmp_path: Path) -> None:
    out = tmp_path / "coded"
    report = code_terms(
        bundle, _terms(tmp_path, NAMES), out, text_column="drugname", cleaners=[_rewriter()]
    )

    rows = {t["normalized"]: t for t in _read(out / "terms.parquet")}
    assert {name: (t["result"], t["result_pass"]) for name, t in rows.items()} == {
        "alphamab": ("resolved", "exact"),
        "twoface": ("ambiguous", "exact"),
        "paralpha": ("ambiguous", "exact"),
        "lonebrand": ("resolved", "cleaned"),
        "lonebrand forte": ("unlinked", None),
        "deltaxin": ("unlinked", None),
        "nothing like a drug": ("uncoded", None),
    }
    # The rewritten name's codes join the record beside the exact pass's code.
    lonebrand = rows["lonebrand"]
    assert (lonebrand["codes"], lonebrand["target_ingredients"]) == (9, ["RxNorm:10"])
    assert (lonebrand["coding_pass"], lonebrand["cleaned_query"], lonebrand["cleaned_by"]) == (
        "exact",
        "alphamab",
        ["test.rewrite"],
    )
    passes = {
        (c["normalized"], c["vocabulary_id"], c["concept_code"]): c["coding_pass"]
        for c in _read(out / "codes.parquet")
    }
    assert passes[("lonebrand", "RxNorm", "44")] == "exact"
    assert passes[("lonebrand", "RxNorm", "10")] == "cleaned"
    # Step 2 never touches a name Step 1 settled, whether resolved or ambiguous.
    settled = {p for (name, _, _), p in passes.items() if name in {"alphamab", "twoface"}}
    assert settled == {"exact"}
    assert [p["normalized"] for p in _read(out / "pass_on.parquet")] == [
        "deltaxin",
        "lonebrand forte",
        "nothing like a drug",
        "paralpha",
        "twoface",
    ]
    # "Coded after cleaning" still counts names first coded by a cleaning pass.
    assert (report.coded_terms, report.coded_terms_exact, report.coded_terms_cleaned) == (6, 6, 0)


def test_a_code_is_recorded_once_per_term_across_passes(bundle: Path, tmp_path: Path) -> None:
    out = tmp_path / "coded"
    code_terms(
        bundle,
        _terms(tmp_path, ["Lonebrand forte"]),
        out,
        text_column="drugname",
        cleaners=[_rewriter()],
    )
    codes = _read(out / "codes.parquet")
    assert [(c["vocabulary_id"], c["concept_code"], c["coding_pass"]) for c in codes] == [
        ("RxNorm", "44", "exact")
    ]
    [term] = _read(out / "terms.parquet")
    assert (term["codes"], term["result"], term["cleaned_query"]) == (1, "unlinked", None)


def test_the_pass_on_list_feeds_a_separate_cleaning_run(bundle: Path, tmp_path: Path) -> None:
    terms = _terms(tmp_path, NAMES)

    def results(name: str) -> dict[str, str]:
        return {t["normalized"]: t["result"] for t in _read(tmp_path / name / "terms.parquet")}

    code_terms(bundle, terms, tmp_path / "one_run", text_column="drugname", cleaners=[_rewriter()])
    code_terms(bundle, terms, tmp_path / "step1", text_column="drugname")
    code_terms(
        bundle,
        tmp_path / "step1" / "pass_on.parquet",
        tmp_path / "step2",
        text_column="sample_text",
        cleaners=[_rewriter()],
    )
    step1, step2, one_run = results("step1"), results("step2"), results("one_run")
    assert (step1["lonebrand"], step2["lonebrand"]) == ("unlinked", "resolved")
    # Step 1's resolved names plus Step 2's results equal one combined run.
    resolved_in_step1 = {name: r for name, r in step1.items() if r == "resolved"}
    assert {**resolved_in_step1, **step2} == one_run


def test_report_counts_terms_by_result_and_by_resolving_pass(bundle: Path, tmp_path: Path) -> None:
    out = tmp_path / "coded"
    report = code_terms(
        bundle,
        _terms(tmp_path, [*NAMES, "ALPHAMAB"]),
        out,
        text_column="drugname",
        cleaners=[_rewriter()],
    )
    assert report.by_result == {
        "resolved": {"terms": 2, "rows": 3},
        "ambiguous": {"terms": 2, "rows": 2},
        "unlinked": {"terms": 2, "rows": 2},
        "uncoded": {"terms": 1, "rows": 1},
    }
    assert report.resolved_by_pass == {
        "exact": {"terms": 1, "rows": 2},
        "cleaned": {"terms": 1, "rows": 1},
    }
    manifest = json.loads((out / "coding_manifest.json").read_text())
    assert manifest["by_result"] == report.by_result
    assert manifest["resolved_by_pass"] == report.resolved_by_pass
    assert manifest["coder"].endswith("coder 0.3.0")
    text = (out / "coding_report.md").read_text()
    assert "| Resolved (codes agree on one target) | 2 (28.6%) | 3 (37.5%) |" in text
    assert "| Ambiguous (codes disagree) | 2 (28.6%) | 2 (25.0%) |" in text
    assert "| Unlinked (codes, none reaches the target) | 2 (28.6%) | 2 (25.0%) |" in text
    assert "| Uncoded (no code) | 1 (14.3%) | 1 (12.5%) |" in text
    assert "| Passed on (`pass_on.parquet`) | 5 (71.4%) | 5 (62.5%) |" in text
    assert "| exact | 1 | 2 |" in text and "| cleaned | 1 | 1 |" in text


#: Step 1 input whose strings repeat: Step 2 must keep these record counts.
REPEATED = ["Lonebrand"] * 3 + ["Twoface"] * 2 + ["nothing like a drug", "Alphamab"]


def test_a_separate_cleaning_run_keeps_the_record_counts(bundle: Path, tmp_path: Path) -> None:
    code_terms(bundle, _terms(tmp_path, REPEATED), tmp_path / "step1", text_column="drugname")
    report = code_terms(
        bundle,
        tmp_path / "step1" / "pass_on.parquet",
        tmp_path / "step2",
        text_column="sample_text",
        count_column="occurrences",
        cleaners=[_rewriter()],
    )
    assert (report.terms, report.rows) == (3, 6)
    assert report.by_result == {
        "resolved": {"terms": 1, "rows": 3},
        "ambiguous": {"terms": 1, "rows": 2},
        "unlinked": {"terms": 0, "rows": 0},
        "uncoded": {"terms": 1, "rows": 1},
    }
    passed_on = _read(tmp_path / "step2" / "pass_on.parquet")
    assert [(p["normalized"], p["occurrences"]) for p in passed_on] == [
        ("twoface", 2),
        ("nothing like a drug", 1),
    ]


def test_a_count_column_must_hold_whole_numbers(bundle: Path, tmp_path: Path) -> None:
    terms = tmp_path / "terms.csv"
    write_csv(terms, [{"drugname": "Alphamab", "n": "2"}, {"drugname": "Twoface", "n": "zero"}])
    with pytest.raises(LexiconError, match="count column 'n'"):
        code_terms(bundle, terms, tmp_path / "bad", text_column="drugname", count_column="n")
    with pytest.raises(LexiconError, match="lacks columns"):
        code_terms(bundle, terms, tmp_path / "missing", text_column="drugname", count_column="x")


def test_the_cli_reads_a_count_column(bundle: Path, tmp_path: Path) -> None:
    code_terms(bundle, _terms(tmp_path, REPEATED), tmp_path / "step1", text_column="drugname")
    result = CliRunner().invoke(
        app,
        [
            "code",
            "--bundle",
            str(bundle),
            "--input",
            str(tmp_path / "step1" / "pass_on.parquet"),
            "--text-column",
            "sample_text",
            "--count-column",
            "occurrences",
            "--output",
            str(tmp_path / "step2"),
        ],
    )
    assert result.exit_code == 0, result.output
    assert "coded 2/3 distinct terms (5/6 rows)" in result.output
