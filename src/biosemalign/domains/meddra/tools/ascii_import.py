"""Convert a MedDRA ASCII release into lexicon contract tables.

MSSO distributes MedDRA as ``$``-delimited ASCII files. This importer reads
an explicit allowlist of them, from a release folder or the release zip, and
writes the lexicon contract tables plus a declaration, ready for
``biosemalign lexicon build``:

* SOCs, HLGTs, HLTs and PTs become concepts of the ``MedDRA`` vocabulary,
  with the class as ``concept_class``;
* every LLT becomes a synonym of its PT, typed ``llt`` (current) or
  ``llt_noncurrent``, with the LLT code as ``source_code``; it is also a
  ``MEDDRA_LLT`` equivalence key of the PT, so a code recorded at LLT level
  finds its PT;
* the multiaxial structure is kept in the predicate. A PT's link to the HLT
  on its primary path is ``is_a_primary`` and every other PT→HLT link is
  ``is_a_secondary``; HLT→HLGT and HLGT→SOC links are ``is_a``. Because an
  HLT can sit under several HLGTs, each PT also gets direct ``primary_soc``
  and ``secondary_soc`` edges.

Only ``llt``, ``pt``, ``mdhier`` and ``soc`` are required: ``mdhier`` carries
every PT→HLT→HLGT→SOC path with its codes, names and primary flag. The
optional ``hlt``, ``hlt_pt``, ``hlgt``, ``hlgt_hlt``, ``soc_hlgt`` and
release files are cross-checked against it when present. SMQ, history and
every other file is listed in the report as ignored and is never opened:
SMQs serve as gold sets for evaluation, never as bundle content.

MedDRA is licensed, so the importer runs only in an institutional server,
HPC system or restricted enclave, and declares the vocabulary
``license_class: restricted``.
"""

from __future__ import annotations

import json
import zipfile
from collections import defaultdict
from collections.abc import Callable, Iterator
from dataclasses import asdict, dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any

import yaml

from biosemalign.exceptions import LexiconError
from biosemalign.knowledge.lexicon.build import DUCKDB_CONFIG, file_sha256, require_duckdb
from biosemalign.knowledge.lexicon.contract import LexiconDeclaration, VocabularyDeclaration
from biosemalign.knowledge.lexicon.licensing import require_restricted_environment
from biosemalign.settings import Settings, get_settings

__all__ = [
    "FIELDS",
    "LLT_KEY",
    "OPTIONAL_FILES",
    "REQUIRED_FILES",
    "VOCABULARY",
    "MeddraImportReport",
    "MeddraRelease",
    "import_meddra",
    "open_release",
]

VOCABULARY = "MedDRA"
LLT_KEY = "MEDDRA_LLT"

#: Column names of each file the importer reads, in file order (MedDRA ASCII layout).
FIELDS: dict[str, tuple[str, ...]] = {
    "llt": (
        "llt_code",
        "llt_name",
        "pt_code",
        "llt_whoart_code",
        "llt_harts_code",
        "llt_costart_sym",
        "llt_icd9_code",
        "llt_icd9cm_code",
        "llt_icd10_code",
        "llt_currency",
        "llt_jart_code",
    ),
    "pt": (
        "pt_code",
        "pt_name",
        "null_field",
        "pt_soc_code",
        "pt_whoart_code",
        "pt_harts_code",
        "pt_costart_sym",
        "pt_icd9_code",
        "pt_icd9cm_code",
        "pt_icd10_code",
        "pt_jart_code",
    ),
    "mdhier": (
        "pt_code",
        "hlt_code",
        "hlgt_code",
        "soc_code",
        "pt_name",
        "hlt_name",
        "hlgt_name",
        "soc_name",
        "soc_abbrev",
        "null_field",
        "pt_soc_code",
        "primary_soc_fg",
    ),
    "soc": (
        "soc_code",
        "soc_name",
        "soc_abbrev",
        "soc_whoart_code",
        "soc_harts_code",
        "soc_costart_sym",
        "soc_icd9_code",
        "soc_icd9cm_code",
        "soc_icd10_code",
        "soc_jart_code",
    ),
    "hlt": (
        "hlt_code",
        "hlt_name",
        "hlt_whoart_code",
        "hlt_harts_code",
        "hlt_costart_sym",
        "hlt_icd9_code",
        "hlt_icd9cm_code",
        "hlt_icd10_code",
        "hlt_jart_code",
    ),
    "hlgt": (
        "hlgt_code",
        "hlgt_name",
        "hlgt_whoart_code",
        "hlgt_harts_code",
        "hlgt_costart_sym",
        "hlgt_icd9_code",
        "hlgt_icd9cm_code",
        "hlgt_icd10_code",
        "hlgt_jart_code",
    ),
    "hlt_pt": ("hlt_code", "pt_code"),
    "hlgt_hlt": ("hlgt_code", "hlt_code"),
    "soc_hlgt": ("soc_code", "hlgt_code"),
    "meddra_release": ("version", "language"),
}
REQUIRED_FILES: tuple[str, ...] = ("llt", "pt", "mdhier", "soc")
OPTIONAL_FILES: tuple[str, ...] = (
    "hlt",
    "hlt_pt",
    "hlgt",
    "hlgt_hlt",
    "soc_hlgt",
    "meddra_release",
)
_OUTPUTS = ("concepts", "synonyms", "relationships", "xrefs")
_FETCH_MANIFEST = "fetch_manifest.json"
_SUFFIX = ".asc"


@dataclass
class MeddraImportReport:
    """What an import wrote, how the release is shaped, and what was left out."""

    output_dir: str
    release: str
    language: str | None
    files_read: list[str] = field(default_factory=list)
    ignored_files: list[str] = field(default_factory=list)
    row_counts: dict[str, int] = field(default_factory=dict)
    class_counts: dict[str, int] = field(default_factory=dict)
    llt_current: int = 0
    llt_noncurrent: int = 0
    pts_with_several_hlts: int = 0
    hlts_with_several_hlgts: int = 0
    hlgts_with_several_socs: int = 0
    pts_without_primary_path: int = 0
    #: Disagreements between a cross-checked file and mdhier; 0 means agreement.
    cross_check: dict[str, int] = field(default_factory=dict)
    fetch_manifest_sha256: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class MeddraRelease:
    """Read access to the allowlisted files of a release folder or zip.

    Only files in :data:`FIELDS` can be read. A file is looked up at the top
    level or in a ``MedAscii`` folder, the layout of MSSO's release zip.
    """

    def __init__(self, source: Path) -> None:
        if not source.exists():
            raise LexiconError(f"MedDRA release {source} does not exist")
        self.source = source
        self._zip: zipfile.ZipFile | None = None
        if source.is_file():
            if not zipfile.is_zipfile(source):
                raise LexiconError(f"MedDRA release {source} is neither a folder nor a zip")
            self._zip = zipfile.ZipFile(source)
            names = [
                PurePosixPath(info.filename) for info in self._zip.infolist() if not info.is_dir()
            ]
        else:
            names = [
                PurePosixPath(path.relative_to(source).as_posix())
                for path in sorted(source.rglob("*"))
                if path.is_file()
            ]
        self._members: dict[str, str] = {}
        found: dict[str, list[PurePosixPath]] = defaultdict(list)
        for name in names:
            if name.suffix.lower() == _SUFFIX and _in_release_folder(name):
                found[name.name.lower()].append(name)
        for file_name, paths in found.items():
            if len(paths) > 1:
                raise LexiconError(
                    f"MedDRA release {source} holds {file_name} more than once: "
                    f"{sorted(str(p) for p in paths)}"
                )
            self._members[file_name] = str(paths[0])
        self.fetch_manifest: str | None = None
        if self._zip is None and (source / _FETCH_MANIFEST).is_file():
            self.fetch_manifest = file_sha256(source / _FETCH_MANIFEST)

    def close(self) -> None:
        if self._zip is not None:
            self._zip.close()

    def has(self, name: str) -> bool:
        return f"{name}{_SUFFIX}" in self._members

    def ignored(self) -> list[str]:
        wanted = {f"{name}{_SUFFIX}" for name in FIELDS}
        return sorted(name for name in self._members if name not in wanted)

    def rows(
        self, name: str, encoding: str, *, columns: tuple[str, ...] | None = None
    ) -> Iterator[dict[str, str]]:
        """Rows of one file, as column name -> value.

        Without ``columns`` only the importer's allowlisted files can be read;
        another tool (the SMQ gold tool) names the columns of its own files.
        """
        if columns is None and name not in FIELDS:
            raise LexiconError(f"{name}{_SUFFIX} is not a file the MedDRA importer reads")
        member = self._members.get(f"{name}{_SUFFIX}")
        if member is None:
            raise LexiconError(f"{name}{_SUFFIX} is missing from the MedDRA release {self.source}")
        columns = columns or FIELDS[name]
        raw = (
            self._zip.read(member) if self._zip is not None else (self.source / member).read_bytes()
        )
        try:
            text = raw.decode(encoding)
        except UnicodeDecodeError as exc:
            raise LexiconError(
                f"{name}{_SUFFIX} is not valid {encoding}; pass the release's encoding"
            ) from exc
        for number, line in enumerate(text.splitlines(), start=1):
            if not line.strip():
                continue
            values = line.split("$")
            if values and values[-1] == "":
                values.pop()
            if name == "meddra_release":
                values = [*values, "", ""][:2]
            if len(values) != len(columns):
                raise LexiconError(
                    f"{name}{_SUFFIX} line {number}: expected {len(columns)} fields, "
                    f"found {len(values)}"
                )
            yield {column: value.strip() for column, value in zip(columns, values, strict=True)}


def _in_release_folder(name: PurePosixPath) -> bool:
    """Top level, MSSO's ``MedAscii`` folder, or the fetch tool's ``smq`` folder."""
    parents = [part.lower() for part in name.parts[:-1]]
    return not parents or parents in (["medascii"], ["smq"])


def open_release(source: str | Path) -> MeddraRelease:
    """Open a release folder or zip for allowlisted reads."""
    return MeddraRelease(Path(source))


def import_meddra(
    source: str | Path,
    output: str | Path,
    *,
    release: str | None = None,
    encoding: str = "utf-8",
    vocabulary_id: str = VOCABULARY,
    overwrite: bool = False,
    settings: Settings | None = None,
) -> MeddraImportReport:
    """Write lexicon contract tables and a declaration for a MedDRA ASCII release."""
    require_restricted_environment(settings or get_settings(), what="the MedDRA release")
    out = Path(output)
    if not overwrite and any((out / f"{name}.parquet").exists() for name in _OUTPUTS):
        raise LexiconError(f"{out} already holds imported tables; pass overwrite to replace them")
    reader = open_release(source)
    try:
        report, tables = _convert(reader, release=release, encoding=encoding)
    finally:
        reader.close()
    report.output_dir = str(out)
    out.mkdir(parents=True, exist_ok=True)
    _write_tables(out, tables, vocabulary_id)
    report.row_counts = {name: len(rows) for name, rows in tables.items()}
    declaration = LexiconDeclaration(
        vocabularies=[
            VocabularyDeclaration(
                vocabulary_id=vocabulary_id,
                release=report.release,
                license="MedDRA (MSSO subscription)",
                license_class="restricted",
                description=" ".join(
                    part for part in ("MedDRA", report.release, report.language) if part
                ),
            )
        ]
    )
    (out / "vocabularies.yaml").write_text(
        yaml.safe_dump(declaration.model_dump(mode="json"), sort_keys=False), encoding="utf-8"
    )
    (out / "import_report.json").write_text(
        json.dumps(report.to_dict(), indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return report


# -- conversion --------------------------------------------------------------


def _convert(
    reader: MeddraRelease, *, release: str | None, encoding: str
) -> tuple[MeddraImportReport, dict[str, list[tuple[str, ...]]]]:
    for name in REQUIRED_FILES:
        if not reader.has(name):
            raise LexiconError(
                f"{name}{_SUFFIX} is missing from the MedDRA release {reader.source}"
            )
    read: list[str] = []

    def rows(name: str) -> list[dict[str, str]]:
        read.append(f"{name}{_SUFFIX}")
        return list(reader.rows(name, encoding))

    version, language = None, None
    if reader.has("meddra_release"):
        (first, *_) = rows("meddra_release") or [{"version": "", "language": ""}]
        version, language = first["version"] or None, first["language"] or None
    if release is not None and version is not None and release != version:
        raise LexiconError(
            f"release {release} was requested, but meddra_release.asc says {version}"
        )
    chosen = release or version
    if not chosen:
        raise LexiconError(
            "the release has no meddra_release.asc; pass release (for example '29.1')"
        )

    pts = {row["pt_code"]: row for row in rows("pt")}
    socs = {row["soc_code"]: row for row in rows("soc")}
    llts = rows("llt")
    hier = rows("mdhier")
    _check_codes(llts, hier, pts, socs)

    hlt_names: dict[str, str] = {}
    hlgt_names: dict[str, str] = {}
    pt_hlts: dict[str, set[str]] = defaultdict(set)
    primary_pairs: set[tuple[str, str]] = set()
    hlt_hlgts: dict[str, set[str]] = defaultdict(set)
    hlgt_socs: dict[str, set[str]] = defaultdict(set)
    pt_socs: dict[str, set[str]] = defaultdict(set)
    primary_soc: dict[str, str] = {}
    for row in hier:
        pt, hlt, hlgt, soc = row["pt_code"], row["hlt_code"], row["hlgt_code"], row["soc_code"]
        hlt_names.setdefault(hlt, row["hlt_name"])
        hlgt_names.setdefault(hlgt, row["hlgt_name"])
        pt_hlts[pt].add(hlt)
        hlt_hlgts[hlt].add(hlgt)
        hlgt_socs[hlgt].add(soc)
        pt_socs[pt].add(soc)
        if row["primary_soc_fg"].upper() == "Y":
            primary_pairs.add((pt, hlt))
            primary_soc[pt] = soc

    cross_check: dict[str, int] = {}
    pairs = {
        "hlt_pt": (
            {(hlt, pt) for pt, hlts in pt_hlts.items() for hlt in hlts},
            "hlt_code",
            "pt_code",
        ),
        "hlgt_hlt": (
            {(hlgt, hlt) for hlt, hlgts in hlt_hlgts.items() for hlgt in hlgts},
            "hlgt_code",
            "hlt_code",
        ),
        "soc_hlgt": (
            {(soc, hlgt) for hlgt, codes in hlgt_socs.items() for soc in codes},
            "soc_code",
            "hlgt_code",
        ),
    }
    for name, (expected, parent, child) in pairs.items():
        if reader.has(name):
            listed = {(row[parent], row[child]) for row in rows(name)}
            cross_check[name] = len(listed ^ expected)
    for name, names in (("hlt", hlt_names), ("hlgt", hlgt_names)):
        if reader.has(name):
            listed_names = {row[f"{name}_code"]: row[f"{name}_name"] for row in rows(name)}
            cross_check[f"{name}_names"] = sum(
                1
                for code in listed_names.keys() | names.keys()
                if listed_names.get(code) != names.get(code)
            )
            names.update(listed_names)
    # pt.asc records each PT's primary SOC too; it must agree with mdhier.
    cross_check["pt_primary_soc"] = sum(
        1
        for code, row in pts.items()
        if row["pt_soc_code"] and primary_soc.get(code) not in (None, row["pt_soc_code"])
    )

    concepts: list[tuple[str, ...]] = [
        *((code, row["soc_name"], "SOC") for code, row in sorted(socs.items())),
        *((code, name, "HLGT") for code, name in sorted(hlgt_names.items())),
        *((code, name, "HLT") for code, name in sorted(hlt_names.items())),
        *((code, row["pt_name"], "PT") for code, row in sorted(pts.items())),
    ]
    synonyms: list[tuple[str, ...]] = sorted(
        (
            row["pt_code"],
            row["llt_name"],
            "llt" if row["llt_currency"].upper() == "Y" else "llt_noncurrent",
            row["llt_code"],
        )
        for row in llts
    )
    xrefs: list[tuple[str, ...]] = sorted(
        (row["pt_code"], LLT_KEY, row["llt_code"]) for row in llts
    )
    relationships: list[tuple[str, ...]] = sorted(
        {
            *(
                (pt, "is_a_primary" if (pt, hlt) in primary_pairs else "is_a_secondary", hlt)
                for pt, hlts in pt_hlts.items()
                for hlt in hlts
            ),
            *((hlt, "is_a", hlgt) for hlt, hlgts in hlt_hlgts.items() for hlgt in hlgts),
            *((hlgt, "is_a", soc) for hlgt, codes in hlgt_socs.items() for soc in codes),
            *((pt, "primary_soc", soc) for pt, soc in primary_soc.items()),
            *(
                (pt, "secondary_soc", soc)
                for pt, codes in pt_socs.items()
                for soc in codes
                if soc != primary_soc.get(pt)
            ),
        }
    )
    report = MeddraImportReport(
        output_dir="",
        release=chosen,
        language=language,
        files_read=read,
        ignored_files=reader.ignored(),
        class_counts={
            "SOC": len(socs),
            "HLGT": len(hlgt_names),
            "HLT": len(hlt_names),
            "PT": len(pts),
        },
        llt_current=sum(1 for row in llts if row["llt_currency"].upper() == "Y"),
        llt_noncurrent=sum(1 for row in llts if row["llt_currency"].upper() != "Y"),
        pts_with_several_hlts=sum(1 for hlts in pt_hlts.values() if len(hlts) > 1),
        hlts_with_several_hlgts=sum(1 for hlgts in hlt_hlgts.values() if len(hlgts) > 1),
        hlgts_with_several_socs=sum(1 for codes in hlgt_socs.values() if len(codes) > 1),
        pts_without_primary_path=sum(1 for code in pts if code not in primary_soc),
        cross_check=cross_check,
        fetch_manifest_sha256=reader.fetch_manifest,
    )
    tables: dict[str, list[tuple[str, ...]]] = {
        "concepts": concepts,
        "synonyms": synonyms,
        "relationships": relationships,
        "xrefs": xrefs,
    }
    return report, tables


def _check_codes(
    llts: list[dict[str, str]],
    hier: list[dict[str, str]],
    pts: dict[str, dict[str, str]],
    socs: dict[str, dict[str, str]],
) -> None:
    problems: list[str] = []
    dangling_llts = sum(1 for row in llts if row["pt_code"] not in pts)
    if dangling_llts:
        problems.append(f"{dangling_llts} LLT row(s) in llt.asc point at PTs absent from pt.asc")
    unknown_pts = sum(1 for row in hier if row["pt_code"] not in pts)
    if unknown_pts:
        problems.append(f"{unknown_pts} mdhier.asc row(s) name PTs absent from pt.asc")
    unknown_socs = sum(1 for row in hier if row["soc_code"] not in socs)
    if unknown_socs:
        problems.append(f"{unknown_socs} mdhier.asc row(s) name SOCs absent from soc.asc")
    codes = [row["llt_code"] for row in llts]
    if len(codes) != len(set(codes)):
        problems.append("llt.asc repeats LLT codes")
    if problems:
        raise LexiconError("MedDRA release is inconsistent:\n- " + "\n- ".join(problems))


def _write_tables(out: Path, tables: dict[str, list[tuple[str, ...]]], vocabulary: str) -> None:
    duckdb = require_duckdb()
    import pyarrow as pa

    layouts: dict[str, tuple[tuple[str, ...], Callable[[tuple[str, ...]], tuple[str, ...]]]] = {
        "concepts": (
            ("vocabulary_id", "concept_code", "concept_name", "concept_class"),
            lambda row: (vocabulary, *row),
        ),
        "synonyms": (
            ("vocabulary_id", "concept_code", "synonym", "synonym_type", "source_code"),
            lambda row: (vocabulary, *row),
        ),
        "relationships": (
            (
                "vocabulary_id_1",
                "concept_code_1",
                "predicate",
                "vocabulary_id_2",
                "concept_code_2",
            ),
            lambda row: (vocabulary, row[0], row[1], vocabulary, row[2]),
        ),
        "xrefs": (
            ("vocabulary_id", "concept_code", "key_type", "key_value"),
            lambda row: (vocabulary, *row),
        ),
    }
    con = duckdb.connect(config=DUCKDB_CONFIG)
    try:
        for name, (columns, shape) in layouts.items():
            rows = [shape(row) for row in tables[name]]
            table = pa.table(
                {
                    column: pa.array([row[i] for row in rows], pa.string())
                    for i, column in enumerate(columns)
                }
            )
            con.register("staged", table)
            target = str(out / f"{name}.parquet").replace("'", "''")
            con.execute(f"COPY (SELECT * FROM staged ORDER BY ALL) TO '{target}' (FORMAT PARQUET)")
            con.unregister("staged")
    finally:
        con.close()
