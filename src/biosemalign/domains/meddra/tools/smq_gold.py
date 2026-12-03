"""Turn a MedDRA SMQ into a gold concept set, for evaluation only.

An SMQ (Standardised MedDRA Query) lists PTs and LLTs in narrow and broad
scopes. As a reference set it measures what a proposed set misses or adds;
it is never bundle content and never reaches a prompt, so this tool reads
the SMQ files itself (the importer never does) and refuses to write into a
lexicon bundle directory.

* scope 2 becomes ``narrow`` and scope 1 ``broad``; a term in both is narrow;
* child SMQs (term level 0) are expanded, recursively;
* LLT-level terms (level 5) are mapped to their PT;
* inactive terms (status ``I``) are dropped and counted.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from biosemalign.domains.meddra.tools.ascii_import import VOCABULARY, open_release
from biosemalign.exceptions import LexiconError
from biosemalign.knowledge.lexicon.contract import INDEX_FILE, MANIFEST_FILE
from biosemalign.knowledge.lexicon.licensing import require_restricted_environment
from biosemalign.schemas.evaluation import GoldConceptSet, GoldSetMember
from biosemalign.settings import Settings, get_settings

__all__ = ["SMQ_FIELDS", "smq_to_gold"]

SMQ_FIELDS: dict[str, tuple[str, ...]] = {
    "smq_list": (
        "smq_code",
        "smq_name",
        "smq_level",
        "smq_description",
        "smq_source",
        "smq_note",
        "meddra_version",
        "status",
        "smq_algorithm",
    ),
    "smq_content": (
        "smq_code",
        "term_code",
        "term_level",
        "term_scope",
        "term_category",
        "term_weight",
        "term_status",
        "term_addition_version",
        "term_last_modified_version",
    ),
}
_SCOPES: dict[str, Literal["narrow", "broad"]] = {"2": "narrow", "1": "broad"}


def smq_to_gold(
    source: str | Path,
    smq: str,
    *,
    output: str | Path | None = None,
    encoding: str = "utf-8",
    vocabulary_id: str = VOCABULARY,
    include_inactive: bool = False,
    settings: Settings | None = None,
) -> GoldConceptSet:
    """The gold set of one SMQ, named by code or by name (case-insensitive)."""
    require_restricted_environment(settings or get_settings(), what="the MedDRA release")
    target = Path(output) if output is not None else None
    if target is not None and _is_bundle_directory(target.parent):
        raise LexiconError(
            f"{target.parent} is a lexicon bundle; SMQ gold sets are evaluation data and "
            "must be written elsewhere"
        )
    reader = open_release(source)
    try:
        smqs = {
            row["smq_code"]: row
            for row in reader.rows("smq_list", encoding, columns=SMQ_FIELDS["smq_list"])
        }
        content: dict[str, list[dict[str, str]]] = {}
        for row in reader.rows("smq_content", encoding, columns=SMQ_FIELDS["smq_content"]):
            content.setdefault(row["smq_code"], []).append(row)
        llt_to_pt = {row["llt_code"]: row["pt_code"] for row in reader.rows("llt", encoding)}
        pt_names = {row["pt_code"]: row["pt_name"] for row in reader.rows("pt", encoding)}
        release = None
        if reader.has("meddra_release"):
            first = next(iter(reader.rows("meddra_release", encoding)), None)
            release = first["version"] if first else None
    finally:
        reader.close()

    code = _resolve(smq, smqs)
    scopes: dict[str, Literal["narrow", "broad"]] = {}
    inactive = 0
    llt_terms = 0
    unmapped: set[str] = set()
    pending, visited = [code], set()
    while pending:
        current = pending.pop()
        if current in visited:
            continue
        visited.add(current)
        for row in content.get(current, []):
            level, scope = row["term_level"], row["term_scope"]
            if row["term_status"].upper() == "I" and not include_inactive:
                # An inactive link to a child SMQ detaches the whole child.
                inactive += 1
                continue
            if level == "0":
                pending.append(row["term_code"])
                continue
            if scope not in _SCOPES:
                raise LexiconError(
                    f"SMQ {current} term {row['term_code']} has scope {scope!r}; expected 1 or 2"
                )
            if level == "5":
                llt_terms += 1
                pt = llt_to_pt.get(row["term_code"])
                if pt is None:
                    unmapped.add(row["term_code"])
                    continue
            elif level == "4":
                pt = row["term_code"]
            else:
                raise LexiconError(
                    f"SMQ {current} term {row['term_code']} has level {level!r}; expected 0, 4 or 5"
                )
            if scopes.get(pt) != "narrow":
                scopes[pt] = _SCOPES[scope]

    notes = [f"{inactive} inactive term(s) dropped", f"{llt_terms} LLT term(s) mapped to PTs"]
    if unmapped:
        notes.append(f"{len(unmapped)} LLT term(s) not in llt.asc were left out")
    if len(visited) > 1:
        notes.append(f"{len(visited) - 1} child SMQ(s) expanded")
    gold = GoldConceptSet(
        gold_set_id=f"smq-{code}" + (f"-{release}" if release else ""),
        name=smqs[code]["smq_name"],
        terminology=vocabulary_id,
        terminology_release=release,
        level="PT",
        source="smq",
        source_detail=f"SMQ {code}" + (f", MedDRA {release}" if release else ""),
        members=[
            GoldSetMember(
                vocabulary=vocabulary_id,
                concept_code=pt,
                label=pt_names.get(pt),
                scope=scope,
            )
            for pt, scope in sorted(scopes.items())
        ],
        notes="; ".join(notes),
    )
    if target is not None:
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(gold.model_dump_json(indent=2) + "\n", encoding="utf-8")
    return gold


def _resolve(smq: str, smqs: dict[str, dict[str, str]]) -> str:
    if smq in smqs:
        return smq
    wanted = smq.strip().casefold()
    matches = [code for code, row in smqs.items() if row["smq_name"].casefold() == wanted]
    if len(matches) != 1:
        raise LexiconError(f"the release has no SMQ with code or name {smq!r}")
    return matches[0]


def _is_bundle_directory(directory: Path) -> bool:
    return (directory / MANIFEST_FILE).exists() or (directory / INDEX_FILE).exists()
