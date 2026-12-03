"""Blinded rater pools and rater sheets.

A pool is the union of the candidate members of one or more concept-set
artifacts — every anchor and expansion member, whichever arm or channel
found it. Raters see only the term: no channel, scope, score or model
output, and an order and item ids derived from a keyed hash, so the order
reveals nothing either. Filled sheets become gold sets or feed
:func:`biosemalign.evaluation.agreement.cohen_kappa`.
"""

from __future__ import annotations

import csv
import hashlib
import hmac
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from biosemalign.schemas.evaluation import GoldConceptSet, GoldSetMember

__all__ = [
    "POOL_COLUMNS",
    "RATER_LABELS",
    "build_pool",
    "gold_from_sheet",
    "paired_labels",
    "read_sheet",
    "write_pool",
]

POOL_COLUMNS: tuple[str, ...] = (
    "item_id",
    "vocabulary",
    "concept_code",
    "label",
    "rater_label",
    "rater_stratum",
    "rater_note",
)
RATER_LABELS: tuple[str, ...] = ("narrow", "broad", "exclude")


def _digest(key: str, text: str) -> str:
    return hmac.new(key.encode("utf-8"), text.encode("utf-8"), hashlib.sha256).hexdigest()


def build_pool(
    artifacts: Iterable[Any],
    *,
    key: str,
    seed: int = 0,
    exclude: Iterable[str] = (),
    labels: Mapping[str, str] | None = None,
) -> list[dict[str, str]]:
    """Blinded rater rows for the union of the artifacts' candidate pools.

    ``key`` keeps the order and item ids unguessable; keep it away from the
    raters. ``seed`` reshuffles the order without changing item ids.
    ``exclude`` drops ``Vocabulary:code`` keys, such as items already rated.
    ``labels`` overrides labels by concept code.
    """
    if not key:
        raise ValueError("a pool needs a non-empty key")
    excluded = set(exclude)
    found: dict[str, tuple[str, str, str]] = {}
    for artifact in artifacts:
        expansion = artifact.expansion
        for anchor in expansion.anchors:
            found.setdefault(
                f"{anchor.vocabulary}:{anchor.concept_code}",
                (anchor.vocabulary, anchor.concept_code, getattr(anchor, "label", None) or ""),
            )
        for member in expansion.members:
            concept = member.concept
            found.setdefault(
                f"{concept.vocabulary}:{concept.candidate_id}",
                (
                    concept.vocabulary,
                    concept.candidate_id,
                    getattr(concept, "preferred_label", "") or "",
                ),
            )
    overrides = labels or {}
    rows = [
        {
            "item_id": _digest(key, item)[:12],
            "vocabulary": vocabulary,
            "concept_code": code,
            "label": overrides.get(code, label),
            "rater_label": "",
            "rater_stratum": "",
            "rater_note": "",
        }
        for item, (vocabulary, code, label) in found.items()
        if item not in excluded
    ]
    return sorted(rows, key=lambda row: _digest(key, f"{seed}|{row['item_id']}"))


def write_pool(path: str | Path, rows: Sequence[Mapping[str, str]]) -> None:
    with Path(path).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(POOL_COLUMNS))
        writer.writeheader()
        for row in rows:
            writer.writerow({column: row.get(column, "") for column in POOL_COLUMNS})


def read_sheet(path: str | Path) -> list[dict[str, str]]:
    with Path(path).open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        missing = sorted(set(POOL_COLUMNS) - set(reader.fieldnames or ()))
        if missing:
            raise ValueError(f"rater sheet {path} lacks columns {missing}")
        return [dict(row) for row in reader]


def _label(row: Mapping[str, str]) -> str:
    label = (row.get("rater_label") or "").strip().casefold()
    if not label:
        raise ValueError(f"item {row.get('item_id')} is unlabelled")
    if label not in RATER_LABELS:
        raise ValueError(
            f"item {row.get('item_id')} has label {label!r}; use one of {list(RATER_LABELS)}"
        )
    return label


def gold_from_sheet(
    rows: Sequence[Mapping[str, str]],
    *,
    gold_set_id: str,
    name: str,
    terminology: str,
    source: str = "rater",
    terminology_release: str | None = None,
) -> GoldConceptSet:
    """A gold set from a filled rater (or adjudication) sheet; excluded items are left out."""
    members = []
    for row in rows:
        label = _label(row)
        if label == "exclude":
            continue
        members.append(
            GoldSetMember(
                vocabulary=row["vocabulary"],
                concept_code=row["concept_code"],
                label=row.get("label") or None,
                scope=label,
                stratum=(row.get("rater_stratum") or "").strip() or None,
                note=(row.get("rater_note") or "").strip() or None,
            )
        )
    return GoldConceptSet(
        gold_set_id=gold_set_id,
        name=name,
        terminology=terminology,
        terminology_release=terminology_release,
        source=source,
        members=members,
    )


def paired_labels(
    first: Sequence[Mapping[str, str]], second: Sequence[Mapping[str, str]]
) -> tuple[list[str], list[str]]:
    """The two raters' labels for the items both sheets hold, in item-id order."""
    left = {row["item_id"]: _label(row) for row in first}
    right = {row["item_id"]: _label(row) for row in second}
    shared = sorted(left.keys() & right.keys())
    if not shared:
        raise ValueError("the two sheets share no items")
    return [left[item] for item in shared], [right[item] for item in shared]
