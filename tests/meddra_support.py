"""A synthetic MedDRA-shaped release for hermetic tests.

Every code and name below is invented; none is MedDRA content. The release
follows the MSSO ASCII layout (``$``-delimited, a trailing ``$``, CRLF) and is
arranged to exercise each structural case the importer reports:

* PT 10000302 sits under two HLTs (multiaxial): HLT 10000201 on its primary
  path and HLT 10000205 on a secondary one;
* HLT 10000201 sits under two HLGTs, in two SOCs;
* PT 10000301 has a same-code LLT, a current LLT and a non-current LLT;
* SOC 10000003 stands in for an investigations SOC;
* PTs 10000305 ("Metastases to toy gland") and 10000306 ("Toy gland cancer
  metastatic") are a metastasis-direction pair;
* the SMQ files hold a parent SMQ with a child SMQ, an LLT-level term and an
  inactive term.
"""

from __future__ import annotations

import zipfile
from pathlib import Path

SOC_NEOPLASMS = "10000001"
SOC_ENDOCRINE = "10000002"
SOC_INVESTIGATIONS = "10000003"

HLGT_GLAND_NEOPLASMS = "10000101"
HLGT_GLAND_DISORDERS = "10000102"
HLGT_INVESTIGATIONS = "10000103"
HLGT_METASTASES = "10000104"

HLT_MALIGNANT = "10000201"
HLT_BENIGN = "10000202"
HLT_FUNCTION = "10000203"
HLT_METASTASES = "10000204"
HLT_SECRETING = "10000205"

PT_CANCER = "10000301"
PT_MEDULLARY = "10000302"
PT_ADENOMA = "10000303"
PT_MARKER = "10000304"
PT_METASTASES_TO = "10000305"
PT_METASTATIC = "10000306"

LLT_CARCINOMA = "10000401"
LLT_OLD = "10000402"
LLT_MTC = "10000403"

SMQ_PARENT = "20000001"
SMQ_CHILD = "20000002"

SOCS = {
    SOC_NEOPLASMS: ("Toy neoplasms SOC", "ToyNeo"),
    SOC_ENDOCRINE: ("Toy endocrine SOC", "ToyEndo"),
    SOC_INVESTIGATIONS: ("Toy investigations SOC", "ToyInv"),
}
HLGTS = {
    HLGT_GLAND_NEOPLASMS: "Toy gland neoplasms HLGT",
    HLGT_GLAND_DISORDERS: "Toy gland disorders HLGT",
    HLGT_INVESTIGATIONS: "Toy gland investigations HLGT",
    HLGT_METASTASES: "Toy metastases HLGT",
}
HLTS = {
    HLT_MALIGNANT: "Toy gland neoplasms malignant HLT",
    HLT_BENIGN: "Toy gland neoplasms benign HLT",
    HLT_FUNCTION: "Toy gland function analyses HLT",
    HLT_METASTASES: "Toy metastases to sites HLT",
    HLT_SECRETING: "Toy marker secreting tumours HLT",
}
PTS = {
    PT_CANCER: ("Toy gland cancer", SOC_NEOPLASMS),
    PT_MEDULLARY: ("Toy medullary gland cancer", SOC_NEOPLASMS),
    PT_ADENOMA: ("Toy gland adenoma", SOC_NEOPLASMS),
    PT_MARKER: ("Toy marker increased", SOC_INVESTIGATIONS),
    PT_METASTASES_TO: ("Metastases to toy gland", SOC_NEOPLASMS),
    PT_METASTATIC: ("Toy gland cancer metastatic", SOC_NEOPLASMS),
}
#: (pt, hlt, hlgt, soc, primary)
PATHS = [
    (PT_CANCER, HLT_MALIGNANT, HLGT_GLAND_NEOPLASMS, SOC_NEOPLASMS, True),
    (PT_CANCER, HLT_MALIGNANT, HLGT_GLAND_DISORDERS, SOC_ENDOCRINE, False),
    (PT_MEDULLARY, HLT_MALIGNANT, HLGT_GLAND_NEOPLASMS, SOC_NEOPLASMS, True),
    (PT_MEDULLARY, HLT_MALIGNANT, HLGT_GLAND_DISORDERS, SOC_ENDOCRINE, False),
    (PT_MEDULLARY, HLT_SECRETING, HLGT_GLAND_DISORDERS, SOC_ENDOCRINE, False),
    (PT_ADENOMA, HLT_BENIGN, HLGT_GLAND_NEOPLASMS, SOC_NEOPLASMS, True),
    (PT_MARKER, HLT_FUNCTION, HLGT_INVESTIGATIONS, SOC_INVESTIGATIONS, True),
    (PT_METASTASES_TO, HLT_METASTASES, HLGT_METASTASES, SOC_NEOPLASMS, True),
    (PT_METASTATIC, HLT_MALIGNANT, HLGT_GLAND_NEOPLASMS, SOC_NEOPLASMS, True),
    (PT_METASTATIC, HLT_MALIGNANT, HLGT_GLAND_DISORDERS, SOC_ENDOCRINE, False),
]
#: llt code -> (name, pt code, current)
LLTS = {
    **{code: (name, code, True) for code, (name, _) in PTS.items()},
    LLT_CARCINOMA: ("Toy gland carcinoma", PT_CANCER, True),
    LLT_OLD: ("Toy gland ca old term", PT_CANCER, False),
    LLT_MTC: ("Toy MGC", PT_MEDULLARY, True),
}
RELEASE = "99.0"


def _line(*fields: str) -> str:
    return "$".join(fields) + "$\r\n"


def release_files(*, optional: bool = True, smq: bool = True) -> dict[str, str]:
    """File name -> content of the synthetic release."""
    files: dict[str, str] = {
        "llt.asc": "".join(
            _line(code, name, pt, "", "", "", "", "", "", "Y" if current else "N", "")
            for code, (name, pt, current) in LLTS.items()
        ),
        "pt.asc": "".join(
            _line(code, name, "", soc, "", "", "", "", "", "", "")
            for code, (name, soc) in PTS.items()
        ),
        "mdhier.asc": "".join(
            _line(
                pt,
                hlt,
                hlgt,
                soc,
                PTS[pt][0],
                HLTS[hlt],
                HLGTS[hlgt],
                SOCS[soc][0],
                SOCS[soc][1],
                "",
                PTS[pt][1],
                "Y" if primary else "N",
            )
            for pt, hlt, hlgt, soc, primary in PATHS
        ),
        "soc.asc": "".join(
            _line(code, name, abbrev, "", "", "", "", "", "", "")
            for code, (name, abbrev) in SOCS.items()
        ),
    }
    if optional:
        files.update(
            {
                "hlt.asc": "".join(
                    _line(code, name, "", "", "", "", "", "", "") for code, name in HLTS.items()
                ),
                "hlgt.asc": "".join(
                    _line(code, name, "", "", "", "", "", "", "") for code, name in HLGTS.items()
                ),
                "hlt_pt.asc": "".join(
                    _line(hlt, pt) for pt, hlt in sorted({(p[0], p[1]) for p in PATHS})
                ),
                "hlgt_hlt.asc": "".join(
                    _line(hlgt, hlt) for hlt, hlgt in sorted({(p[1], p[2]) for p in PATHS})
                ),
                "soc_hlgt.asc": "".join(
                    _line(soc, hlgt) for hlgt, soc in sorted({(p[2], p[3]) for p in PATHS})
                ),
                "meddra_release.asc": _line(RELEASE, "English", "", "", ""),
                "intl_ord.asc": "".join(
                    _line(str(i), code) for i, code in enumerate(SOCS, start=1)
                ),
                "meddra_history_english.asc": _line("10000401", "LLT", "", "", ""),
            }
        )
    if smq:
        files["smq_list.asc"] = _line(
            SMQ_PARENT, "Toy gland malignancies (SMQ)", "1", "", "", "", RELEASE, "A", "N"
        ) + _line(SMQ_CHILD, "Toy medullary tumours (SMQ)", "2", "", "", "", RELEASE, "A", "N")
        files["smq_content.asc"] = "".join(
            _line(smq, term, level, scope, "A", "0", status, RELEASE, RELEASE)
            for smq, term, level, scope, status in [
                (SMQ_PARENT, SMQ_CHILD, "0", "0", "A"),
                (SMQ_PARENT, PT_CANCER, "4", "2", "A"),
                (SMQ_PARENT, PT_METASTATIC, "4", "1", "A"),
                (SMQ_PARENT, PT_ADENOMA, "4", "1", "I"),
                (SMQ_CHILD, PT_MEDULLARY, "4", "2", "A"),
                (SMQ_CHILD, LLT_CARCINOMA, "5", "1", "A"),
            ]
        )
    return files


def write_release(
    directory: Path, *, optional: bool = True, smq: bool = True, as_zip: bool = False
) -> Path:
    """Write the synthetic release as a folder, or as a zip with a ``MedAscii/`` folder."""
    files = release_files(optional=optional, smq=smq)
    directory.mkdir(parents=True, exist_ok=True)
    if as_zip:
        archive = directory / "toy_meddra.zip"
        with zipfile.ZipFile(archive, "w") as handle:
            for name, content in files.items():
                handle.writestr(f"MedAscii/{name}", content.encode("utf-8"))
            handle.writestr("readme.txt", "synthetic")
        return archive
    for name, content in files.items():
        (directory / name).write_bytes(content.encode("utf-8"))
    return directory
