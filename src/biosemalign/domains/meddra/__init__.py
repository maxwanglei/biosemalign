"""MedDRA domain pack: target spec, context fields, phenotyping profiles, and lexicon tools.

The pack holds structure only. It ships no MedDRA codes or names: the
release is imported from the subscriber's own MSSO files, in a restricted
environment (see :mod:`biosemalign.domains.meddra.tools.ascii_import`).
"""

from __future__ import annotations

from collections.abc import Callable
from importlib import resources

import yaml

from biosemalign.domains.meddra.tools.ascii_import import import_meddra
from biosemalign.domains.meddra.tools.fetch import fetch_meddra
from biosemalign.domains.meddra.tools.smq_gold import smq_to_gold
from biosemalign.knowledge.lexicon import register_lexicon_tool, unregister_lexicon_tool
from biosemalign.profiles.loader import register_profile_package, unregister_profile_package
from biosemalign.profiles.schema import (
    ContextFieldConfig,
    register_domain_fields,
    unregister_domain_fields,
)
from biosemalign.targets import register_target_spec, unregister_target_spec
from biosemalign.targets.spec import TargetSpec

__all__ = ["register"]


def _load_spec() -> TargetSpec:
    text = (
        resources.files("biosemalign.domains.meddra.specs")
        .joinpath("meddra.yaml")
        .read_text(encoding="utf-8")
    )
    return TargetSpec.model_validate(yaml.safe_load(text))


def _load_fields() -> list[ContextFieldConfig]:
    text = (
        resources.files("biosemalign.domains.meddra")
        .joinpath("fields.yaml")
        .read_text(encoding="utf-8")
    )
    raw = yaml.safe_load(text) or {}
    return [ContextFieldConfig.model_validate(entry) for entry in raw.get("fields", [])]


def register() -> list[Callable[[], None]]:
    """Register the MedDRA pack and return its cleanup callbacks."""
    spec = _load_spec()
    register_target_spec(spec)
    register_profile_package("meddra", "biosemalign.domains.meddra.profiles")
    register_domain_fields("meddra", _load_fields())
    register_lexicon_tool("import_meddra", import_meddra)
    register_lexicon_tool("gold_meddra_smq", smq_to_gold)
    register_lexicon_tool("fetch_meddra", fetch_meddra)

    return [
        lambda: unregister_lexicon_tool("fetch_meddra"),
        lambda: unregister_lexicon_tool("gold_meddra_smq"),
        lambda: unregister_lexicon_tool("import_meddra"),
        lambda: unregister_domain_fields("meddra"),
        lambda: unregister_profile_package("meddra"),
        lambda: unregister_target_spec(spec.spec_id),
    ]
