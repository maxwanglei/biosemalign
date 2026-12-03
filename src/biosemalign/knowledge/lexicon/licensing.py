"""Where a bundle holding restricted vocabularies may be opened.

A vocabulary declared ``license_class: restricted`` (MedDRA and UMLS, for
example) may be read only in an institutional server, an HPC system or a
restricted enclave. The rule is checked when a bundle opens, and by the
importers and embedders that read restricted sources.
"""

from __future__ import annotations

from collections.abc import Iterable

from biosemalign.exceptions import ConfigurationError
from biosemalign.knowledge.lexicon.contract import (
    RESTRICTED_ENVIRONMENTS,
    LexiconManifest,
    VocabularyDeclaration,
)
from biosemalign.settings import Settings

__all__ = ["require_license_environment", "require_restricted_environment"]


def require_license_environment(
    vocabularies: LexiconManifest | Iterable[VocabularyDeclaration],
    settings: Settings,
    *,
    environment: str | None = None,
) -> None:
    """Refuse when a restricted vocabulary would be read outside a restricted environment.

    ``environment`` overrides the settings' deployment environment, as a
    router's explicit environment does.
    """
    declared = (
        vocabularies.vocabularies if isinstance(vocabularies, LexiconManifest) else vocabularies
    )
    restricted = sorted(v.vocabulary_id for v in declared if v.license_class == "restricted")
    if restricted:
        require_restricted_environment(
            settings, what=f"restricted vocabularies {restricted}", environment=environment
        )


def require_restricted_environment(
    settings: Settings, *, what: str, environment: str | None = None
) -> None:
    """Refuse unless the deployment environment may hold restricted content."""
    environment = environment or settings.deployment_environment
    if environment not in RESTRICTED_ENVIRONMENTS:
        raise ConfigurationError(
            f"{what} may be read only when BIOSEMALIGN_DEPLOYMENT_ENVIRONMENT is one of "
            f"{list(RESTRICTED_ENVIRONMENTS)}; it is {environment or 'unset'}"
        )
