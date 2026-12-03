"""BioSemAlign core data contracts (§11).

These schemas are the stable surface of the framework. Everything else —
adapters, providers, adjudicators, validators — exists to produce or consume
them, so they are versioned (:data:`SCHEMA_VERSION`) and their generated JSON
Schema is committed under ``docs/schemas/`` to make any change reviewable.
"""

from biosemalign.schemas.artifact import AlignmentArtifact, BatchAlignmentRecord, ReviewArtifact
from biosemalign.schemas.base import (
    SCHEMA_VERSION,
    BioSemAlignModel,
    ExtensibleModel,
    VersionedModel,
)
from biosemalign.schemas.coding import CodedConcept, CodingArtifact, CodingTierAttempt
from biosemalign.schemas.decision import (
    AlignmentDecision,
    AlignmentProposal,
    ConceptValidation,
    ReviewDecision,
    ReviewQueueItem,
    RoutingFeatures,
    SelectedConcept,
    SemanticLoss,
    ValidationFinding,
    ValidationResult,
)
from biosemalign.schemas.evaluation import GoldConceptSet, GoldMapping, GoldSetMember
from biosemalign.schemas.expansion import (
    ExpansionMember,
    ExpansionSet,
    ExpansionStep,
    RefinementOutcome,
)
from biosemalign.schemas.knowledge import (
    CandidateConcept,
    CodingPolicy,
    Definition,
    KnowledgeConflict,
    KnowledgePackage,
    KnowledgeStatement,
    RetrievalEvidence,
)
from biosemalign.schemas.manifest import ResearchRunManifest
from biosemalign.schemas.phenotyping import (
    ConceptSet,
    ConceptSetArtifact,
    ConceptSetDecision,
    ConceptSetMember,
    ConceptSetProposal,
    ConceptSetReview,
    ConceptSetScope,
    MemberReviewAction,
)
from biosemalign.schemas.provenance import (
    ModelCallRecord,
    ModelProvenance,
    Provenance,
    ResourceProvenance,
    RunContext,
)
from biosemalign.schemas.request import AlignmentRequest, MappingTask
from biosemalign.schemas.sau import (
    ContextEnvelope,
    ContextualAttributes,
    Mention,
    ReadinessAssessment,
    SemanticAlignmentUnit,
)
from biosemalign.schemas.source import SourceRecord

#: Top-level contracts, exported to JSON Schema by ``biosemalign.schemas.export``.
ROOT_CONTRACTS: tuple[type[VersionedModel], ...] = (
    AlignmentRequest,
    SemanticAlignmentUnit,
    KnowledgePackage,
    AlignmentProposal,
    AlignmentDecision,
    AlignmentArtifact,
    CodingArtifact,
    ConceptSetProposal,
    ConceptSetDecision,
    ConceptSetArtifact,
    ConceptSetReview,
    ConceptSet,
    BatchAlignmentRecord,
    ResearchRunManifest,
    ReviewArtifact,
    ReviewDecision,
    Provenance,
    GoldMapping,
    GoldConceptSet,
)

__all__ = [
    "ROOT_CONTRACTS",
    "SCHEMA_VERSION",
    "AlignmentArtifact",
    "AlignmentDecision",
    "AlignmentProposal",
    "AlignmentRequest",
    "BatchAlignmentRecord",
    "BioSemAlignModel",
    "CandidateConcept",
    "CodedConcept",
    "CodingArtifact",
    "CodingPolicy",
    "CodingTierAttempt",
    "ConceptSet",
    "ConceptSetArtifact",
    "ConceptSetDecision",
    "ConceptSetMember",
    "ConceptSetProposal",
    "ConceptSetReview",
    "ConceptSetScope",
    "ConceptValidation",
    "ContextEnvelope",
    "ContextualAttributes",
    "Definition",
    "ExpansionMember",
    "ExpansionSet",
    "ExpansionStep",
    "ExtensibleModel",
    "GoldConceptSet",
    "GoldMapping",
    "GoldSetMember",
    "KnowledgeConflict",
    "KnowledgePackage",
    "KnowledgeStatement",
    "MappingTask",
    "MemberReviewAction",
    "Mention",
    "ModelCallRecord",
    "ModelProvenance",
    "Provenance",
    "ReadinessAssessment",
    "RefinementOutcome",
    "ResearchRunManifest",
    "ResourceProvenance",
    "RetrievalEvidence",
    "ReviewArtifact",
    "ReviewDecision",
    "ReviewQueueItem",
    "RoutingFeatures",
    "RunContext",
    "SelectedConcept",
    "SemanticAlignmentUnit",
    "SemanticLoss",
    "SourceRecord",
    "ValidationFinding",
    "ValidationResult",
    "VersionedModel",
]
