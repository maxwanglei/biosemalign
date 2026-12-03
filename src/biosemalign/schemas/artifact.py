"""Complete, auditable pipeline and batch records.

An :class:`AlignmentDecision` is intentionally compact.  It is not, by itself,
enough to reproduce or review a mapping because it omits the source context,
retrieved alternatives, and pre-validation proposal.  These contracts keep
that full evidence chain together in JSONL output.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import Field, model_validator

from biosemalign.enums import (
    Authority,
    ConceptStatus,
    DecisionType,
    LinkKind,
    RelationshipType,
    RetrievalChannel,
    RoutingStatus,
    Severity,
    ValidationStatus,
)
from biosemalign.schemas.base import VersionedModel
from biosemalign.schemas.decision import (
    AlignmentDecision,
    AlignmentProposal,
    ReviewQueueItem,
    RoutingFeatures,
    SelectedConcept,
    ValidationResult,
)
from biosemalign.schemas.knowledge import CandidateConcept, KnowledgePackage
from biosemalign.schemas.provenance import ResourceProvenance, require_unique_resources
from biosemalign.schemas.sau import SemanticAlignmentUnit, canonical_preserved_attributes
from biosemalign.util import normalize_text, stable_id

__all__ = ["AlignmentArtifact", "BatchAlignmentRecord", "ReviewArtifact"]


class AlignmentArtifact(VersionedModel):
    """Every material input and output from one alignment attempt."""

    artifact_id: str = Field(description="Unique identifier for this run-specific artifact.")
    run_id: str
    mapping_key: str
    sau: SemanticAlignmentUnit
    knowledge_package: KnowledgePackage
    proposal: AlignmentProposal
    validation: ValidationResult
    decision: AlignmentDecision

    @model_validator(mode="after")
    def _identities_are_consistent(self) -> AlignmentArtifact:
        sau_id = self.sau.sau_id
        identities = {
            "knowledge_package": self.knowledge_package.sau_id,
            "proposal": self.proposal.sau_id,
            "decision": self.decision.sau_id,
        }
        mismatches = {name: value for name, value in identities.items() if value != sau_id}
        if mismatches:
            raise ValueError(
                f"artifact components do not share SAU identity {sau_id!r}: {mismatches}"
            )
        if self.mapping_key != self.sau.mapping_key:
            raise ValueError("artifact mapping_key does not match its SAU")
        if self.run_id != self.decision.provenance.run_id:
            raise ValueError("artifact run_id does not match decision provenance")
        if self.run_id != self.sau.provenance.run_id:
            raise ValueError("artifact run_id does not match SAU provenance")
        if self.validation != self.decision.validation:
            raise ValueError("artifact validation does not match the routed decision")
        _validate_provenance_consistency(self)
        _validate_resolution_trace(self)
        _validate_concordance_fields(self)
        if self.decision.source_value != self.sau.source.raw_value:
            raise ValueError("decision source value does not match the SAU source")
        if self.decision.record_id != self.sau.source.record_id:
            raise ValueError("decision record ID does not match the SAU source")
        canonical_attributes = canonical_preserved_attributes(self.sau.attributes)
        if self.decision.preserved_attributes != canonical_attributes:
            raise ValueError("decision preserved attributes do not match the SAU")

        if self.validation.status is ValidationStatus.REJECTED:
            if not _is_sanitized_rejection(self):
                raise ValueError("rejected proposals must be sanitized and routed to review")
            _validate_links(self)
            _validate_refinement(self)
            _validate_verdict(self)
            _validate_artifact_id(self)
            return self

        _validate_verdict(self)
        if self.proposal.preserved_attributes != canonical_attributes:
            raise ValueError("validated proposal preserved attributes do not match the SAU")

        proposal_ids = [concept.concept_id for concept in self.proposal.selected_concepts]
        decision_ids = [concept.concept_id for concept in self.decision.selected_concepts]
        if proposal_ids != decision_ids:
            raise ValueError("decision selections do not match the validated proposal")
        if self.decision.decision is not self.proposal.decision:
            raise ValueError("decision outcome does not match the validated proposal")
        if self.decision.relationship_to_source is not self.proposal.relationship_to_source:
            raise ValueError("decision relationship does not match the validated proposal")
        for name in ("source_level_concept", "analysis_level_concept"):
            proposed = getattr(self.proposal, name)
            decided = getattr(self.decision, name)
            if (proposed.concept_id if proposed else None) != (
                decided.concept_id if decided else None
            ):
                raise ValueError(f"decision {name} does not match the validated proposal")

        for name in (
            "semantic_loss",
            "unsupported_inferences",
            "missing_information",
            "evidence_references",
            "rationale",
        ):
            if getattr(self.decision, name) != getattr(self.proposal, name):
                raise ValueError(f"decision {name} does not match the validated proposal")

        _validate_canonical_decision_concepts(self)
        _validate_links(self)
        _validate_refinement(self)
        _validate_evidence_references(self)
        _validate_routing_features(self)
        _validate_artifact_id(self)
        return self


def _validate_provenance_consistency(artifact: AlignmentArtifact) -> None:
    sau_provenance = artifact.sau.provenance
    decision_provenance = artifact.decision.provenance
    for field_name in (
        "package_version",
        "profile_name",
        "profile_version",
        "source_adapter",
        "source_adapter_version",
        "identifier_hmac_key_fingerprint",
    ):
        if getattr(sau_provenance, field_name) != getattr(decision_provenance, field_name):
            raise ValueError(f"decision provenance {field_name} does not match SAU provenance")
    if decision_provenance.validation_rules_version != artifact.validation.rules_version:
        raise ValueError("decision provenance validation rules do not match artifact validation")

    decided_resources = {
        (resource.resource_name.casefold(), resource.provider_name.casefold()): resource
        for resource in decision_provenance.resources
    }
    for packaged in artifact.knowledge_package.resource_provenance:
        decided = decided_resources.get(
            (packaged.resource_name.casefold(), packaged.provider_name.casefold())
        )
        if decided is None:
            raise ValueError("decision provenance omits a Knowledge Package resource")
        for field_name in (
            "provider_version",
            "terminology_release",
            "api_version",
            "mode",
        ):
            if getattr(packaged, field_name) != getattr(decided, field_name):
                raise ValueError(
                    f"decision resource provenance {field_name} does not match the package"
                )
        if (
            decided.cache_hits < packaged.cache_hits
            or decided.network_calls < packaged.network_calls
        ):
            raise ValueError("decision resource counters precede the Knowledge Package snapshot")


def _validate_concordance_fields(artifact: AlignmentArtifact) -> None:
    """Concordance on the decision must be exactly what the package derives."""
    package = artifact.knowledge_package
    decision = artifact.decision
    expected_state = package.concordance.state if package.concordance is not None else None
    source_level = decision.source_level_concept
    expected_codes = (
        package.equivalents_of(
            artifact.sau.task.source_vocabulary(source_level.vocabulary), source_level.concept_id
        )
        if source_level is not None
        else []
    )
    if decision.concordance_state is not expected_state:
        raise ValueError("decision concordance state does not match the knowledge package")
    if decision.matched_codes != expected_codes:
        raise ValueError("decision matched codes are not the package's equivalence group")
    if package.concordance is not None:
        all_members = {
            (m.vocabulary.casefold(), m.concept_code)
            for group in package.concordance.groups
            for m in group.members
        }
        for group in package.concordance.groups:
            for code in group.linked:
                if (code.vocabulary.casefold(), code.concept_code) in all_members:
                    raise ValueError("equivalence group linked code overlaps a matched member")
                candidate = package.candidate_by_qualified_id(code.vocabulary, code.concept_code)
                if candidate is None:
                    raise ValueError(
                        "equivalence group linked code is absent from the knowledge package"
                    )
                if RetrievalChannel.OFFICIAL_CROSSWALK not in candidate.channels:
                    raise ValueError(
                        "equivalence group linked code lacks OFFICIAL_CROSSWALK retrieval evidence"
                    )


def _validate_links(artifact: AlignmentArtifact) -> None:
    """The package's typed links must be what its evidence supports.

    Under a built-in target spec the links are derived again and must match
    exactly. Under another spec each link is checked against the package: its
    source and route share an equivalence group, and a projection is an edge
    the route concept carries.
    """
    package = artifact.knowledge_package
    links = package.links
    if links is None:
        version = _schema_version_tuple(artifact.schema_version)
        if version is None or version >= (0, 4, 0):
            raise ValueError("schema 0.4.0 mapping artifacts require package.links")
        return
    if links.granularity != artifact.sau.task.desired_granularity:
        raise ValueError("package links follow a different granularity than the task")
    from biosemalign.modules.link.targets import derive_link_set
    from biosemalign.targets import builtin_specs

    spec = next(
        (
            spec
            for spec in builtin_specs().values()
            if spec.label == links.target_spec and spec.digest == links.target_spec_sha256
        ),
        None,
    )
    if spec is not None:
        if derive_link_set(package, spec, links.granularity) != links:
            raise ValueError("package links are not the links its evidence supports")
        return
    groups = package.concordance.groups if package.concordance is not None else []
    for link in links.links:
        src = (link.source.vocabulary, link.source.concept_code)
        via_key = (link.via.vocabulary, link.via.concept_code)
        if src != via_key and not any(
            src in {(m.vocabulary, m.concept_code) for m in g.members}
            and via_key in {(m.vocabulary, m.concept_code) for m in (*g.members, *g.linked)}
            for g in groups
        ):
            raise ValueError("a package link joins codes no equivalence group joins")
        via = package.candidate_by_qualified_id(link.via.vocabulary, link.via.concept_code)
        if via is None:
            raise ValueError("a package link routes through a concept absent from the package")
        if link.kind is LinkKind.EQUIVALENCE:
            if (link.target.vocabulary, link.target.concept_code) != (
                via.vocabulary,
                via.candidate_id,
            ):
                raise ValueError("an equivalence link must lead to its route concept")
            continue
        if not any(
            statement.authority is not Authority.LLM_INTERNAL_KNOWLEDGE
            and statement.predicate in link.predicates
            and (statement.object_vocabulary or via.vocabulary) == link.target.vocabulary
            and statement.object_id == link.target.concept_code
            for statement in via.relationships
        ):
            raise ValueError(
                "package links contain a projection link resting on an edge absent from the package"
            )


def _validate_refinement(artifact: AlignmentArtifact) -> None:
    """Keep decision refinement consistent with bounded package refinement evidence."""
    pkg_ref = artifact.knowledge_package.refinement
    dec_ref = artifact.decision.refinement
    if artifact.validation.status is ValidationStatus.REJECTED:
        if dec_ref is not None:
            raise ValueError("rejected proposals must not carry decision refinement")
        return
    if dec_ref != pkg_ref:
        raise ValueError("decision refinement does not match package refinement")
    if (
        pkg_ref is not None
        and pkg_ref.status == "unique"
        and pkg_ref.selected is not None
        and artifact.knowledge_package.candidate_by_qualified_id(
            pkg_ref.selected.vocabulary, pkg_ref.selected.concept_code
        )
        is None
    ):
        raise ValueError("unique refinement selection is absent from the knowledge package")


def _validate_resolution_trace(artifact: AlignmentArtifact) -> None:
    """Keep tier attribution consistent with the workflow and the proposal."""
    provenance = artifact.decision.provenance
    trace = provenance.resolution
    if trace is None:
        return
    attempted = [attempt.tier for attempt in trace.attempts]
    if provenance.workflow is not None:
        configured = [tier.name for tier in provenance.workflow.tiers]
        if attempted != configured[: len(attempted)]:
            raise ValueError("resolution trace tiers do not follow the recorded workflow order")
        if trace.resolved_by_tier is None and attempted != configured:
            raise ValueError("an exhausted cascade must record an attempt for every tier")
    if trace.resolved_by_tier is None and not (
        artifact.proposal.decision is DecisionType.ABSTAINED
        and artifact.proposal.requested_human_review
    ):
        raise ValueError("an exhausted cascade must abstain and request human review")
    # The artifact carries the last attempted tier's package, so that tier's
    # recorded coding must be exactly the package's concordance.
    last = trace.attempts[-1]
    concordance = artifact.knowledge_package.concordance
    recorded = last.concordance_state is not None or bool(last.exact_matches)
    if recorded and (
        concordance is None
        or last.concordance_state is not concordance.state
        or list(last.exact_matches) != concordance.groups
    ):
        raise ValueError("the last tier's recorded exact matches differ from its package")


def _validate_verdict(artifact: AlignmentArtifact) -> None:
    findings = artifact.validation.findings
    if any(finding.severity is Severity.ERROR for finding in findings):
        expected = ValidationStatus.REJECTED
    elif artifact.proposal.requested_human_review:
        expected = ValidationStatus.HUMAN_REVIEW_REQUIRED
    elif any(finding.severity is Severity.WARNING for finding in findings):
        expected = ValidationStatus.VALID_WITH_WARNING
    elif artifact.proposal.semantic_loss:
        expected = ValidationStatus.VALID_WITH_SEMANTIC_LOSS
    else:
        expected = ValidationStatus.VALID
    if artifact.validation.status is not expected:
        raise ValueError("artifact validation status does not match findings and proposal")


def _is_sanitized_rejection(artifact: AlignmentArtifact) -> bool:
    decision = artifact.decision
    expected_features = RoutingFeatures(
        relationship_type=RelationshipType.UNSUPPORTED_MAPPING,
        missing_attributes=list(artifact.sau.readiness.missing_context),
        validator_error_count=len(artifact.validation.errors),
        validator_warning_count=len(artifact.validation.warnings),
    )
    expected_reasons = [
        f"validation rejected the proposal: {finding.code}"
        for finding in artifact.validation.errors
    ]
    return (
        decision.decision is DecisionType.ABSTAINED
        and decision.relationship_to_source is RelationshipType.UNSUPPORTED_MAPPING
        and not decision.selected_concepts
        and decision.source_level_concept is None
        and decision.analysis_level_concept is None
        and not decision.semantic_loss
        and not decision.unsupported_inferences
        and decision.missing_information == list(artifact.sau.readiness.missing_context)
        and not decision.evidence_references
        and decision.rationale is None
        and decision.routing_status is RoutingStatus.HUMAN_REVIEW
        and decision.refinement is None
        and decision.routing_features == expected_features
        and decision.routing_reasons == expected_reasons
    )


def _validate_canonical_decision_concepts(artifact: AlignmentArtifact) -> None:
    target_vocabulary = artifact.sau.task.target_terminology
    verified_active = {
        finding.concept_id
        for finding in artifact.validation.findings
        if finding.code == "STATUS_VERIFIED_ACTIVE" and finding.concept_id is not None
    }

    def canonical(
        proposed: SelectedConcept | None, *, source: bool = False
    ) -> SelectedConcept | None:
        if proposed is None:
            return None
        vocabulary = (
            artifact.sau.task.source_vocabulary(proposed.vocabulary)
            if source
            else target_vocabulary
        )
        evidence = artifact.knowledge_package.evidence_for(vocabulary, proposed.concept_id)
        if evidence is None:
            raise ValueError("validated proposal concept is absent from canonical package evidence")
        if proposed.vocabulary.casefold() != evidence.vocabulary.casefold():
            raise ValueError("validated proposal concept vocabulary is not canonical")
        if evidence.label is not None and normalize_text(proposed.label) != normalize_text(
            evidence.label
        ):
            raise ValueError("validated proposal concept label is not canonical")
        if (
            proposed.concept_class is not None
            and evidence.concept_class is not None
            and proposed.concept_class.casefold() != evidence.concept_class.casefold()
        ):
            raise ValueError("validated proposal concept class is not canonical")
        if proposed.status is not ConceptStatus.UNKNOWN and proposed.status is not evidence.status:
            raise ValueError("validated proposal concept status is not canonical")
        status = ConceptStatus.ACTIVE if proposed.concept_id in verified_active else evidence.status
        return SelectedConcept(
            concept_id=evidence.concept_id,
            label=evidence.label or "[label unavailable in bounded evidence]",
            vocabulary=evidence.vocabulary,
            concept_class=evidence.concept_class,
            status=status,
            relationship_to_source=proposed.relationship_to_source,
            note=proposed.note,
        )

    expected_selected = [canonical(concept) for concept in artifact.proposal.selected_concepts]
    if artifact.decision.selected_concepts != expected_selected:
        raise ValueError("decision selected concept metadata is not canonical package evidence")
    if artifact.decision.source_level_concept != canonical(
        artifact.proposal.source_level_concept, source=True
    ):
        raise ValueError("decision source-level concept metadata is not canonical package evidence")
    if artifact.decision.analysis_level_concept != canonical(
        artifact.proposal.analysis_level_concept
    ):
        raise ValueError(
            "decision analysis-level concept metadata is not canonical package evidence"
        )


def _validate_evidence_references(artifact: AlignmentArtifact) -> None:
    allowed = {
        f"{statement.subject_id}--{statement.predicate}->{statement.object_id}"
        for candidate in artifact.knowledge_package.candidates
        for statement in candidate.relationships
    }
    allowed.update(policy.policy_id for policy in artifact.knowledge_package.coding_policies)
    unexpected = set(artifact.proposal.evidence_references) - allowed
    if unexpected:
        raise ValueError(
            f"proposal evidence references are absent from the package: {sorted(unexpected)}"
        )


def _validate_routing_features(artifact: AlignmentArtifact) -> None:
    features = artifact.decision.routing_features
    if features is None:
        raise ValueError("auditable decisions require routing features")
    # Keep the persisted audit vector coupled to the same evidence-derived
    # calculation used by the router. Checking only the relationship and
    # lifecycle fields would still permit forged match, rank, channel, or
    # lexical signals to survive serialization.
    from biosemalign.routing.features import extract_features

    expected = extract_features(
        sau=artifact.sau,
        package=artifact.knowledge_package,
        proposal=artifact.proposal,
        validation=artifact.validation,
    )
    if features != expected:
        raise ValueError("routing features do not match canonical artifact evidence")
    if (
        artifact.validation.status
        in {
            ValidationStatus.HUMAN_REVIEW_REQUIRED,
            ValidationStatus.VALID_WITH_WARNING,
        }
        and artifact.decision.routing_status is not RoutingStatus.HUMAN_REVIEW
    ):
        raise ValueError("review-required validation status must route to human review")


#: Optional fields added to nested contracts in schema 0.3.0, as paths into the
#: hashed payload (``*`` matches every list item). An artifact written earlier
#: was hashed without them, so they are dropped — only while still at their
#: empty default — before its content hash is recomputed.
_FIELDS_ADDED_IN_0_3_0: tuple[tuple[str, ...], ...] = (
    ("sau", "mention", "retrieval_text"),
    ("sau", "provenance", "workflow"),
    ("sau", "provenance", "resolution"),
    ("sau", "provenance", "resources", "*", "content_sha256"),
    ("knowledge_package", "concordance"),
    ("knowledge_package", "resource_provenance", "*", "content_sha256"),
    ("decision", "provenance", "workflow"),
    ("decision", "provenance", "resolution"),
    ("decision", "provenance", "memo"),
    ("sau", "provenance", "memo"),
    ("decision", "provenance", "resources", "*", "content_sha256"),
    ("decision", "concordance_state"),
    ("decision", "matched_codes"),
    ("sau", "task", "source_terminologies"),
    ("knowledge_package", "candidates", "*", "relationships", "*", "object_vocabulary"),
    ("knowledge_package", "ontology_guidance", "*", "object_vocabulary"),
    ("knowledge_package", "umls_guidance", "*", "object_vocabulary"),
    ("knowledge_package", "kg_guidance", "*", "object_vocabulary"),
    ("knowledge_package", "conflicts", "*", "statements", "*", "object_vocabulary"),
    ("knowledge_package", "links"),
    ("decision", "provenance", "workflow", "target_spec"),
    ("decision", "provenance", "workflow", "target_spec_sha256"),
    ("sau", "provenance", "workflow", "target_spec"),
    ("sau", "provenance", "workflow", "target_spec_sha256"),
)


#: Optional fields added to nested contracts in schema 0.4.0.
_FIELDS_ADDED_IN_0_4_0: tuple[tuple[str, ...], ...] = (
    ("sau", "mention", "extractor"),
    ("sau", "mention", "fidelity"),
    ("sau", "mention", "retrieval_text_from_model"),
    ("knowledge_package", "candidates", "*", "relationships", "*", "object_class"),
    ("knowledge_package", "candidates", "*", "retrieval_evidence", "*", "from_model_suggestion"),
    ("knowledge_package", "ontology_guidance", "*", "object_class"),
    ("knowledge_package", "umls_guidance", "*", "object_class"),
    ("knowledge_package", "kg_guidance", "*", "object_class"),
    ("knowledge_package", "conflicts", "*", "statements", "*", "object_class"),
    ("knowledge_package", "refinement"),
    ("proposal", "refinement"),
    ("decision", "refinement"),
    ("sau", "provenance", "workflow", "tiers", "*", "operators", "*", "uses_model"),
    ("sau", "provenance", "workflow", "validators", "*", "uses_model"),
    ("sau", "provenance", "model_calls"),
    ("decision", "provenance", "workflow", "tiers", "*", "operators", "*", "uses_model"),
    ("decision", "provenance", "workflow", "validators", "*", "uses_model"),
    ("decision", "provenance", "model_calls"),
)


#: Optional fields added to nested contracts in schema 0.5.0.
_FIELDS_ADDED_IN_0_5_0: tuple[tuple[str, ...], ...] = (
    ("knowledge_package", "concordance", "groups", "*", "linked"),
    ("decision", "provenance", "resolution", "attempts", "*", "exact_matches", "*", "linked"),
    ("sau", "provenance", "resolution", "attempts", "*", "exact_matches", "*", "linked"),
)


def _schema_version_tuple(version: str) -> tuple[int, ...] | None:
    try:
        return tuple(int(part) for part in version.split("."))
    except ValueError:
        return None


def _is_empty_default(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, bool):
        return value is False
    return value == [] or value == {}


def _drop_default(node: Any, path: tuple[str, ...]) -> None:
    head, *rest = path
    if head == "*":
        for item in node if isinstance(node, list) else []:
            _drop_default(item, tuple(rest))
    elif isinstance(node, dict):
        if not rest:
            if head in node and _is_empty_default(node[head]):
                node.pop(head, None)
        elif head in node:
            _drop_default(node[head], tuple(rest))


def _validate_artifact_id(artifact: AlignmentArtifact) -> None:
    payload: dict[str, Any] = {
        "run_id": artifact.run_id,
        "sau": artifact.sau.model_dump(mode="json"),
        "knowledge_package": artifact.knowledge_package.model_dump(mode="json"),
        "proposal": artifact.proposal.model_dump(mode="json"),
        "validation": artifact.validation.model_dump(mode="json"),
        "decision": artifact.decision.model_dump(mode="json"),
    }
    version = _schema_version_tuple(artifact.schema_version)
    if version is not None and version < (0, 5, 0):
        for path in _FIELDS_ADDED_IN_0_5_0:
            _drop_default(payload, path)
    if version is not None and version < (0, 4, 0):
        for path in _FIELDS_ADDED_IN_0_4_0:
            _drop_default(payload, path)
    if version is not None and version < (0, 3, 0):
        for path in _FIELDS_ADDED_IN_0_3_0:
            _drop_default(payload, path)
    if artifact.artifact_id != stable_id("ART", payload, length=32):
        raise ValueError("artifact_id does not match its canonical evidence payload")


class BatchAlignmentRecord(VersionedModel):
    """Auditable outcome for one source row.

    Blank and failed rows are records rather than disappearing from output.
    Successful records carry a complete :class:`AlignmentArtifact`.
    """

    row_number: int = Field(ge=1)
    status: Literal["success", "error", "skipped"]
    source_value: str | None = None
    record_id: str | None = None
    artifact: AlignmentArtifact | None = None
    resource_provenance: list[ResourceProvenance] = Field(
        default_factory=list,
        description="Cumulative resource counters after this row, including failed rows.",
    )
    error_code: str | None = None
    error_message: str | None = None

    @model_validator(mode="after")
    def _payload_matches_status(self) -> BatchAlignmentRecord:
        require_unique_resources(self.resource_provenance)
        if self.status == "success" and self.artifact is None:
            raise ValueError("successful batch records require an artifact")
        if self.status == "success" and (
            self.error_code is not None or self.error_message is not None
        ):
            raise ValueError("successful batch records must not carry error fields")
        if self.status != "success" and self.artifact is not None:
            raise ValueError("only successful batch records may carry an artifact")
        if self.status in {"error", "skipped"} and not self.error_code:
            raise ValueError(f"{self.status} batch records require an error_code")
        if self.artifact is not None:
            if self.source_value != self.artifact.sau.source.raw_value:
                raise ValueError("batch source value does not match its artifact")
            if self.record_id != self.artifact.sau.source.record_id:
                raise ValueError("batch record ID does not match its artifact")
            source_row_number = self.artifact.sau.source.row.get("source_row_number")
            if source_row_number is None:
                raise ValueError("batch artifact SAU has no canonical source row number")
            if isinstance(source_row_number, bool) or str(source_row_number) != str(
                self.row_number
            ):
                raise ValueError("batch row number does not match its artifact occurrence")
            decision_resources = self.artifact.decision.provenance.resources
            if not self.resource_provenance:
                object.__setattr__(
                    self,
                    "resource_provenance",
                    [resource.model_copy(deep=True) for resource in decision_resources],
                )
            snapshots = {
                (resource.resource_name, resource.provider_name): resource
                for resource in self.resource_provenance
            }
            for decision_resource in decision_resources:
                snapshot = snapshots.get(
                    (decision_resource.resource_name, decision_resource.provider_name)
                )
                if snapshot is None:
                    raise ValueError("batch resource snapshot omits a decision resource")
                if (
                    snapshot.terminology_release != decision_resource.terminology_release
                    or snapshot.provider_version != decision_resource.provider_version
                    or snapshot.mode is not decision_resource.mode
                    or snapshot.cache_hits < decision_resource.cache_hits
                    or snapshot.network_calls < decision_resource.network_calls
                ):
                    raise ValueError("batch resource snapshot contradicts decision provenance")
        return self


class ReviewArtifact(VersionedModel):
    """Human-review queue entry paired with its complete evidence artifact."""

    artifact: AlignmentArtifact
    review_item: ReviewQueueItem

    @model_validator(mode="after")
    def _review_identity_matches(self) -> ReviewArtifact:
        if self.review_item.sau_id != self.artifact.sau.sau_id:
            raise ValueError("review item does not refer to the artifact SAU")
        if self.review_item.decision != self.artifact.decision:
            raise ValueError("review item decision does not match the artifact decision")
        if self.review_item.source_value != self.artifact.sau.source.raw_value:
            raise ValueError("review source value does not match the artifact SAU")
        if self.review_item.mention_text != self.artifact.sau.mention.text:
            raise ValueError("review mention text does not match the artifact SAU")

        expected_candidates = [
            _review_candidate(candidate) for candidate in self.artifact.knowledge_package.candidates
        ]
        if self.review_item.candidates_considered != expected_candidates:
            raise ValueError("review candidates do not match canonical package candidates")
        expected_messages = [
            f"{finding.code}: {finding.message}" for finding in self.artifact.validation.findings
        ]
        if self.review_item.validator_messages != expected_messages:
            raise ValueError("review validator messages do not match artifact validation")
        if self.review_item.reason_for_review != self.artifact.decision.routing_reasons:
            raise ValueError("review reasons do not match artifact routing reasons")
        expected_priority = len(self.artifact.validation.errors) * 10 + len(
            self.artifact.validation.warnings
        )
        if self.review_item.priority != expected_priority:
            raise ValueError("review priority does not match artifact validation severity")
        return self


def _review_candidate(candidate: CandidateConcept) -> SelectedConcept:
    return SelectedConcept(
        concept_id=candidate.candidate_id,
        label=candidate.preferred_label,
        vocabulary=candidate.vocabulary,
        concept_class=candidate.concept_class,
        status=candidate.status,
        note=(
            "channels: "
            + ", ".join(sorted(channel.value for channel in candidate.channels))
            + f"; best score {candidate.best_score:.1f}"
        ),
    )
