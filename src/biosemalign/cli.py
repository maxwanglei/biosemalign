"""Command-line interface (§16)."""

from __future__ import annotations

import csv
import json
import os
import sys
from collections.abc import Iterator
from datetime import datetime
from itertools import chain, islice
from pathlib import Path
from typing import Annotated, Any

import typer

from biosemalign._version import __version__
from biosemalign.api import BatchInputError, BioSemAlign
from biosemalign.enums import ResourceMode
from biosemalign.evaluation.metrics import EvaluationPrediction
from biosemalign.exceptions import BioSemAlignError
from biosemalign.logging import configure_logging
from biosemalign.profiles.loader import available_profiles, load_profile
from biosemalign.profiles.migrate import migrate_profile_yaml
from biosemalign.run_manifest import (
    build_run_manifest,
    code_tree_sha256,
    effective_settings_sha256,
    file_sha256,
    merge_resource_provenance,
)
from biosemalign.schemas.artifact import AlignmentArtifact, BatchAlignmentRecord
from biosemalign.schemas.decision import AlignmentDecision
from biosemalign.schemas.provenance import ResourceProvenance
from biosemalign.settings import get_settings
from biosemalign.storage.cache import ResponseCache
from biosemalign.storage.jsonl import atomic_text_writer, read_jsonl, read_models
from biosemalign.storage.parquet import decision_to_row, write_csv, write_parquet
from biosemalign.storage.paths import reject_symlink_components
from biosemalign.util import stable_digest, utc_now

app = typer.Typer(
    name="biosemalign",
    help="Context-aware, knowledge-guided biomedical semantic alignment.",
    no_args_is_help=True,
    add_completion=False,
)

ProfileOption = Annotated[
    str, typer.Option("--profile", "-p", help="Task profile name or path to a profile YAML.")
]
ModeOption = Annotated[
    ResourceMode | None,
    typer.Option(
        "--mode",
        help="Resource access mode: ONLINE, CACHE_PREFER, FROZEN, or legacy OFFLINE.",
    ),
]
CacheOption = Annotated[
    Path | None, typer.Option("--cache-dir", help="Provider response cache directory.")
]


@app.callback()
def _main(
    verbose: Annotated[bool, typer.Option("--verbose", "-v", help="Debug logging.")] = False,
) -> None:
    configure_logging(level="DEBUG" if verbose else None)


@app.command()
def version() -> None:
    """Print the package version and schema version."""
    from biosemalign.schemas import SCHEMA_VERSION

    typer.echo(f"biosemalign {__version__} (core schema {SCHEMA_VERSION})")


profiles_app = typer.Typer(help="List and migrate task profiles.")
app.add_typer(profiles_app, name="profiles")


def _echo_profiles() -> None:
    names = available_profiles()
    if not names:
        typer.echo("no profiles found")
        raise typer.Exit(code=1)
    for name in names:
        profile = load_profile(name)
        typer.echo(
            f"{name}  v{profile.profile_version}  "
            f"{profile.task.operation} -> {profile.target.terminology}"
            f" ({profile.target.level or 'any level'})"
        )


@profiles_app.callback(invoke_without_command=True)
def list_profiles(ctx: typer.Context) -> None:
    """List discoverable task profiles."""
    if ctx.invoked_subcommand is not None:
        return
    _echo_profiles()


@profiles_app.command("list")
def list_profiles_cmd() -> None:
    """List discoverable task profiles."""
    _echo_profiles()


@profiles_app.command("migrate")
def migrate_profile_cmd(
    path: Annotated[Path, typer.Argument(help="Schema 1 profile YAML file to migrate.")],
) -> None:
    """Convert a Schema 1 task profile to Schema 2 YAML on stdout."""
    import yaml

    try:
        text = path.read_text(encoding="utf-8")
        converted = migrate_profile_yaml(text)
    except (OSError, ValueError, yaml.YAMLError) as exc:
        typer.secho(f"cannot migrate {path}: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=2) from exc
    typer.echo(converted, nl=False)


@app.command("align-text")
def align_text(
    profile: ProfileOption,
    text: Annotated[str, typer.Option("--text", "-t", help="The value to align.")],
    mode: ModeOption = None,
    cache_dir: CacheOption = None,
    output: Annotated[
        Path | None, typer.Option("--output", "-o", help="Write the decision as JSON here.")
    ] = None,
    context: Annotated[
        list[str] | None,
        typer.Option("--context", "-c", help="Context as key=value; repeatable."),
    ] = None,
) -> None:
    """Align a single value and print the resulting decision."""
    with _pipeline(profile, mode, cache_dir) as pipeline:
        decision = pipeline.align_value(text, **_parse_context(context))
        output_dir_mode = pipeline.settings.output_dir_mode
        output_file_mode = pipeline.settings.output_file_mode

    payload = decision.model_dump(mode="json")
    rendered = json.dumps(payload, indent=2, ensure_ascii=False)
    if output is not None:
        with atomic_text_writer(
            output, dir_mode=output_dir_mode, file_mode=output_file_mode
        ) as handle:
            handle.write(rendered + "\n")
        typer.echo(f"wrote {output}")
    else:
        typer.echo(rendered)


@app.command("align-batch")
def align_batch(
    profile: ProfileOption,
    input_path: Annotated[Path, typer.Option("--input", "-i", help="CSV or JSONL input.")],
    output: Annotated[Path, typer.Option("--output", "-o", help="Output path.")],
    value_column: Annotated[str, typer.Option("--value-column", help="Column holding the value.")],
    id_columns: Annotated[
        list[str] | None, typer.Option("--id-columns", help="Identifier columns; repeatable.")
    ] = None,
    context_columns: Annotated[
        list[str] | None, typer.Option("--context-columns", help="Context columns; repeatable.")
    ] = None,
    mode: ModeOption = None,
    cache_dir: CacheOption = None,
    resume: Annotated[
        bool,
        typer.Option("--resume", help="Continue a matching .partial/.checkpoint run."),
    ] = False,
    checkpoint_every: Annotated[
        int,
        typer.Option("--checkpoint-every", min=1, help="Durably checkpoint after N rows."),
    ] = 100,
    memo: Annotated[
        Path | None,
        typer.Option("--memo", help="Persistent crosswalk memo reused across runs (SQLite)."),
    ] = None,
) -> None:
    """Align a batch table, writing a crosswalk plus auditable JSONL artifacts.

    The JSONL contains a success/error/skipped record for every source row;
    successful rows include the SAU, complete Knowledge Package, proposal,
    validation result, and routed decision.  A manifest written last is the
    commit marker for the finalized output pair.
    """
    crosswalk_path = output if output.suffix == ".parquet" else output.with_suffix(".csv")
    jsonl_path = crosswalk_path.with_suffix(".jsonl")
    partial_path = jsonl_path.with_name(jsonl_path.name + ".partial")
    checkpoint_path = jsonl_path.with_name(jsonl_path.name + ".checkpoint.json")
    manifest_path = crosswalk_path.with_suffix(".manifest.json")
    derived_paths = {
        "crosswalk": crosswalk_path.absolute(),
        "artifact JSONL": jsonl_path.absolute(),
        "partial artifact": partial_path.absolute(),
        "checkpoint": checkpoint_path.absolute(),
        "manifest": manifest_path.absolute(),
    }
    input_resolved = input_path.resolve()
    for name, path in derived_paths.items():
        try:
            reject_symlink_components(path)
        except BioSemAlignError as exc:
            raise typer.BadParameter(f"unsafe {name} path: {exc}") from exc
    resolved_outputs = {name: path.resolve() for name, path in derived_paths.items()}
    aliases = [name for name, path in resolved_outputs.items() if path == input_resolved]
    if aliases:
        raise typer.BadParameter(
            "input path must be distinct from every output; it aliases " + ", ".join(aliases)
        )
    if len(set(resolved_outputs.values())) != len(resolved_outputs):
        raise typer.BadParameter("derived batch output paths must be distinct")
    required_columns = [value_column, *(id_columns or []), *(context_columns or [])]
    _validate_input_schema(input_path, required_columns)
    input_hash = file_sha256(input_path)
    started_at = utc_now()

    if resume:
        state = _load_checkpoint(checkpoint_path)
        if not partial_path.is_file():
            raise typer.BadParameter(f"cannot resume: {partial_path} does not exist")
        if state.get("input_sha256") != input_hash:
            raise typer.BadParameter("cannot resume: input content changed since checkpoint")
        started_at = datetime.fromisoformat(str(state["started_at"]))
    else:
        if (
            partial_path.exists()
            or partial_path.is_symlink()
            or checkpoint_path.exists()
            or checkpoint_path.is_symlink()
        ):
            raise typer.BadParameter(
                f"partial output exists; use --resume or remove {partial_path} and "
                f"{checkpoint_path}"
            )
        state = {}
        # A previous manifest must not make in-progress replacement outputs
        # look complete.  The new manifest is written only after both files.
        manifest_path.unlink(missing_ok=True)

    with _pipeline(profile, mode, cache_dir) as pipeline:
        if memo is not None:
            pipeline.attach_memo(memo)
        profile_hash = stable_digest(pipeline.profile.model_dump(mode="json"))
        if state and state.get("profile_sha256") != profile_hash:
            raise typer.BadParameter("cannot resume: effective profile changed since checkpoint")

        configuration_hash = stable_digest(
            {
                "code_tree_sha256": code_tree_sha256(),
                "settings_sha256": effective_settings_sha256(pipeline.settings),
                "input_path": str(input_resolved),
                "input_format": input_path.suffix.casefold(),
                "output_path": str(crosswalk_path.resolve()),
                "value_column": value_column,
                "id_columns": list(id_columns or []),
                "context_columns": list(context_columns or []),
            }
        )
        if state and state.get("configuration_sha256") != configuration_hash:
            raise typer.BadParameter("cannot resume: configuration changed")

        (
            processed_rows,
            counts,
            routing,
            recorded_run_id,
            partial_resources,
        ) = _scan_partial(partial_path)
        state_run_id = str(state["run_id"]) if state.get("run_id") else None
        if state_run_id and recorded_run_id and state_run_id != recorded_run_id:
            raise typer.BadParameter(
                "cannot resume: checkpoint and partial output have different run IDs"
            )
        try:
            checkpoint_rows = int(state.get("processed_rows", 0))
        except (TypeError, ValueError) as exc:
            raise typer.BadParameter("cannot resume: checkpoint row count is invalid") from exc
        if checkpoint_rows > processed_rows:
            raise typer.BadParameter(
                "cannot resume: checkpoint is ahead of the durable partial output"
            )
        if processed_rows > checkpoint_rows:
            # A crash can occur after the partial stream is fsynced and before
            # its checkpoint is atomically advanced. The validated contiguous
            # partial is authoritative and carries a cumulative counter snapshot.
            prior_resources = partial_resources
        else:
            prior_resources = _checkpoint_resources(state, fallback=partial_resources)
        run_id = str(state_run_id or recorded_run_id or pipeline.new_run().run_id)
        run = pipeline.new_run(run_id=run_id)
        rows: Iterator[dict[str, Any] | BatchInputError] = iter(_read_rows(input_path))
        if processed_rows:
            rows = islice(rows, processed_rows, None)

        try:
            first = next(rows)
            pending_rows: Iterator[dict[str, Any] | BatchInputError] = chain((first,), rows)
        except StopIteration:
            if processed_rows == 0:
                typer.echo(f"no rows in {input_path}", err=True)
                raise typer.Exit(code=1) from None
            pending_rows = iter(())

        checkpoint = {
            "checkpoint_version": "2.0.0",
            "run_id": run_id,
            "started_at": started_at.isoformat(),
            "input_path": str(input_path.resolve()),
            "input_sha256": input_hash,
            "profile_name": pipeline.profile.profile_name,
            "profile_sha256": profile_hash,
            "configuration_sha256": configuration_hash,
            "processed_rows": processed_rows,
            "resource_provenance": [
                resource.model_dump(mode="json") for resource in prior_resources
            ],
        }
        _write_checkpoint(
            checkpoint_path,
            checkpoint,
            dir_mode=pipeline.settings.output_dir_mode,
            file_mode=pipeline.settings.output_file_mode,
        )

        flags = os.O_WRONLY | os.O_CREAT | os.O_APPEND | getattr(os, "O_NOFOLLOW", 0)
        if not resume:
            flags |= os.O_EXCL
        try:
            descriptor = os.open(partial_path, flags, pipeline.settings.output_file_mode)
        except OSError as exc:
            raise typer.BadParameter(
                f"cannot open private partial output {partial_path}: {exc}"
            ) from exc
        os.fchmod(descriptor, pipeline.settings.output_file_mode)
        with os.fdopen(descriptor, "a", encoding="utf-8") as handle:
            for record in pipeline.align_batch_records(
                pending_rows,
                value_column=value_column,
                id_columns=list(id_columns or []),
                context_columns=list(context_columns or []),
                start_row=processed_rows + 1,
                run=run,
            ):
                record = record.model_copy(
                    update={
                        "resource_provenance": merge_resource_provenance(
                            prior_resources, record.resource_provenance
                        )
                    }
                )
                handle.write(record.model_dump_json(exclude_none=False) + "\n")
                processed_rows = max(processed_rows, record.row_number)
                counts[record.status] = counts.get(record.status, 0) + 1
                if record.artifact is not None:
                    route = record.artifact.decision.routing_status.value
                    routing[route] = routing.get(route, 0) + 1
                if processed_rows % checkpoint_every == 0:
                    handle.flush()
                    os.fsync(handle.fileno())
                    checkpoint["processed_rows"] = processed_rows
                    checkpoint["resource_provenance"] = _merged_resource_payload(
                        prior_resources, pipeline.knowledge.resource_provenance()
                    )
                    _write_checkpoint(
                        checkpoint_path,
                        checkpoint,
                        dir_mode=pipeline.settings.output_dir_mode,
                        file_mode=pipeline.settings.output_file_mode,
                    )
            handle.flush()
            os.fsync(handle.fileno())

        checkpoint["processed_rows"] = processed_rows
        aggregate_resources = merge_resource_provenance(
            prior_resources, pipeline.knowledge.resource_provenance()
        )
        checkpoint["resource_provenance"] = [
            resource.model_dump(mode="json") for resource in aggregate_resources
        ]
        _write_checkpoint(
            checkpoint_path,
            checkpoint,
            dir_mode=pipeline.settings.output_dir_mode,
            file_mode=pipeline.settings.output_file_mode,
        )
        _require_unchanged_input(input_path, expected_sha256=input_hash)

        crosswalk_rows = _crosswalk_rows(partial_path)
        if crosswalk_path.suffix == ".parquet":
            write_parquet(
                crosswalk_path,
                crosswalk_rows,
                dir_mode=pipeline.settings.output_dir_mode,
                file_mode=pipeline.settings.output_file_mode,
            )
        else:
            write_csv(
                crosswalk_path,
                crosswalk_rows,
                dir_mode=pipeline.settings.output_dir_mode,
                file_mode=pipeline.settings.output_file_mode,
            )
        # Keep the durable partial until the manifest commit marker exists.
        # A crash during finalization can then be resumed deterministically.
        with (
            partial_path.open(encoding="utf-8") as source,
            atomic_text_writer(
                jsonl_path,
                dir_mode=pipeline.settings.output_dir_mode,
                file_mode=pipeline.settings.output_file_mode,
            ) as destination,
        ):
            while chunk := source.read(1024 * 1024):
                destination.write(chunk)

        _require_unchanged_input(input_path, expected_sha256=input_hash)

        manifest = build_run_manifest(
            pipeline=pipeline,
            run_id=run_id,
            started_at=started_at,
            input_sha256=input_hash,
            output_paths=[crosswalk_path, jsonl_path],
            record_counts=counts,
            resources=aggregate_resources,
        )
        with atomic_text_writer(
            manifest_path,
            dir_mode=pipeline.settings.output_dir_mode,
            file_mode=pipeline.settings.output_file_mode,
        ) as handle:
            handle.write(manifest.model_dump_json(indent=2) + "\n")
        partial_path.unlink(missing_ok=True)
        checkpoint_path.unlink(missing_ok=True)
        _fsync_directory(jsonl_path.parent)

    typer.echo(f"processed {processed_rows} source rows")
    typer.echo(f"  crosswalk: {crosswalk_path}")
    typer.echo(f"  full artifacts: {jsonl_path}")
    typer.echo(f"  run manifest: {manifest_path}")
    _print_batch_summary(counts, routing)
    if counts.get("error", 0):
        typer.secho(
            f"batch completed with {counts['error']} row error(s); outputs were finalized",
            fg=typer.colors.RED,
            err=True,
        )
        raise typer.Exit(code=1)


@app.command()
def inspect(
    profile: ProfileOption,
    text: Annotated[str, typer.Option("--text", "-t", help="The value to inspect.")],
    show_knowledge: Annotated[bool, typer.Option("--show-knowledge")] = False,
    show_validation: Annotated[bool, typer.Option("--show-validation")] = False,
    mode: ModeOption = None,
    cache_dir: CacheOption = None,
) -> None:
    """Run one value through the pipeline and explain each stage."""
    with _pipeline(profile, mode, cache_dir) as pipeline:
        artifact = pipeline.align_artifact(pipeline.make_request(text))
        sau = artifact.sau
        package = artifact.knowledge_package
        decision = artifact.decision

        typer.secho(f"\nSAU {sau.sau_id}", bold=True)
        typer.echo(f"  mention:   {sau.mention.text!r}")
        typer.echo(f"  types:     {[t.value for t in sau.mention.semantic_types]}")
        typer.echo(f"  readiness: {sau.readiness.status.value}")
        if sau.readiness.warnings:
            for warning in sau.readiness.warnings:
                typer.echo(f"    ! {warning}")

        typer.secho(f"\nCandidates ({len(package.candidates)})", bold=True)
        for index, candidate in enumerate(package.candidates, start=1):
            channels = ", ".join(sorted(c.value for c in candidate.channels))
            typer.echo(
                f"  {index}. {candidate.candidate_id} [{candidate.concept_class or '?'}] "
                f"{candidate.preferred_label}"
            )
            typer.echo(
                f"       status={candidate.status.value} score={candidate.best_score:.1f} "
                f"sources={candidate.source_vocabularies} via {channels}"
            )
            if show_knowledge:
                for statement in candidate.relationships:
                    typer.echo(
                        f"       - {statement.predicate} -> {statement.object_id} "
                        f"({statement.object_label})"
                    )

        if show_knowledge:
            typer.secho("\nCoding policies", bold=True)
            for policy in package.coding_policies:
                typer.echo(f"  [{policy.policy_id}] {policy.rule}")

        typer.secho("\nDecision", bold=True)
        typer.echo(f"  outcome:      {decision.decision.value}")
        typer.echo(f"  relationship: {decision.relationship_to_source.value}")
        for concept in decision.selected_concepts:
            typer.echo(f"  selected:     {concept.concept_id}  {concept.label}")
        if decision.source_level_concept:
            src = decision.source_level_concept
            typer.echo(f"  source level: {src.concept_id}  {src.label}")
        for loss in decision.semantic_loss:
            typer.echo(f"  loss [{loss.kind.value}]: {loss.source_value or loss.description}")
        typer.echo(f"  validation:   {decision.validation.status.value}")
        typer.echo(f"  routing:      {decision.routing_status.value}")
        for reason in decision.routing_reasons:
            typer.echo(f"    - {reason}")

        if show_validation:
            typer.secho("\nValidator findings", bold=True)
            if not decision.validation.findings:
                typer.echo("  (none)")
            for finding in decision.validation.findings:
                typer.echo(f"  [{finding.severity.value}] {finding.code}: {finding.message}")

        typer.secho("\nProvenance", bold=True)
        for resource in decision.provenance.resources:
            typer.echo(
                f"  {resource.resource_name} release={resource.terminology_release} "
                f"mode={resource.mode.value} cache_hits={resource.cache_hits} "
                f"network={resource.network_calls}"
            )
        model = decision.provenance.model
        if model:
            typer.echo(f"  adjudicator: {model.backend} ({model.model_name})")


@app.command()
def evaluate(
    gold: Annotated[Path, typer.Option("--gold", help="Gold mappings as JSONL.")],
    predictions: Annotated[Path, typer.Option("--predictions", help="Decisions as JSONL.")],
    report: Annotated[
        Path | None, typer.Option("--report", help="Write the report as JSON here.")
    ] = None,
    calibration: Annotated[
        Path | None,
        typer.Option(help="Refuse gold cases this calibration was fitted on."),
    ] = None,
) -> None:
    """Compare predictions against a case-ID keyed gold standard (§22)."""
    from biosemalign.evaluation.metrics import (
        GoldMapping,
        evaluate_predictions,
    )

    try:
        gold_cases = list(read_models(gold, GoldMapping))
        if calibration is not None:
            _require_disjoint_from_calibration(gold_cases, calibration)
        prediction_items = list(_read_prediction_decisions(predictions))
        evaluation = evaluate_predictions(gold_cases, prediction_items)
    except ValueError as exc:
        typer.secho(f"invalid evaluation input: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=2) from exc

    payload = evaluation.as_dict()

    typer.echo(json.dumps(payload, indent=2))
    if report is not None:
        settings = get_settings()
        with atomic_text_writer(
            report,
            dir_mode=settings.output_dir_mode,
            file_mode=settings.output_file_mode,
        ) as handle:
            handle.write(json.dumps(payload, indent=2) + "\n")
        typer.echo(f"wrote {report}", err=True)

    if not evaluation.complete:
        typer.secho(
            "evaluation is incomplete: "
            f"{len(evaluation.missing_prediction_ids)} missing prediction(s), "
            f"{len(evaluation.unexpected_prediction_ids)} unexpected prediction(s)",
            fg=typer.colors.RED,
            err=True,
        )
        raise typer.Exit(code=1)


def _require_disjoint_from_calibration(gold_cases: list[Any], path: Path) -> None:
    from biosemalign.routing.conformal import Calibration, case_digest

    fitted_on = set(Calibration.load(path).case_digests)
    overlap = sorted(case.case_id for case in gold_cases if case_digest(case.case_id) in fitted_on)
    if overlap:
        raise ValueError(
            f"{len(overlap)} evaluation case(s) were used to fit the calibration "
            f"({', '.join(overlap[:5])}); evaluate on held-out cases only"
        )


@app.command()
def calibrate(
    gold: Annotated[Path, typer.Option("--gold", help="Calibration gold mappings as JSONL.")],
    predictions: Annotated[
        Path, typer.Option("--predictions", help="Records or decisions from an uncalibrated run.")
    ],
    output: Annotated[Path, typer.Option("--output", "-o", help="Calibration JSON to write.")],
    alpha: Annotated[
        float, typer.Option(help="Highest tolerated error rate among automatic acceptances.")
    ] = 0.05,
    delta: Annotated[float, typer.Option(help="Allowed probability the guarantee fails.")] = 0.1,
    min_cases: Annotated[
        int, typer.Option(help="Eligible cases a tier needs for its own threshold.")
    ] = 30,
) -> None:
    """Fit per-tier acceptance thresholds with a finite-sample error guarantee."""
    from biosemalign.evaluation.metrics import GoldMapping
    from biosemalign.exceptions import ConfigurationError
    from biosemalign.routing.conformal import calibrate as fit

    try:
        decisions = [
            item.decision if isinstance(item, EvaluationPrediction) else item
            for item in _read_prediction_decisions(predictions)
        ]
        fitted = fit(
            decisions,
            read_models(gold, GoldMapping),
            alpha=alpha,
            delta=delta,
            min_cases=min_cases,
        )
    except (ConfigurationError, ValueError) as exc:
        typer.secho(f"cannot calibrate: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=2) from exc
    settings = get_settings()
    with atomic_text_writer(
        output, dir_mode=settings.output_dir_mode, file_mode=settings.output_file_mode
    ) as handle:
        handle.write(fitted.model_dump_json(indent=2) + "\n")
    typer.echo(f"wrote calibration {output} (digest {fitted.digest})")
    for tier, threshold in sorted(fitted.thresholds.items()):
        if threshold.threshold is None:
            typer.echo(
                f"  {tier}: nothing certified from {threshold.calibration_cases} eligible case(s)"
            )
        else:
            typer.echo(
                f"  {tier}: threshold {threshold.threshold:.2f}; {threshold.accepted} accepted, "
                f"{threshold.errors} error(s); error rate <= {threshold.error_upper_bound:.3f}"
            )


@app.command()
def verify(
    input_path: Annotated[
        Path, typer.Option("--input", "-i", help="Artifact or batch-record JSONL to verify.")
    ],
    profile: Annotated[
        str | None,
        typer.Option("--profile", "-p", help="Also check against the profile that produced them."),
    ] = None,
    show: Annotated[int, typer.Option(help="Invalid artifacts to describe in full.")] = 5,
) -> None:
    """Re-validate persisted artifacts instead of trusting where they came from."""
    from biosemalign.profiles.loader import load_profile
    from biosemalign.verification import verify_jsonl

    task_profile = load_profile(profile) if profile is not None else None
    verified = without_artifact = 0
    invalid = []
    for line, result in enumerate(verify_jsonl(input_path, profile=task_profile), start=1):
        if result is None:
            without_artifact += 1
        elif result.valid:
            verified += 1
        else:
            invalid.append((line, result))

    typer.echo(f"verified: {verified}")
    typer.echo(f"records without an artifact: {without_artifact}")
    typer.echo(f"invalid: {len(invalid)}")
    for line, result in invalid[:show]:
        where = f"line {line}" + (f" (row {result.row_number})" if result.row_number else "")
        typer.secho(f"  {where} {result.artifact_id or '<no id>'}", fg=typer.colors.RED)
        for error in result.errors:
            typer.echo(f"    - {error}")
    if invalid:
        raise typer.Exit(code=1)


@app.command("cache-info")
def cache_info(cache_dir: CacheOption = None) -> None:
    """Summarize the provider response cache."""
    settings = get_settings()
    cache = ResponseCache(cache_dir or settings.cache_dir)
    counts: dict[str, int] = {}
    releases: set[str] = set()
    total = 0
    for entry in cache.entries():
        total += 1
        counts[f"{entry.provider}.{entry.operation}"] = (
            counts.get(f"{entry.provider}.{entry.operation}", 0) + 1
        )
        release = entry.metadata.get("terminology_release")
        if release:
            releases.add(str(release))

    typer.echo(f"cache: {cache.root}")
    typer.echo(f"entries: {total}")
    if releases:
        typer.echo(f"terminology releases: {', '.join(sorted(releases))}")
    for name in sorted(counts):
        typer.echo(f"  {name}: {counts[name]}")


# -- lexicon bundles --------------------------------------------------------

lexicon_app = typer.Typer(
    help="Compile, import, and inspect local lexicon bundles.", no_args_is_help=True
)
app.add_typer(lexicon_app, name="lexicon")


@lexicon_app.command("build")
def lexicon_build(
    source: Annotated[
        list[Path],
        typer.Option(
            "--source",
            help="Directory of contract tables (repeatable: tables are combined, e.g. a base "
            "dictionary plus link overlays).",
        ),
    ],
    declaration: Annotated[
        list[Path],
        typer.Option(
            "--declaration",
            help="Vocabulary declaration, YAML or JSON (repeatable: declarations are merged, "
            "e.g. one per importer).",
        ),
    ],
    output: Annotated[Path, typer.Option("--output", "-o", help="Bundle directory to write.")],
    overwrite: Annotated[bool, typer.Option(help="Replace an existing bundle.")] = False,
    trigram: Annotated[
        bool, typer.Option(help="Build the trigram index for typo-tolerant ranking.")
    ] = True,
) -> None:
    """Validate contract tables and compile them into a pinned bundle."""
    from biosemalign.exceptions import LexiconError
    from biosemalign.knowledge.lexicon.build import build_lexicon, load_declaration
    from biosemalign.knowledge.lexicon.contract import merge_declarations

    try:
        manifest = build_lexicon(
            source,
            output,
            declaration=merge_declarations([load_declaration(path) for path in declaration]),
            overwrite=overwrite,
            trigram_index=trigram,
        )
    except LexiconError as exc:
        typer.secho(str(exc), fg=typer.colors.RED, err=True)
        raise typer.Exit(code=2) from exc
    typer.echo(f"wrote lexicon bundle {output}")
    for name, count in sorted(manifest.row_counts.items()):
        typer.echo(f"  {name}: {count}")
    typer.echo(f"bundle sha256: {manifest.bundle_sha256}")
    typer.echo(
        f"use with: BIOSEMALIGN_LEXICON_PATH={output} "
        f"BIOSEMALIGN_LEXICON_SHA256={manifest.bundle_sha256}"
    )


@lexicon_app.command("info")
def lexicon_info(
    bundle: Annotated[Path, typer.Argument(help="Bundle directory.")],
    sha256: Annotated[
        str | None, typer.Option("--sha256", help="Also require this pinned bundle digest.")
    ] = None,
) -> None:
    """Verify a bundle's integrity, then describe what it serves."""
    from biosemalign.exceptions import LexiconError
    from biosemalign.knowledge.providers.lexicon import LexiconStore

    try:
        store = LexiconStore(bundle, expected_sha256=sha256)
    except LexiconError as exc:
        typer.secho(str(exc), fg=typer.colors.RED, err=True)
        raise typer.Exit(code=2) from exc
    manifest = store.manifest
    store.close()
    typer.echo(f"bundle {bundle}: integrity verified")
    typer.echo(f"  bundle sha256: {manifest.bundle_sha256}")
    typer.echo(f"  built by {manifest.builder} (DuckDB {manifest.duckdb_version})")
    for vocabulary in manifest.vocabularies:
        count = manifest.row_counts.get(f"concepts:{vocabulary.vocabulary_id}", 0)
        typer.echo(
            f"  {vocabulary.vocabulary_id} {vocabulary.release} "
            f"[{vocabulary.license}] {count} concepts"
        )


@lexicon_app.command("link")
def lexicon_link(
    base: Annotated[
        Path, typer.Option("--base", help="Directory of the dictionary's contract tables.")
    ],
    output: Annotated[Path, typer.Option("--output", "-o", help="Directory for the overlays.")],
    athena: Annotated[
        Path | None, typer.Option(help="Athena download (CONCEPT, CONCEPT_RELATIONSHIP, ...).")
    ] = None,
    unii: Annotated[
        Path | None, typer.Option(help="FDA UNII Records file, or the UNIIs zip holding it.")
    ] = None,
    mesh: Annotated[
        list[Path] | None, typer.Option(help="MeSH desc/supp XML file (repeatable).")
    ] = None,
    product_evidence: Annotated[
        Path | None,
        typer.Option(
            help="Product listing table (vocabulary_id, concept_code, product_name, "
            "ingredient_text)."
        ),
    ] = None,
    declaration: Annotated[
        Path | None,
        typer.Option(help="Vocabulary declaration; default <base>/vocabularies.yaml."),
    ] = None,
    target: Annotated[str, typer.Option(help="Target terminology.")] = "RxNorm",
    family: Annotated[
        list[str] | None,
        typer.Option(help="Target family member (repeatable); default target + RxNorm Extension."),
    ] = None,
    allow_version_mismatch: Annotated[
        bool, typer.Option(help="Proceed when Athena's releases differ from the dictionary's.")
    ] = False,
    overwrite: Annotated[bool, typer.Option(help="Replace existing overlays.")] = False,
) -> None:
    """Derive missing links (ingredients, cross-vocabulary keys) as build overlays."""
    from biosemalign.exceptions import LexiconError
    from biosemalign.knowledge.lexicon import get_lexicon_tool
    from biosemalign.knowledge.lexicon.build import load_declaration

    derive_links = get_lexicon_tool("link")

    try:
        report = derive_links(
            base,
            output,
            declaration=load_declaration(declaration) if declaration is not None else None,
            athena=athena,
            unii=unii,
            mesh=mesh or [],
            product_evidence=product_evidence,
            target=target,
            family=family,
            allow_version_mismatch=allow_version_mismatch,
            overwrite=overwrite,
        )
    except LexiconError as exc:
        typer.secho(str(exc), fg=typer.colors.RED, err=True)
        raise typer.Exit(code=2) from exc
    for result in sorted(report.results, key=lambda r: r.rule):
        if result.skipped:
            typer.echo(f"  {result.rule} skipped: {result.skipped}")
        else:
            typer.echo(
                f"  {result.rule} {result.description}: linked {result.linked}/"
                f"{result.considered}, {result.emitted} rows"
            )
    for name, count in report.overlay_rows.items():
        typer.echo(f"  {name}/: {count} new rows")
    link_overlays = ("internal", "external_id", "external_derived")
    sources = " ".join(f"--source {output / name}" for name in link_overlays)
    typer.echo(f"report: {output / 'link_report.md'}")
    typer.echo(
        f"next: biosemalign lexicon build --source {base} {sources} "
        f"--declaration {output / 'vocabularies.yaml'} --output <bundle>"
    )


@lexicon_app.command("audit")
def lexicon_audit(
    bundle: Annotated[Path, typer.Argument(help="Bundle directory.")],
    output: Annotated[Path, typer.Option("--output", "-o", help="Directory for the report.")],
    target: Annotated[str, typer.Option(help="Target terminology.")] = "RxNorm",
    crosswalk: Annotated[
        bool, typer.Option(help="Also write code_to_ingredient.parquet for every active concept.")
    ] = False,
    sha256: Annotated[
        str | None, typer.Option("--sha256", help="Also require this pinned bundle digest.")
    ] = None,
) -> None:
    """Measure how much of a bundle links to the target terminology's ingredients."""
    from biosemalign.exceptions import LexiconError
    from biosemalign.knowledge.lexicon.audit import audit_bundle

    try:
        report = audit_bundle(
            bundle, output, target=target, expected_sha256=sha256, write_crosswalk=crosswalk
        )
    except LexiconError as exc:
        typer.secho(str(exc), fg=typer.colors.RED, err=True)
        raise typer.Exit(code=2) from exc
    typer.echo(f"audited {bundle} against {report.target} ({', '.join(report.family)})")
    for vocabulary, counts in report.vocabularies.items():
        typer.echo(
            f"  {vocabulary}: {counts['reach']}/{counts['active']} active concepts reach an "
            "ingredient"
        )
    typer.echo(f"report: {output / 'audit.md'}")


@lexicon_app.command("embed")
def lexicon_embed(
    bundle: Annotated[Path, typer.Argument(help="Bundle directory.")],
    name: Annotated[str, typer.Option("--name", help="Name of the embedding index.")],
    encoder: Annotated[
        str, typer.Option(help="'hashing' (built-in baseline) or 'sentence_transformers'.")
    ] = "hashing",
    model: Annotated[
        Path | None, typer.Option(help="Local sentence-transformers model directory.")
    ] = None,
    dimension: Annotated[int, typer.Option(help="Hashing encoder dimension.")] = 256,
    overwrite: Annotated[bool, typer.Option(help="Replace an existing index.")] = False,
) -> None:
    """Encode every name of a bundle into a dense embedding index."""
    from biosemalign.exceptions import ConfigurationError
    from biosemalign.knowledge.lexicon.embeddings import (
        HashingEncoder,
        SentenceTransformerEncoder,
        TextEncoder,
        build_embedding_index,
    )

    try:
        chosen: TextEncoder
        if encoder == "hashing":
            chosen = HashingEncoder(dimension)
        elif encoder == "sentence_transformers" and model is not None:
            chosen = SentenceTransformerEncoder(model)
        else:
            raise ConfigurationError(
                "use --encoder hashing, or --encoder sentence_transformers with --model"
            )
        manifest = build_embedding_index(bundle, chosen, name=name, overwrite=overwrite)
    except ConfigurationError as exc:
        typer.secho(str(exc), fg=typer.colors.RED, err=True)
        raise typer.Exit(code=2) from exc
    typer.echo(
        f"wrote embedding index {name!r}: {manifest.vectors} vectors from {manifest.model_id} "
        f"({manifest.dimension} dimensions)"
    )


@lexicon_app.command("import-omop")
def lexicon_import_omop(
    athena: Annotated[Path, typer.Option("--athena", help="Unzipped Athena download.")],
    output: Annotated[Path, typer.Option("--output", "-o", help="Directory for contract tables.")],
    vocabulary: Annotated[
        list[str], typer.Option("--vocabulary", help="Vocabulary to import (repeatable).")
    ],
    relationship_map: Annotated[
        Path | None,
        typer.Option(help="YAML mapping of OMOP relationship_id to engine predicate."),
    ] = None,
    ancestors: Annotated[
        bool, typer.Option(help="Derive has_ingredient edges from CONCEPT_ANCESTOR.")
    ] = True,
    license_class: Annotated[
        str, typer.Option("--license", help="Licence class recorded for each vocabulary.")
    ] = "unspecified",
) -> None:
    """Convert OMOP vocabulary tables into lexicon contract tables."""
    import yaml

    from biosemalign.exceptions import LexiconError
    from biosemalign.knowledge.lexicon import get_lexicon_tool

    import_omop = get_lexicon_tool("import_omop")

    mapping = (
        yaml.safe_load(relationship_map.read_text(encoding="utf-8"))
        if relationship_map is not None
        else None
    )
    try:
        report = import_omop(
            athena,
            output,
            vocabularies=vocabulary,
            relationship_map=mapping,
            derive_ingredients=ancestors,
            license=license_class,
        )
    except LexiconError as exc:
        typer.secho(str(exc), fg=typer.colors.RED, err=True)
        raise typer.Exit(code=2) from exc
    typer.echo(f"wrote contract tables for {', '.join(report.vocabularies)} to {output}")
    for name, count in sorted(report.row_counts.items()):
        typer.echo(f"  {name}: {count}")
    if report.unmapped_relationships:
        typer.echo("relationships left out (no engine predicate mapped):")
        for relationship, count in report.unmapped_relationships.items():
            typer.echo(f"  {relationship}: {count}")
    typer.echo(
        f"next: biosemalign lexicon build --source {output} "
        f"--declaration {output / 'vocabularies.yaml'} --output <bundle>"
    )


OptOption = Annotated[
    list[str] | None,
    typer.Option(
        "--opt",
        help="Tool option as K=V (repeatable); 'true' and 'false' become booleans.",
    ),
]


def _parse_options(pairs: list[str] | None) -> dict[str, Any]:
    options: dict[str, Any] = {}
    for pair in pairs or []:
        key, separator, value = pair.partition("=")
        if not separator or not key.strip():
            typer.secho(f"tool options must be K=V, got {pair!r}", fg=typer.colors.RED, err=True)
            raise typer.Exit(code=2)
        text = value.strip()
        lowered = text.casefold()
        options[key.strip()] = True if lowered == "true" else False if lowered == "false" else text
    return options


def _tool(name: str) -> Any:
    from biosemalign.knowledge.lexicon import get_lexicon_tool

    try:
        return get_lexicon_tool(name)
    except BioSemAlignError as exc:
        typer.secho(str(exc), fg=typer.colors.RED, err=True)
        raise typer.Exit(code=2) from exc


def _echo_report(report: Any) -> None:
    payload = report.to_dict() if hasattr(report, "to_dict") else dict(vars(report))
    for key, value in payload.items():
        if isinstance(value, dict):
            for inner, count in value.items():
                typer.echo(f"  {key}.{inner}: {count}")
        elif key == "ignored_files":
            for name in value:
                typer.echo(f"  ignored: {name}")
        elif isinstance(value, list):
            typer.echo(f"  {key}: {', '.join(map(str, value)) or 'none'}")
        else:
            typer.echo(f"  {key}: {value}")


@lexicon_app.command("import")
def lexicon_import(
    tool: Annotated[str, typer.Argument(help="Importer, e.g. 'meddra' (a domain pack's tool).")],
    source: Annotated[Path, typer.Option("--source", help="Release folder or archive to read.")],
    output: Annotated[Path, typer.Option("--output", "-o", help="Directory for contract tables.")],
    opt: OptOption = None,
) -> None:
    """Convert a terminology release into lexicon contract tables with a pack's importer."""
    options = _parse_options(opt)
    importer = _tool(f"import_{tool}")
    try:
        report = importer(source, output, **options)
    except (BioSemAlignError, TypeError) as exc:
        typer.secho(str(exc), fg=typer.colors.RED, err=True)
        raise typer.Exit(code=2) from exc
    typer.echo(f"wrote contract tables to {output}")
    _echo_report(report)
    typer.echo(
        f"next: biosemalign lexicon build --source {output} "
        f"--declaration {output / 'vocabularies.yaml'} --output <bundle>"
    )


@lexicon_app.command("fetch")
def lexicon_fetch(
    tool: Annotated[str, typer.Argument(help="Downloader, e.g. 'meddra' (a domain pack's tool).")],
    output: Annotated[Path, typer.Option("--output", "-o", help="Empty directory for the files.")],
    opt: OptOption = None,
) -> None:
    """Download a terminology release with a pack's downloader (credentials from settings)."""
    options = _parse_options(opt)
    fetcher = _tool(f"fetch_{tool}")
    try:
        report = fetcher(output, **options)
    except (BioSemAlignError, TypeError) as exc:
        typer.secho(str(exc), fg=typer.colors.RED, err=True)
        raise typer.Exit(code=2) from exc
    typer.echo(f"wrote release files to {output}")
    _echo_report(report)


# -- coding ----------------------------------------------------------------


@app.command("code")
def code(
    bundle: Annotated[Path, typer.Option("--bundle", help="Lexicon bundle directory.")],
    input_path: Annotated[
        Path, typer.Option("--input", "-i", help="Terms to code (.csv, .tsv, .txt, .parquet).")
    ],
    text_column: Annotated[str, typer.Option("--text-column", help="Column holding the term.")],
    output: Annotated[Path, typer.Option("--output", "-o", help="Directory for the outputs.")],
    id_column: Annotated[
        list[str] | None,
        typer.Option("--id-column", help="Column carried to every output row (repeatable)."),
    ] = None,
    count_column: Annotated[
        str | None,
        typer.Option(
            "--count-column",
            help="Column holding how many records each row stands for, such as 'occurrences' "
            "in a pass_on.parquet (default: one record per row).",
        ),
    ] = None,
    vocabulary: Annotated[
        list[str] | None,
        typer.Option("--vocabulary", help="Code against this vocabulary only (repeatable)."),
    ] = None,
    target: Annotated[
        str | None,
        typer.Option(
            help="Terminology whose ingredients codes are annotated with (default: profile target or RxNorm)."
        ),
    ] = None,
    profile: Annotated[
        str | None,
        typer.Option(
            "--profile",
            "-p",
            help="Task profile providing target, vocabularies, and cleaning passes.",
        ),
    ] = None,
    sha256: Annotated[
        str | None, typer.Option("--sha256", help="Require this pinned bundle digest.")
    ] = None,
    overwrite: Annotated[bool, typer.Option(help="Replace existing outputs.")] = False,
) -> None:
    """Steps 1 and 2: attach every dictionary code to every term, in bulk.

    Every code is kept — all vocabularies, linked to the target or not. Each term
    gets a result (resolved, ambiguous, unlinked, uncoded), and every term that is
    not resolved is listed for the next step.
    """
    from biosemalign.exceptions import ConfigurationError, LexiconError
    from biosemalign.profiles.loader import load_profile
    from biosemalign.workflows.coding import code_terms

    try:
        task_profile = load_profile(profile) if profile is not None else None
        report = code_terms(
            bundle,
            input_path,
            output,
            text_column=text_column,
            id_columns=id_column or [],
            count_column=count_column,
            vocabularies=vocabulary,
            target=target,
            expected_sha256=sha256,
            overwrite=overwrite,
            profile=task_profile,
        )
    except (ConfigurationError, LexiconError) as exc:
        typer.secho(str(exc), fg=typer.colors.RED, err=True)
        raise typer.Exit(code=2) from exc
    cleaned_note = (
        f" ({report.coded_terms_cleaned} after cleaning)" if report.coded_terms_cleaned else ""
    )
    results = ", ".join(
        f"{result} {counts['terms']}" for result, counts in report.by_result.items()
    )
    typer.echo(
        f"coded {report.coded_terms}/{report.terms} distinct terms{cleaned_note} "
        f"({report.coded_rows}/{report.rows - report.blank_rows} rows); {results}"
    )
    typer.echo(f"outputs and report: {output}")


# -- phenotyping -----------------------------------------------------------

phenotype_app = typer.Typer(
    help="Propose, review, export, and verify phenotype concept sets.", no_args_is_help=True
)
app.add_typer(phenotype_app, name="phenotype")


@phenotype_app.command("propose")
def phenotype_propose(
    profile: ProfileOption,
    text: Annotated[str, typer.Option("--text", "-t", help="Phenotype idea to expand into a set.")],
    output: Annotated[Path, typer.Option("--output", "-o", help="Output ConceptSetArtifact JSON.")],
    manifest: Annotated[
        Path | None,
        typer.Option("--manifest", help="Also write a research run manifest for this proposal."),
    ] = None,
    mode: ModeOption = None,
    cache_dir: CacheOption = None,
) -> None:
    """Propose a phenotype concept set awaiting human review and approval."""
    settings = get_settings()
    started = utc_now()
    with _pipeline(profile, mode, cache_dir) as pipeline:
        try:
            artifact = pipeline.propose_concept_set(pipeline.make_request(text))
        except BioSemAlignError as exc:
            typer.secho(str(exc), fg=typer.colors.RED, err=True)
            raise typer.Exit(code=2) from exc
        with atomic_text_writer(
            output, dir_mode=settings.output_dir_mode, file_mode=settings.output_file_mode
        ) as handle:
            handle.write(artifact.model_dump_json(indent=2) + "\n")
        if manifest is not None:
            run_manifest = build_run_manifest(
                pipeline=pipeline,
                run_id=artifact.run_id,
                started_at=started,
                input_sha256=stable_digest({"idea": text}),
                output_paths=[output],
                record_counts={"proposed_members": len(artifact.decision.members)},
            )
            with atomic_text_writer(
                manifest, dir_mode=settings.output_dir_mode, file_mode=settings.output_file_mode
            ) as handle:
                handle.write(run_manifest.model_dump_json(indent=2) + "\n")
    typer.echo(
        f"proposed {len(artifact.decision.members)} member(s); "
        f"routing={artifact.decision.routing_status.value}; wrote {output}"
    )


@phenotype_app.command("pool")
def phenotype_pool(
    artifacts: Annotated[
        list[Path],
        typer.Option(
            "--artifact", "-a", help="ConceptSetArtifact JSON (repeatable: pools are united)."
        ),
    ],
    key: Annotated[
        str,
        typer.Option("--key", help="Secret that fixes order and item ids; keep it from raters."),
    ],
    output: Annotated[Path, typer.Option("--output", "-o", help="Blinded rater sheet (CSV).")],
    seed: Annotated[int, typer.Option(help="Reshuffles the order; item ids stay the same.")] = 0,
    exclude: Annotated[
        list[str] | None,
        typer.Option(
            "--exclude", help="Vocabulary:code to leave out, e.g. already rated (repeatable)."
        ),
    ] = None,
) -> None:
    """Write a blinded rater sheet for the union of the artifacts' candidate pools."""
    from biosemalign.evaluation.pool import build_pool, write_pool
    from biosemalign.schemas.phenotyping import ConceptSetArtifact

    try:
        loaded = [
            ConceptSetArtifact.model_validate_json(path.read_text(encoding="utf-8"))
            for path in artifacts
        ]
        rows = build_pool(loaded, key=key, seed=seed, exclude=exclude or ())
    except (OSError, ValueError) as exc:
        typer.secho(f"cannot build the pool: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=2) from exc
    write_pool(output, rows)
    typer.echo(f"wrote {len(rows)} item(s) to {output}")


@phenotype_app.command("review")
def phenotype_review(
    profile: ProfileOption,
    artifact_path: Annotated[
        Path, typer.Option("--artifact", "-a", help="Proposed ConceptSetArtifact JSON.")
    ],
    review_path: Annotated[
        Path, typer.Option("--review", "-r", help="ConceptSetReview JSON with reviewer actions.")
    ],
    output: Annotated[
        Path, typer.Option("--output", "-o", help="Reviewed ConceptSetArtifact JSON.")
    ],
    mode: ModeOption = None,
    cache_dir: CacheOption = None,
) -> None:
    """Apply and record a human reviewer's approval/edits on a concept-set artifact."""
    from biosemalign.schemas.phenotyping import ConceptSetArtifact, ConceptSetReview
    from biosemalign.workflows.phenotyping import apply_concept_set_review

    settings = get_settings()
    try:
        artifact = ConceptSetArtifact.model_validate_json(artifact_path.read_text(encoding="utf-8"))
        review = ConceptSetReview.model_validate_json(review_path.read_text(encoding="utf-8"))
    except ValueError as exc:
        typer.secho(f"invalid phenotype input: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=2) from exc

    with _pipeline(profile, mode, cache_dir) as pipeline:
        try:
            reviewed = apply_concept_set_review(artifact, review, knowledge=pipeline.knowledge)
        except (BioSemAlignError, ValueError) as exc:
            typer.secho(str(exc), fg=typer.colors.RED, err=True)
            raise typer.Exit(code=2) from exc

    with atomic_text_writer(
        output, dir_mode=settings.output_dir_mode, file_mode=settings.output_file_mode
    ) as handle:
        handle.write(reviewed.model_dump_json(indent=2) + "\n")
    assert reviewed.review is not None
    typer.echo(
        f"recorded review {reviewed.review.review_id} (approved={reviewed.review.approved}); "
        f"{len(reviewed.approved_members)} approved member(s); wrote {output}"
    )


@phenotype_app.command("export")
def phenotype_export(
    artifact_path: Annotated[
        Path, typer.Option("--artifact", "-a", help="Reviewed ConceptSetArtifact JSON.")
    ],
    name: Annotated[str, typer.Option("--name", "-n", help="Exported concept set name.")],
    output: Annotated[Path, typer.Option("--output", "-o", help="Output ConceptSet JSON.")],
    version: Annotated[
        str, typer.Option("--version", help="Exported concept set version.")
    ] = "1.0.0",
    scope: Annotated[
        str | None, typer.Option("--scope", help="Filter to 'narrow' or 'broad' (default all).")
    ] = None,
) -> None:
    """Export an approved ConceptSet (refuses unapproved artifacts per G8)."""
    from biosemalign.schemas.phenotyping import ConceptSetArtifact, ConceptSetScope
    from biosemalign.workflows.phenotyping import export_concept_set

    if scope is not None and scope not in {"narrow", "broad"}:
        typer.secho("--scope must be 'narrow' or 'broad'", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=2)

    settings = get_settings()
    try:
        artifact = ConceptSetArtifact.model_validate_json(artifact_path.read_text(encoding="utf-8"))
        chosen_scope: ConceptSetScope | None = (
            "narrow" if scope == "narrow" else ("broad" if scope == "broad" else None)
        )
        concept_set = export_concept_set(artifact, name=name, version=version, scope=chosen_scope)
    except (BioSemAlignError, ValueError) as exc:
        typer.secho(str(exc), fg=typer.colors.RED, err=True)
        raise typer.Exit(code=2) from exc

    with atomic_text_writer(
        output, dir_mode=settings.output_dir_mode, file_mode=settings.output_file_mode
    ) as handle:
        handle.write(concept_set.model_dump_json(indent=2) + "\n")
    typer.echo(
        f"exported {concept_set.concept_set_id} ({len(concept_set.members)} member(s)) to {output}"
    )


@phenotype_app.command("verify")
def phenotype_verify(
    input_path: Annotated[
        Path, typer.Option("--input", "-i", help="ConceptSetArtifact or ConceptSet JSON/JSONL.")
    ],
    profile: Annotated[
        str | None,
        typer.Option("--profile", "-p", help="Also check against the profile that produced it."),
    ] = None,
) -> None:
    """Verify a ConceptSetArtifact or exported ConceptSet JSON/JSONL file."""
    from biosemalign.profiles.loader import load_profile
    from biosemalign.verification import verify_artifact

    task_profile = load_profile(profile) if profile is not None else None
    raw_text = input_path.read_text(encoding="utf-8")
    payloads: list[dict[str, Any]]
    stripped = raw_text.lstrip()
    if stripped.startswith("{"):
        try:
            loaded = json.loads(raw_text)
        except json.JSONDecodeError:
            payloads = [json.loads(line) for line in raw_text.splitlines() if line.strip()]
        else:
            payloads = [loaded]
    else:
        payloads = [json.loads(line) for line in raw_text.splitlines() if line.strip()]

    verified = 0
    invalid = []
    for idx, payload in enumerate(payloads, start=1):
        res = verify_artifact(payload, profile=task_profile)
        if res.valid:
            verified += 1
        else:
            invalid.append((idx, res))
    typer.echo(f"verified: {verified}")
    typer.echo(f"invalid: {len(invalid)}")
    for idx, res in invalid:
        typer.secho(f"  item {idx} {res.artifact_id or '<no id>'}", fg=typer.colors.RED)
        for error in res.errors:
            typer.echo(f"    - {error}")
    if invalid:
        raise typer.Exit(code=1)


# -- gold sets and concept-set evaluation ------------------------------------

gold_app = typer.Typer(
    help="Build gold concept sets for evaluating phenotype sets.", no_args_is_help=True
)
app.add_typer(gold_app, name="gold")


def _write_json(path: Path, payload: str) -> None:
    settings = get_settings()
    with atomic_text_writer(
        path, dir_mode=settings.output_dir_mode, file_mode=settings.output_file_mode
    ) as handle:
        handle.write(payload + "\n")


@gold_app.command("import")
def gold_import(
    tool: Annotated[str, typer.Argument(help="Gold-set tool, e.g. 'meddra_smq'.")],
    source: Annotated[Path, typer.Option("--source", help="Release folder or archive to read.")],
    output: Annotated[Path, typer.Option("--output", "-o", help="GoldConceptSet JSON to write.")],
    opt: OptOption = None,
) -> None:
    """Build a gold set from a terminology's standard query (e.g. a MedDRA SMQ)."""
    options = _parse_options(opt)
    builder = _tool(f"gold_{tool}")
    try:
        gold = builder(source, output=output, **options)
    except (BioSemAlignError, TypeError) as exc:
        typer.secho(str(exc), fg=typer.colors.RED, err=True)
        raise typer.Exit(code=2) from exc
    typer.echo(f"wrote gold set {gold.gold_set_id} with {len(gold.members)} member(s) to {output}")
    if gold.notes:
        typer.echo(f"  {gold.notes}")


@gold_app.command("from-sheet")
def gold_from_sheet_command(
    sheet: Annotated[Path, typer.Argument(help="Filled rater or adjudication sheet (CSV).")],
    gold_set_id: Annotated[str, typer.Option("--id", help="Identifier of the gold set.")],
    name: Annotated[str, typer.Option("--name", help="The clinical idea the set represents.")],
    terminology: Annotated[str, typer.Option("--terminology", help="Vocabulary of the codes.")],
    output: Annotated[Path, typer.Option("--output", "-o", help="GoldConceptSet JSON to write.")],
    source: Annotated[
        str, typer.Option("--source", help="rater, adjudicated or clinician.")
    ] = "rater",
    release: Annotated[str | None, typer.Option("--release", help="Terminology release.")] = None,
) -> None:
    """Turn a filled rater sheet into a gold set; excluded items are left out."""
    from biosemalign.evaluation.pool import gold_from_sheet, read_sheet

    try:
        gold = gold_from_sheet(
            read_sheet(sheet),
            gold_set_id=gold_set_id,
            name=name,
            terminology=terminology,
            source=source,
            terminology_release=release,
        )
    except (OSError, ValueError) as exc:
        typer.secho(f"cannot read the sheet: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=2) from exc
    _write_json(output, gold.model_dump_json(indent=2))
    typer.echo(f"wrote gold set {gold_set_id} with {len(gold.members)} member(s) to {output}")


def _score_line(name: str, scores: Any) -> str:
    def fmt(value: float | None) -> str:
        return "n/a" if value is None else f"{value:.3f}"

    return (
        f"{name}: P={fmt(scores.precision)} R={fmt(scores.recall)} F1={fmt(scores.f1)} "
        f"(tp={scores.tp} fp={scores.fp} fn={scores.fn})"
    )


@app.command("evaluate-set")
def evaluate_set(
    gold_path: Annotated[Path, typer.Option("--gold", help="GoldConceptSet JSON.")],
    artifact_path: Annotated[
        Path,
        typer.Option("--artifact", "-a", help="ConceptSetArtifact or exported ConceptSet JSON."),
    ],
    stage: Annotated[
        str, typer.Option(help="What to score: expansion (the pool), proposal, or approved.")
    ] = "proposal",
    bundle: Annotated[
        bool,
        typer.Option(
            "--bundle/--no-bundle",
            help="List codes absent from the configured lexicon bundle (BIOSEMALIGN_LEXICON_PATH).",
        ),
    ] = False,
    output: Annotated[
        Path | None, typer.Option("--output", "-o", help="Evaluation report JSON.")
    ] = None,
) -> None:
    """Score a proposed or approved concept set against a gold set."""
    from biosemalign.evaluation.set_metrics import evaluate_concept_set
    from biosemalign.knowledge.lexicon.licensing import require_license_environment
    from biosemalign.knowledge.providers.lexicon import LexiconStore
    from biosemalign.schemas.evaluation import GoldConceptSet
    from biosemalign.schemas.phenotyping import ConceptSet, ConceptSetArtifact

    if stage not in {"expansion", "proposal", "approved"}:
        typer.secho(f"unknown stage {stage!r}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=2)
    settings = get_settings()
    store = None
    try:
        gold = GoldConceptSet.model_validate_json(gold_path.read_text(encoding="utf-8"))
        payload = json.loads(artifact_path.read_text(encoding="utf-8"))
        artifact: Any = (
            ConceptSet.model_validate(payload)
            if "concept_set_id" in payload
            else ConceptSetArtifact.model_validate(payload)
        )
        if bundle:
            if settings.lexicon_path is None:
                raise ValueError("--bundle needs BIOSEMALIGN_LEXICON_PATH")
            store = LexiconStore(settings.lexicon_path, expected_sha256=settings.lexicon_sha256)
            require_license_environment(store.manifest, settings)
        report = evaluate_concept_set(gold, artifact, stage=stage, store=store)  # type: ignore[arg-type]
    except (OSError, ValueError, BioSemAlignError) as exc:
        typer.secho(f"cannot evaluate: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=2) from exc
    finally:
        if store is not None:
            store.close()
    typer.echo(f"gold {report.gold_set_id} vs {report.artifact_id} ({report.stage})")
    typer.echo("  " + _score_line("narrow", report.narrow))
    typer.echo("  " + _score_line("broad", report.broad))
    if report.stratum_macro_f1 is not None:
        typer.echo(f"  stratum macro-F1: {report.stratum_macro_f1:.3f}")
    typer.echo(f"  pool size: {report.pool_size}")
    if report.cumulative_recall:
        typer.echo("  cumulative recall:")
        for step in report.cumulative_recall:
            recall = "n/a" if step.recall is None else f"{step.recall:.3f}"
            typer.echo(f"    {step.channel}: {recall} (+{step.members})")
    if report.gold_not_in_bundle is not None:
        typer.echo(f"  gold members not in the bundle: {len(report.gold_not_in_bundle)}")
        typer.echo(
            f"  proposed members not in the bundle: {len(report.predicted_not_in_bundle or [])}"
        )
    if output is not None:
        _write_json(output, report.model_dump_json(indent=2))


@app.command("evaluate-agreement")
def evaluate_agreement(
    first: Annotated[Path, typer.Argument(help="First rater's filled sheet (CSV).")],
    second: Annotated[Path, typer.Argument(help="Second rater's filled sheet (CSV).")],
    output: Annotated[
        Path | None, typer.Option("--output", "-o", help="Agreement report JSON.")
    ] = None,
) -> None:
    """Cohen's kappa between two raters, three-class (narrow/broad/exclude) and binary."""
    from biosemalign.evaluation.agreement import binary_kappa, cohen_kappa
    from biosemalign.evaluation.pool import paired_labels, read_sheet

    try:
        left, right = paired_labels(read_sheet(first), read_sheet(second))
    except (OSError, ValueError) as exc:
        typer.secho(f"cannot compare the sheets: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=2) from exc
    three, binary = cohen_kappa(left, right), binary_kappa(left, right)

    def fmt(value: float | None) -> str:
        return "undefined (one category only)" if value is None else f"{value:.3f}"

    typer.echo(f"items: {three.n}")
    typer.echo(f"three-class kappa: {fmt(three.kappa)} (observed {three.observed:.3f})")
    typer.echo(f"binary kappa: {fmt(binary.kappa)} (observed {binary.observed:.3f})")
    if output is not None:
        _write_json(
            output,
            json.dumps(
                {
                    "three_class": three.model_dump(mode="json"),
                    "binary": binary.model_dump(mode="json"),
                },
                indent=2,
            ),
        )


# -- helpers ---------------------------------------------------------------


def _pipeline(profile: str, mode: ResourceMode | None, cache_dir: Path | None) -> BioSemAlign:
    try:
        return BioSemAlign.from_profile(
            profile, mode=mode, cache_dir=str(cache_dir) if cache_dir else None
        )
    except BioSemAlignError as exc:
        typer.secho(str(exc), fg=typer.colors.RED, err=True)
        raise typer.Exit(code=2) from exc


def _parse_context(pairs: list[str] | None) -> dict[str, str]:
    context: dict[str, str] = {}
    for pair in pairs or []:
        key, separator, value = pair.partition("=")
        if not separator:
            typer.secho(f"context must be key=value, got {pair!r}", fg=typer.colors.RED, err=True)
            raise typer.Exit(code=2)
        context[key.strip()] = value.strip()
    return context


def _read_rows(path: Path) -> Iterator[dict[str, Any] | BatchInputError]:
    if path.suffix.lower() in {".jsonl", ".ndjson"}:
        with path.open(encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, start=1):
                if not line.strip():
                    continue
                try:
                    payload = json.loads(line)
                except json.JSONDecodeError as exc:
                    yield BatchInputError(
                        error_code="JSONDecodeError",
                        error_message=f"invalid JSON at source line {line_number}: {exc.msg}",
                    )
                    continue
                yield payload
        return
    if path.suffix.lower() == ".parquet":
        import pyarrow.parquet as pq

        parquet = pq.ParquetFile(path)
        for batch in parquet.iter_batches(batch_size=10_000):
            yield from batch.to_pylist()
        return
    with path.open(encoding="utf-8-sig", newline="") as handle:
        yield from csv.DictReader(handle)


def _validate_input_schema(path: Path, required_columns: list[str]) -> None:
    """Fail before output creation when a table's configured columns are absent."""
    duplicates = sorted(
        {column for column in required_columns if required_columns.count(column) > 1}
    )
    if duplicates:
        raise typer.BadParameter(
            "value, identifier, and context columns must be distinct; repeated: "
            + ", ".join(repr(column) for column in duplicates)
        )

    suffix = path.suffix.casefold()
    available: list[str] | None = None
    if suffix in {".jsonl", ".ndjson"}:
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                try:
                    payload = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if isinstance(payload, dict):
                    available = list(payload)
                    break
    elif suffix == ".parquet":
        import pyarrow.parquet as pq

        available = list(pq.ParquetFile(path).schema_arrow.names)
    else:
        with path.open(encoding="utf-8-sig", newline="") as handle:
            reader = csv.reader(handle)
            available = next(reader, [])
        if len(available) != len(set(available)):
            raise typer.BadParameter("input CSV contains duplicate column names")

    if available is None:
        return
    missing = [column for column in required_columns if column not in available]
    if missing:
        raise typer.BadParameter(
            "configured input column(s) are absent: "
            + ", ".join(repr(column) for column in missing)
        )


def _require_unchanged_input(path: Path, *, expected_sha256: str) -> None:
    try:
        actual = file_sha256(path)
    except OSError as exc:
        raise typer.BadParameter(
            "input became unavailable during batch processing; partial output was retained"
        ) from exc
    if actual != expected_sha256:
        raise typer.BadParameter(
            "input content changed during batch processing; partial output was retained"
        )


def _write_checkpoint(
    path: Path,
    payload: dict[str, Any],
    *,
    dir_mode: int = 0o700,
    file_mode: int = 0o600,
) -> None:
    with atomic_text_writer(path, dir_mode=dir_mode, file_mode=file_mode) as handle:
        handle.write(json.dumps(payload, indent=2, sort_keys=True) + "\n")


def _load_checkpoint(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise typer.BadParameter(f"cannot resume: {path} does not exist")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise typer.BadParameter(f"cannot resume: invalid checkpoint {path}: {exc}") from exc
    if not isinstance(payload, dict) or payload.get("checkpoint_version") != "2.0.0":
        raise typer.BadParameter(f"cannot resume: unsupported checkpoint {path}")
    return payload


def _scan_partial(
    path: Path,
) -> tuple[
    int,
    dict[str, int],
    dict[str, int],
    str | None,
    list[ResourceProvenance],
]:
    processed_rows = 0
    counts: dict[str, int] = {}
    routing: dict[str, int] = {}
    run_ids: set[str] = set()
    resources: list[ResourceProvenance] = []
    if not path.is_file():
        return processed_rows, counts, routing, None, resources

    expected_row = 1
    for record in _read_partial_records(path):
        if record.row_number != expected_row:
            raise typer.BadParameter(
                "cannot resume: partial output row sequence is not contiguous; "
                f"expected {expected_row}, found {record.row_number}"
            )
        processed_rows = record.row_number
        expected_row += 1
        counts[record.status] = counts.get(record.status, 0) + 1
        if record.resource_provenance:
            next_resources = [
                resource.model_copy(deep=True) for resource in record.resource_provenance
            ]
            _validate_resource_progress(resources, next_resources, row_number=record.row_number)
            resources = next_resources
        if record.artifact is not None:
            run_ids.add(record.artifact.run_id)
            route = record.artifact.decision.routing_status.value
            routing[route] = routing.get(route, 0) + 1
    if len(run_ids) > 1:
        raise typer.BadParameter(f"cannot resume: partial output contains run IDs {run_ids}")
    return processed_rows, counts, routing, next(iter(run_ids), None), resources


def _validate_resource_progress(
    previous: list[ResourceProvenance],
    current: list[ResourceProvenance],
    *,
    row_number: int,
) -> None:
    before = {
        (resource.resource_name.casefold(), resource.provider_name.casefold()): resource
        for resource in previous
    }
    after = {
        (resource.resource_name.casefold(), resource.provider_name.casefold()): resource
        for resource in current
    }
    if before.keys() - after.keys():
        raise typer.BadParameter(
            f"cannot resume: resource provenance disappears at row {row_number}"
        )
    for identity, earlier in before.items():
        later = after[identity]
        if (
            earlier.provider_version != later.provider_version
            or earlier.terminology_release != later.terminology_release
            or earlier.api_version != later.api_version
            or earlier.mode is not later.mode
        ):
            raise typer.BadParameter(
                f"cannot resume: resource identity changes at row {row_number}"
            )
        if later.cache_hits < earlier.cache_hits or later.network_calls < earlier.network_calls:
            raise typer.BadParameter(
                f"cannot resume: resource counters decrease at row {row_number}"
            )


def _read_partial_records(path: Path) -> Iterator[BatchAlignmentRecord]:
    try:
        yield from read_models(path, BatchAlignmentRecord)
    except (OSError, ValueError) as exc:
        raise typer.BadParameter(
            "cannot resume: partial output is corrupt or violates the batch contract"
        ) from exc


def _checkpoint_resources(
    state: dict[str, Any], *, fallback: list[ResourceProvenance]
) -> list[ResourceProvenance]:
    raw = state.get("resource_provenance")
    if raw is None:
        return fallback
    if not isinstance(raw, list):
        raise typer.BadParameter("cannot resume: checkpoint resource provenance is invalid")
    try:
        return [ResourceProvenance.model_validate(item) for item in raw]
    except ValueError as exc:
        raise typer.BadParameter(
            f"cannot resume: checkpoint resource provenance is invalid: {exc}"
        ) from exc


def _merged_resource_payload(
    prior: list[ResourceProvenance], current: list[ResourceProvenance]
) -> list[dict[str, Any]]:
    try:
        merged = merge_resource_provenance(prior, current)
    except ValueError as exc:
        raise typer.BadParameter(f"cannot continue mixed-resource run: {exc}") from exc
    return [resource.model_dump(mode="json") for resource in merged]


def _fsync_directory(path: Path) -> None:
    flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0)
    try:
        descriptor = os.open(path, flags)
    except OSError:  # pragma: no cover - unsupported on some filesystems
        return
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _crosswalk_rows(path: Path) -> Iterator[dict[str, Any]]:
    for record in read_models(path, BatchAlignmentRecord):
        if record.status == "success" and record.artifact is not None:
            yield decision_to_row(record.artifact.decision)


def _read_prediction_decisions(
    path: Path,
) -> Iterator[AlignmentDecision | EvaluationPrediction]:
    """Read legacy decisions while retaining context from complete artifacts."""
    for payload in read_jsonl(path):
        if "status" in payload and "row_number" in payload:
            record = BatchAlignmentRecord.model_validate(payload)
            if record.status == "success" and record.artifact is not None:
                yield EvaluationPrediction.from_artifact(record.artifact)
            continue
        if "artifact_id" in payload and "sau" in payload:
            yield EvaluationPrediction.from_artifact(AlignmentArtifact.model_validate(payload))
            continue
        yield AlignmentDecision.model_validate(payload)


def _print_summary(decisions: list[AlignmentDecision]) -> None:
    routing: dict[str, int] = {}
    for decision in decisions:
        routing[decision.routing_status.value] = routing.get(decision.routing_status.value, 0) + 1
    typer.echo("  routing: " + ", ".join(f"{k}={v}" for k, v in sorted(routing.items())))


def _print_batch_summary(counts: dict[str, int], routing: dict[str, int]) -> None:
    typer.echo("  outcomes: " + ", ".join(f"{k}={v}" for k, v in sorted(counts.items())))
    if routing:
        typer.echo("  routing: " + ", ".join(f"{k}={v}" for k, v in sorted(routing.items())))


def main() -> None:  # pragma: no cover - console-script entry point
    try:
        app()
    except BioSemAlignError as exc:
        typer.secho(str(exc), fg=typer.colors.RED, err=True)
        sys.exit(2)


if __name__ == "__main__":  # pragma: no cover
    main()
