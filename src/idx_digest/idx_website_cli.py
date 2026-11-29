from __future__ import annotations

import json
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Callable
from zoneinfo import ZoneInfo

import typer
from dateutil.parser import isoparse

from .ai_provider import AIProviderRuntime, resolve_ai_provider
from .config import Settings
from .daily_guardrails import DailyPolicy, DailyPolicyError
from .durable_checkpoint import SelectiveMemoryCheckpointStore
from .idx_polite_http import CURRENT_IDX_BASE_URL, PoliteFetchClient
from .recovery_live_pipeline import LiveRecoveryPipeline
from .recovery_runner import RecoveryCaps, RecoveryRunner, SnapshotRecoveryStore, load_manifest, load_snapshot
from .recovery_write_adapter import SynapseRecoveryWriteStore
from .source_ingestion import SourceIngestionRunner
from .source_state_client import SourceStateSynapseClient, checkpoint_from_payload
from .sources.idx_website import (
    IDX_WEBSITE_EXTERNAL_ID_PREFIX,
    IDX_WEBSITE_SOURCE_ID,
    FileCheckpointStore,
    IdxWebsiteCheckpoint,
    IdxWebsiteSource,
)
from .synapse_cli import (
    _build_manual_import_report,
    _manual_import_issues,
    _tighten_e2e_settings,
    _validate_explicit_timestamp,
)
from .timeutils import parse_boundary

app = typer.Typer(
    add_completion=False,
    help="Run the guarded HTTP-only IDX website collector through the Synapse ingestion pipeline.",
)

COLLECT_MAX_WINDOW = timedelta(hours=48)
DAILY_FALLBACK_LOOKBACK = timedelta(hours=30)


@app.callback()
def main() -> None:
    """Guarded IDX website collection commands."""


def _source_state_client(settings: Settings, counter=None) -> SourceStateSynapseClient:
    return SourceStateSynapseClient(
        settings,
        source_id=IDX_WEBSITE_SOURCE_ID,
        source_request_counter=counter,
    )


def _daily_window(
    settings: Settings,
    checkpoint: IdxWebsiteCheckpoint,
    *,
    now: datetime | None = None,
) -> tuple[datetime, datetime]:
    timezone = ZoneInfo(settings.app_timezone)
    end_at = (now or datetime.now(timezone)).astimezone(timezone)
    floor = end_at - COLLECT_MAX_WINDOW
    start_at = end_at - DAILY_FALLBACK_LOOKBACK

    if checkpoint.latest_announced_at:
        latest = isoparse(checkpoint.latest_announced_at)
        if latest.tzinfo is None or latest.utcoffset() is None:
            latest = latest.replace(tzinfo=timezone)
        latest = latest.astimezone(timezone)
        if latest > end_at + timedelta(minutes=5):
            raise ValueError("durable IDX checkpoint is ahead of the current time")
        checkpoint_start = latest - timedelta(days=settings.idx_incremental_overlap_days)
        start_at = min(start_at, checkpoint_start)

    if start_at < floor:
        start_at = floor
    if start_at >= end_at:
        raise ValueError("daily IDX collection window is empty")
    return start_at, end_at


def _collector_runtime_settings(settings: Settings, *, run_mode: str) -> Settings:
    runtime_base = settings if run_mode == "DAILY" else _tighten_e2e_settings(settings)
    return runtime_base.model_copy(
        update={
            "idx_transport": "http",
            "synapse_daily_transport": "http",
            "synapse_daily_request_delay_seconds": max(10.0, settings.synapse_daily_request_delay_seconds),
            "synapse_daily_request_jitter_seconds": max(2.0, settings.synapse_daily_request_jitter_seconds),
            "synapse_daily_allow_historical_backfill": False,
            "synapse_daily_allow_ticker_fanout": False,
        }
    )


@app.command()
def health() -> None:
    """Read collector health/checkpoint from Synapse without contacting IDX or AI."""
    settings = Settings()
    if not settings.synapse_internal_base_url.strip():
        raise typer.BadParameter("SYNAPSE_INTERNAL_BASE_URL is required")
    if not settings.synapse_ingestion_secret.get_secret_value().strip():
        raise typer.BadParameter("SYNAPSE_INGESTION_SECRET is required")

    try:
        with _source_state_client(settings) as state_client:
            state = state_client.get_source_state()
    except Exception as exc:
        typer.echo(json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False, indent=2))
        raise typer.Exit(code=1) from exc

    latest = state.get("latestAttempt")
    latest_status = latest.get("status") if isinstance(latest, dict) else None
    metadata = latest.get("metadata") if isinstance(latest, dict) else None
    source_state = metadata.get("sourceState") if isinstance(metadata, dict) else None
    processing_ok = source_state.get("processingOk") if isinstance(source_state, dict) else None
    checkpoint = state.get("checkpoint")
    healthy = latest_status not in {"FAILED", "BLOCKED"} and processing_ok is not False and checkpoint is not None
    typer.echo(
        json.dumps(
            {
                "ok": True,
                "healthy": healthy,
                "sourceId": IDX_WEBSITE_SOURCE_ID,
                "latestAttempt": latest,
                "checkpoint": checkpoint,
                "idxNetworkAccess": False,
                "aiNetworkAccess": False,
                "scheduleEnabled": settings.synapse_daily_enabled,
            },
            ensure_ascii=False,
            indent=2,
        )
    )


@app.command("recover-pending")
def recover_pending(
    manifest: Path = typer.Option(..., "--manifest", help="Immutable per-disclosure RETRY manifest JSON."),
    snapshot: Path | None = typer.Option(None, "--snapshot", help="Read-only current-state snapshot JSON for dry-runs."),
    execute_live: bool = typer.Option(
        False,
        "--execute-live",
        help="Explicitly enable bounded live execution through the authenticated Synapse writer.",
    ),
    dry_run: bool = typer.Option(
        False,
        "--dry-run",
        help="Required Phase 2B-1 gate: preflight and budget planning only; no network or writes.",
    ),
    max_records: int | None = typer.Option(None, "--max-records", min=1, max=100),
    max_source_requests: int | None = typer.Option(None, "--max-source-requests", min=0, max=100),
    max_attachments: int | None = typer.Option(None, "--max-attachments", min=0, max=100),
    max_ai_documents: int | None = typer.Option(None, "--max-ai-documents", min=0, max=100),
    audit_phase: str | None = typer.Option(
        None,
        "--audit-phase",
        help="Approved recovery phase recorded in live RETRY run metadata.",
    ),
) -> None:
    """Plan or explicitly execute allowlisted pending IDs.

    The default remains the offline, read-only snapshot path.  Live execution
    requires the explicit ``--execute-live`` gate and performs a fresh
    authenticated per-ID preflight before opening a RETRY run.
    """
    if execute_live and dry_run:
        raise typer.BadParameter("--dry-run cannot be combined with --execute-live")
    if not execute_live and not dry_run:
        raise typer.BadParameter("--dry-run is required unless --execute-live is explicitly supplied")
    try:
        loaded_manifest = load_manifest(manifest.expanduser().resolve())
        defaults = RecoveryCaps()
        if execute_live and any(
            value is None
            for value in (max_records, max_source_requests, max_attachments, max_ai_documents)
        ):
            raise ValueError(
                "--execute-live requires explicit --max-records, --max-source-requests, "
                "--max-attachments, and --max-ai-documents caps"
            )
        if execute_live and not (audit_phase or "").strip():
            raise ValueError("--execute-live requires an explicit --audit-phase")
        caps = RecoveryCaps(
            max_records=defaults.max_records if max_records is None else max_records,
            max_source_requests=defaults.max_source_requests
            if max_source_requests is None
            else max_source_requests,
            max_attachments=defaults.max_attachments if max_attachments is None else max_attachments,
            max_ai_documents=defaults.max_ai_documents if max_ai_documents is None else max_ai_documents,
        )
        if execute_live:
            if snapshot is not None:
                raise ValueError("--snapshot is not used with --execute-live; live preflight is authoritative")
            if max_records is not None and max_records > 4:
                raise ValueError("live recovery permits at most 4 records")
            settings = Settings()
            if not settings.synapse_internal_base_url.strip():
                raise ValueError("SYNAPSE_INTERNAL_BASE_URL is required for --execute-live")
            if not settings.synapse_ingestion_secret.get_secret_value().strip():
                raise ValueError("SYNAPSE_INGESTION_SECRET is required for --execute-live")
            with LiveRecoveryPipeline(
                settings,
                max_source_requests=max_source_requests,
                max_download_bytes=settings.synapse_daily_max_download_bytes,
            ) as pipeline, SynapseRecoveryWriteStore(
                settings,
                loaded_manifest,
                caps=caps,
                audit_phase=audit_phase or "",
            ) as store:
                report = RecoveryRunner(
                    store,
                    hooks=pipeline.hooks(),
                    caps=caps,
                ).run(loaded_manifest, dry_run=False)
        else:
            if snapshot is None:
                raise ValueError("--snapshot is required for the read-only dry-run")
            loaded_snapshot = load_snapshot(snapshot.expanduser().resolve())
            report = RecoveryRunner(
                SnapshotRecoveryStore(loaded_snapshot),
                caps=caps,
            ).run(loaded_manifest, dry_run=True)
    except (OSError, ValueError) as exc:
        raise typer.BadParameter(str(exc)) from exc
    except BaseException as exc:
        # RecoveryRunner re-raises process-level interruptions so the original
        # signal/exception remains visible.  Emit its attached safe report
        # first, preserving the run id and partial metrics for reconciliation.
        diagnostic_report = getattr(exc, "recovery_report", None)
        if diagnostic_report is not None:
            typer.echo(diagnostic_report.model_dump_json(by_alias=True, indent=2))
        raise

    typer.echo(report.model_dump_json(by_alias=True, indent=2))
    if not report.ok:
        raise typer.Exit(code=1)


def _run_collection(
    *,
    settings: Settings,
    start_at: datetime,
    end_at: datetime,
    checkpoint: Path | None,
    run_mode: str,
    schedule_enabled: bool,
    rules_only: bool = False,
    relevance: Callable[[str], dict[str, bool]] | None = None,
) -> None:
    issues = _manual_import_issues(settings, require_ai=not rules_only)
    if issues:
        raise typer.BadParameter("; ".join(issues))

    runtime_settings = _collector_runtime_settings(settings, run_mode=run_mode)
    if rules_only:
        # Rules-only runs never construct an AI provider, so AI credentials are
        # not required. Keep the resolved settings but skip AI validation.
        provider_runtime = AIProviderRuntime(
            backend=runtime_settings.ai_provider.strip().lower() or "none",
            provider="rule-based",
            model="idx-rules-v1",
            settings=runtime_settings,
            summarizer_factory=None,  # type: ignore[arg-type]
        )
    else:
        provider_runtime = resolve_ai_provider(runtime_settings)

    checkpoint_backend = "local" if checkpoint is not None else "synapse"
    checkpoint_path: Path | None = None
    checkpoint_eligible_external_ids: set[str] = set()
    if checkpoint is not None:
        checkpoint_path = checkpoint.expanduser().resolve()
        checkpoint_store = FileCheckpointStore(checkpoint_path)
    else:
        remote_state: dict[str, Any] | None = None
        last_restore_error: Exception | None = None
        # A web redeploy makes the internal source-state endpoint briefly
        # unavailable (observed 503 during the 2026-11-19/20 cron window). The
        # scheduled cron cannot move, so retry here instead of failing the run.
        for attempt in range(1, 4):
            try:
                with _source_state_client(provider_runtime.settings) as state_client:
                    remote_state = state_client.get_source_state()
                break
            except Exception as exc:
                last_restore_error = exc
                if attempt < 3:
                    print(
                        f"[IDX] source-state read failed (attempt {attempt}/3), retrying in 30s: {exc}",
                        file=sys.stderr,
                    )
                    time.sleep(30)
        if remote_state is None:
            assert last_restore_error is not None
            typer.echo(
                json.dumps(
                    {
                        "ok": False,
                        "errorType": type(last_restore_error).__name__,
                        "error": f"could not restore durable IDX checkpoint: {last_restore_error}",
                        "checkpointBackend": "synapse",
                        "checkpointCommitted": False,
                        "checkpointProgressPreserved": False,
                        "scheduleEnabled": schedule_enabled,
                        "sourceNetworkAccess": False,
                    },
                    ensure_ascii=False,
                    indent=2,
                )
            )
            raise typer.Exit(code=1) from last_restore_error
        checkpoint_store = SelectiveMemoryCheckpointStore(
            checkpoint_from_payload(remote_state.get("checkpoint")),
            eligible_external_ids=checkpoint_eligible_external_ids,
        )

    staging_dir = (settings.data_dir / "idx-website-cache").expanduser().resolve()
    idx_client = PoliteFetchClient(
        base_url=CURRENT_IDX_BASE_URL,
        user_agent=settings.idx_user_agent,
        request_delay_seconds=runtime_settings.synapse_daily_request_delay_seconds,
        request_jitter_seconds=runtime_settings.synapse_daily_request_jitter_seconds,
        max_retries=2,
        max_requests=runtime_settings.synapse_daily_max_source_requests,
        max_download_bytes_total=runtime_settings.synapse_daily_max_download_bytes,
        max_run_seconds=runtime_settings.synapse_daily_max_run_seconds,
    )
    source = IdxWebsiteSource(
        idx_client,
        checkpoint_store=checkpoint_store,
        staging_dir=staging_dir,
        page_size=min(settings.idx_page_size, 100),
        max_pages=10,
        max_wide_page_size=settings.idx_wide_page_probe_max_size,
        timezone_name=settings.app_timezone,
        metadata_only=rules_only,
    )

    def client_factory(client_settings: Settings) -> SourceStateSynapseClient:
        client = _source_state_client(client_settings, counter=lambda: idx_client.request_count)
        client.checkpoint_eligible_external_ids = checkpoint_eligible_external_ids
        return client

    checkpoint_committed = False
    checkpoint_progress_preserved = False
    try:
        result = SourceIngestionRunner(
            provider_runtime.settings,
            source,
            client_factory=client_factory,
            summarizer_factory=None if rules_only else provider_runtime.summarizer_factory,
            run_mode=run_mode,
            allow_coverage_commit=False,
            require_external_id_prefix=IDX_WEBSITE_EXTERNAL_ID_PREFIX,
            rules_only=rules_only,
            relevance=relevance,
        ).run_window(start_at=start_at, end_at=end_at)

        if result.processing_ok:
            source.commit_checkpoint()
            if checkpoint_backend == "synapse":
                saved = checkpoint_store.saved
                if saved is None:
                    raise RuntimeError("IDX source did not produce a checkpoint after successful processing")
                with _source_state_client(provider_runtime.settings) as state_client:
                    state_client.commit_source_state(
                        run_id=result.run_id,
                        processing_ok=True,
                        source_transport="http-only",
                        source_complete=result.source_complete,
                        coverage_committed=result.coverage_committed,
                        checkpoint=saved,
                    )
            checkpoint_committed = True
        elif checkpoint_backend == "synapse":
            source.commit_checkpoint()
            saved = checkpoint_store.saved
            initial = checkpoint_store.initial
            progress_changed = saved is not None and saved != initial
            with _source_state_client(provider_runtime.settings) as state_client:
                state_client.commit_source_state(
                    run_id=result.run_id,
                    processing_ok=False,
                    source_transport="http-only",
                    source_complete=result.source_complete,
                    coverage_committed=False,
                    checkpoint=saved if progress_changed else None,
                    checkpoint_progress_preserved=progress_changed,
                )
            if progress_changed:
                checkpoint_committed = True
                checkpoint_progress_preserved = True
    except Exception as exc:
        typer.echo(
            json.dumps(
                {
                    "ok": False,
                    "errorType": type(exc).__name__,
                    "error": str(exc),
                    "coverageCommitted": False,
                    "coverageAuthoritative": False,
                    "checkpointBackend": checkpoint_backend,
                    "checkpointCommitted": False,
                    "checkpointProgressPreserved": False,
                    "scheduleEnabled": schedule_enabled,
                    "sourceNetworkAccess": idx_client.request_count > 0,
                    "sourceTransport": "http-only",
                    "sourceRequests": idx_client.request_count,
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        raise typer.Exit(code=1) from exc
    finally:
        idx_client.close()

    report = _build_manual_import_report(result)
    report["sourceNetworkAccess"] = True
    report["sourceTransport"] = "http-only"
    report["sourceRequests"] = idx_client.request_count
    report["checkpointBackend"] = checkpoint_backend
    report["checkpointCommitted"] = checkpoint_committed
    report["checkpointProgressPreserved"] = checkpoint_progress_preserved
    report["checkpointPath"] = str(checkpoint_path) if checkpoint_path is not None else None
    report["scheduleEnabled"] = schedule_enabled
    typer.echo(json.dumps(report, ensure_ascii=False, indent=2))
    if not report["ok"]:
        raise typer.Exit(code=1)


@app.command()
def collect(
    start: str = typer.Option(..., "--start", help="Explicit ISO timestamp, including timezone."),
    end: str = typer.Option(..., "--end", help="Explicit ISO timestamp, including timezone."),
    checkpoint: Path | None = typer.Option(
        None,
        "--checkpoint",
        help="Optional local checkpoint path. Omit it to use durable Synapse source state.",
    ),
    enable_source: bool = typer.Option(
        False,
        "--enable-source",
        help="Required explicit switch for this network source. Does not enable a scheduler.",
    ),
    confirm_publish: bool = typer.Option(
        False,
        "--confirm-publish",
        help="Required acknowledgement that the run may contact IDX, call AI, and write to Synapse.",
    ),
    rules_only: bool = typer.Option(
        False,
        "--rules-only",
        help="Metadata-only collection: keep the official PDF URL, never download attachments or call AI.",
    ),
    max_source_requests: int | None = typer.Option(
        None,
        "--max-source-requests",
        min=1,
        max=500,
        help="Cap IDX requests for this window. Defaults to SYNAPSE_DAILY_MAX_SOURCE_REQUESTS.",
    ),
) -> None:
    """Collect a bounded IDX window and persist checkpoint only after processing success."""
    if not enable_source:
        raise typer.BadParameter("--enable-source is required for IDX website collection")
    if not confirm_publish:
        raise typer.BadParameter("--confirm-publish is required for IDX website collection")

    _validate_explicit_timestamp(start, "--start")
    _validate_explicit_timestamp(end, "--end")
    settings = Settings()
    if max_source_requests is not None:
        settings = settings.model_copy(
            update={"synapse_daily_max_source_requests": max_source_requests}
        )
    try:
        start_at = parse_boundary(start, settings.app_timezone)
        end_at = parse_boundary(end, settings.app_timezone)
    except (TypeError, ValueError) as exc:
        raise typer.BadParameter(f"invalid IDX website collection window: {exc}") from exc

    if end_at <= start_at:
        raise typer.BadParameter("--end must be later than --start")
    if end_at - start_at > COLLECT_MAX_WINDOW:
        raise typer.BadParameter("IDX website collection window must be 48 hours or less")

    _run_collection(
        settings=settings,
        start_at=start_at,
        end_at=end_at,
        checkpoint=checkpoint,
        run_mode="MANUAL_BACKFILL",
        schedule_enabled=False,
        rules_only=rules_only,
    )


@app.command()
def daily(
    confirm_schedule: bool = typer.Option(
        False,
        "--confirm-schedule",
        help="Required acknowledgement for the scheduled production collector.",
    ),
    rules_only: bool = typer.Option(
        False,
        "--rules-only",
        help="Classify disclosures using title rules only, without downloading attachments or calling AI.",
    ),
    in_portfolio: str = typer.Option(
        "",
        "--in-portfolio",
        help="Comma-separated tickers in owner portfolio (gets HIGH materiality).",
    ),
    in_watchlist: str = typer.Option(
        "",
        "--in-watchlist",
        help="Comma-separated tickers in owner watchlist (gets MEDIUM materiality).",
    ),
) -> None:
    """Run one conservative scheduled collection window using durable Synapse state."""
    if not confirm_schedule:
        raise typer.BadParameter("--confirm-schedule is required for scheduled IDX collection")

    settings = Settings()
    if not settings.synapse_daily_enabled:
        raise typer.BadParameter("SYNAPSE_DAILY_ENABLED=true is required for scheduled IDX collection")

    try:
        DailyPolicy.from_settings(settings)
    except DailyPolicyError as exc:
        raise typer.BadParameter(str(exc)) from exc

    if not settings.synapse_internal_base_url.strip():
        raise typer.BadParameter("SYNAPSE_INTERNAL_BASE_URL is required")
    if not settings.synapse_ingestion_secret.get_secret_value().strip():
        raise typer.BadParameter("SYNAPSE_INGESTION_SECRET is required")

    try:
        with _source_state_client(settings) as state_client:
            state = state_client.get_source_state()
        durable_checkpoint = checkpoint_from_payload(state.get("checkpoint"))
        start_at, end_at = _daily_window(settings, durable_checkpoint)
    except Exception as exc:
        typer.echo(
            json.dumps(
                {
                    "ok": False,
                    "errorType": type(exc).__name__,
                    "error": f"could not prepare scheduled IDX window: {exc}",
                    "scheduleEnabled": True,
                    "sourceNetworkAccess": False,
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        raise typer.Exit(code=1) from exc

    # Build relevance lookup from Synapse holdings/watchlist, with the CLI
    # flags as override. Falls back to flag-only on any relevance-API failure
    # so a relevance outage never stops scheduled collection.
    portfolio_set = {t.strip().upper() for t in in_portfolio.split(",") if t.strip()}
    watchlist_set = {t.strip().upper() for t in in_watchlist.split(",") if t.strip()}
    synapse_relevance: dict[str, dict[str, bool]] = {}

    def relevance_lookup(ticker: str) -> dict[str, bool]:
        key = ticker.strip().upper()
        if key in portfolio_set or key in watchlist_set:
            return {
                "in_portfolio": key in portfolio_set,
                "in_watchlist": key in watchlist_set,
            }
        entry = synapse_relevance.get(key)
        if entry is None:
            # The relevance endpoint resolves the tickers it receives, so ask
            # for just the one we are classifying and remember the answer.
            try:
                with _source_state_client(settings) as state_client:
                    entry = state_client.resolve_relevance([key]).get(key)
            except Exception as exc:
                print(f"[IDX] relevance lookup failed for {key}: {exc}", file=sys.stderr)
                entry = None
            synapse_relevance[key] = entry or {"in_portfolio": False, "in_watchlist": False}
            entry = synapse_relevance[key]
        return {
            "in_portfolio": entry.get("in_portfolio", False),
            "in_watchlist": entry.get("in_watchlist", False),
        }

    _run_collection(
        settings=settings,
        start_at=start_at,
        end_at=end_at,
        checkpoint=None,
        run_mode="DAILY",
        schedule_enabled=True,
        rules_only=rules_only,
        relevance=relevance_lookup if rules_only else None,
    )
