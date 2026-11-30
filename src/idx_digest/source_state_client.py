from __future__ import annotations  # noqa: I001

import sys
import time
from collections.abc import Callable
from datetime import datetime, timedelta, timezone
from typing import Any
from urllib.parse import quote

import httpx

from .config import Settings
from .sources.idx_website import CHECKPOINT_SCHEMA, IdxWebsiteCheckpoint
from .synapse_client import SynapseClient
from .synapse_contract import (
    CommitAnalysisRequest,
    CommitAnalysisResponse,
    CreateRunRequest,
    CreateRunResponse,
    DisclosureUpsertRequest,
    DisclosureUpsertResponse,
    UpdateRunRequest,
    UpdateRunResponse,
)


# The production collector budget is 80 minutes while the GitHub job timeout is
# 90 minutes. Recover a still-RUNNING source row after the collector budget plus
# a small grace period, so a job killed by the outer workflow timeout cannot
# become invisible once the next run registers as latestAttempt.
STALE_SOURCE_RUN_AGE = timedelta(minutes=85)


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _parse_timestamp(value: object) -> datetime | None:
    if not isinstance(value, str) or not value.strip():
        return None
    candidate = value.strip().replace("Z", "+00:00")
    try:
        parsed = datetime.fromisoformat(candidate)
    except ValueError:
        return None
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        return None
    return parsed.astimezone(timezone.utc)


def checkpoint_from_payload(payload: object) -> IdxWebsiteCheckpoint:
    if payload is None:
        return IdxWebsiteCheckpoint()
    if not isinstance(payload, dict) or payload.get("schemaVersion") != CHECKPOINT_SCHEMA:
        raise ValueError("Synapse returned an invalid IDX website checkpoint schema")
    seen = payload.get("seenIds") or []
    latest = payload.get("latestAnnouncedAt")
    if not isinstance(seen, list) or len(seen) > 1000:
        raise ValueError("Synapse returned an invalid IDX website checkpoint seenIds")
    if any(not isinstance(item, str) or not item for item in seen):
        raise ValueError("Synapse returned an invalid IDX website checkpoint id")
    if latest is not None and not isinstance(latest, str):
        raise ValueError("Synapse returned an invalid latestAnnouncedAt")
    return IdxWebsiteCheckpoint(tuple(seen), latest)


def checkpoint_payload(checkpoint: IdxWebsiteCheckpoint) -> dict[str, object]:
    return {
        "schemaVersion": CHECKPOINT_SCHEMA,
        "seenIds": list(checkpoint.seen_ids[-1000:]),
        "latestAnnouncedAt": checkpoint.latest_announced_at,
        "committedAt": _now_iso(),
    }


# The production Synapse Worker can briefly reject internal calls during
# in-flight secret rotation or a Worker redeploy. Observed as sporadic 401 on
# 2026-11-29/30 (runs #236/#237) where the very next scheduled run succeeded.
# These statuses are worth one bounded retry ladder; every other 4xx is fatal.
_TRANSIENT_STATUS_CODES = frozenset({401, 403, 429, 500, 502, 503, 504})
_RETRY_BACKOFF_SECONDS = (5.0, 15.0, 45.0)


class SourceStateSynapseClient(SynapseClient):
    """Synapse client that tags source runs and persists source reliability state."""

    def __init__(
        self,
        settings: Settings,
        *,
        source_id: str,
        source_request_counter: Callable[[], int] | None = None,
        transport: httpx.BaseTransport | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        super().__init__(settings, transport=transport)
        self.source_id = source_id
        self.source_request_counter = source_request_counter
        self.checkpoint_eligible_external_ids: set[str] = set()
        self._external_id_by_disclosure_id: dict[str, str] = {}
        self._sleep = sleep

    def _request_without_model(
        self,
        method: str,
        path: str,
        payload: dict[str, object] | None = None,
    ) -> dict[str, Any]:
        last_transient: httpx.HTTPStatusError | httpx.TransportError | None = None
        for attempt, backoff in enumerate((*_RETRY_BACKOFF_SECONDS, 0.0)):
            try:
                response = self._client.request(method, path, json=payload)
                response.raise_for_status()
            except httpx.HTTPStatusError as exc:
                if exc.response.status_code not in _TRANSIENT_STATUS_CODES:
                    raise
                last_transient = exc
            except httpx.TransportError as exc:
                last_transient = exc
            else:
                data = response.json()
                if not isinstance(data, dict):
                    raise ValueError("Synapse source-state API returned a non-object response")
                return data
            if backoff:
                print(
                    f"[IDX] Synapse internal {method} {path} failed "
                    f"(transient, attempt {attempt + 1}/{len(_RETRY_BACKOFF_SECONDS) + 1}), "
                    f"retrying in {backoff:g}s: {last_transient}",
                    file=sys.stderr,
                )
                self._sleep(backoff)
        assert last_transient is not None
        raise last_transient

    def get_source_state(self) -> dict[str, Any]:
        source_id = quote(self.source_id, safe="")
        return self._request_without_model("GET", f"/api/internal/idx/source-state?sourceId={source_id}")

    def resolve_relevance(self, tickers: list[str]) -> dict[str, dict[str, bool]]:
        """Ask Synapse which tickers the owner holds or watches.

        Returns a mapping of ticker to ``{"in_portfolio": bool, "in_watchlist": bool}``.
        """
        normalized = sorted({ticker.strip().upper() for ticker in tickers if ticker.strip()})
        if not normalized:
            return {}
        payload = self._request_without_model(
            "POST",
            "/api/internal/idx/relevance",
            {"tickers": normalized},
        )
        items = payload.get("items")
        if not isinstance(items, list):
            raise ValueError("Synapse relevance API returned no items")
        resolved: dict[str, dict[str, bool]] = {}
        for item in items:
            if not isinstance(item, dict):
                continue
            ticker = item.get("ticker")
            if not isinstance(ticker, str):
                continue
            resolved[ticker.strip().upper()] = {
                "in_portfolio": bool(item.get("isPortfolio") or item.get("inPortfolio")),
                "in_watchlist": bool(item.get("isWatchlist") or item.get("inWatchlist")),
            }
        return resolved

    def _recover_stale_source_run(self) -> None:
        state = self.get_source_state()
        latest = state.get("latestAttempt")
        if not isinstance(latest, dict) or latest.get("status") != "RUNNING":
            return

        run_id = latest.get("id")
        started_at = _parse_timestamp(latest.get("started_at") or latest.get("startedAt"))
        if not isinstance(run_id, str) or not run_id or started_at is None:
            return
        if datetime.now(timezone.utc) - started_at <= STALE_SOURCE_RUN_AGE:
            return

        super().update_run(
            run_id,
            UpdateRunRequest(
                status="FAILED",
                completed_at=_now_iso(),
                error_code="STALE_RUN_RECOVERED",
                error_message=(
                    "Previous IDX source run exceeded the collector execution window and was "
                    "recovered by the next collector before a new run started."
                ),
            ),
        )

    def create_run(self, request: CreateRunRequest) -> CreateRunResponse:
        self._recover_stale_source_run()
        response = super().create_run(request)
        self._request_without_model(
            "POST",
            "/api/internal/idx/source-state/register",
            {"action": "REGISTER", "runId": response.run_id, "sourceId": self.source_id},
        )
        return response

    def upsert_disclosures(self, request: DisclosureUpsertRequest) -> DisclosureUpsertResponse:
        response = super().upsert_disclosures(request)
        for item in response.items:
            self._external_id_by_disclosure_id[item.disclosure_id] = item.idx_announcement_id
            if item.processing_status == "READY":
                self.checkpoint_eligible_external_ids.add(item.idx_announcement_id)
        return response

    def commit_analysis(
        self,
        disclosure_id: str,
        request: CommitAnalysisRequest,
        *,
        run_id: str | None = None,
    ) -> CommitAnalysisResponse:
        if run_id is None:
            # Preserve the small test/injection seam used by legacy callers;
            # production runners always provide the active run id.
            response = super().commit_analysis(disclosure_id, request)
        else:
            response = super().commit_analysis(disclosure_id, request, run_id=run_id)
        external_id = self._external_id_by_disclosure_id.get(disclosure_id)
        if external_id:
            self.checkpoint_eligible_external_ids.add(external_id)
        return response

    def update_run(self, run_id: str, request: UpdateRunRequest) -> UpdateRunResponse:
        if self.source_request_counter is not None and request.source_requests is not None:
            request = request.model_copy(update={"source_requests": max(0, int(self.source_request_counter()))})
        return super().update_run(run_id, request)

    def commit_source_state(
        self,
        *,
        run_id: str,
        processing_ok: bool,
        source_transport: str,
        source_complete: bool,
        coverage_committed: bool,
        checkpoint: IdxWebsiteCheckpoint | None,
        checkpoint_progress_preserved: bool = False,
    ) -> dict[str, Any]:
        if checkpoint_progress_preserved:
            if processing_ok:
                raise ValueError("partial checkpoint progress requires failed processing")
            if checkpoint is None:
                raise ValueError("partial checkpoint progress requires a checkpoint")
            if coverage_committed:
                raise ValueError("partial checkpoint progress cannot commit authoritative coverage")
        elif not processing_ok and checkpoint is not None:
            raise ValueError("failed processing may checkpoint only explicitly preserved completed progress")

        payload: dict[str, object] = {
            "action": "COMMIT",
            "runId": run_id,
            "sourceId": self.source_id,
            "processingOk": processing_ok,
            "sourceTransport": source_transport,
            "sourceComplete": source_complete,
            "coverageCommitted": coverage_committed,
            "checkpoint": checkpoint_payload(checkpoint) if checkpoint is not None else None,
            "checkpointProgressPreserved": checkpoint_progress_preserved,
        }
        try:
            return self._request_without_model("POST", "/api/internal/idx/source-state/commit", payload)
        except httpx.HTTPStatusError as exc:
            # The production Synapse Worker can briefly lag the engine deploy.
            # An older strict contract does not know checkpointProgressPreserved.
            # Fail closed by dropping only the partial checkpoint rather than
            # turning a successfully finalized PARTIAL run into another stale run.
            if not checkpoint_progress_preserved or exc.response.status_code != 400:
                raise
            legacy_payload: dict[str, object] = {
                "action": "COMMIT",
                "runId": run_id,
                "sourceId": self.source_id,
                "processingOk": False,
                "sourceTransport": source_transport,
                "sourceComplete": source_complete,
                "coverageCommitted": False,
                "checkpoint": None,
            }
            return self._request_without_model(
                "POST",
                "/api/internal/idx/source-state/commit",
                legacy_payload,
            )
