from __future__ import annotations

import httpx
import pytest

from idx_digest.config import Settings
from idx_digest.source_state_client import SourceStateSynapseClient


def _settings(tmp_path) -> Settings:
    return Settings(
        _env_file=None,
        data_dir=tmp_path,
        synapse_internal_base_url="https://synapse.example",
        synapse_ingestion_secret="test-secret",
    )


def test_source_state_get_retries_transient_401_then_succeeds(tmp_path) -> None:
    statuses = [401, 401, 200]
    calls: list[int] = []
    sleeps: list[float] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(1)
        status = statuses[min(len(calls) - 1, len(statuses) - 1)]
        if status == 200:
            return httpx.Response(
                200,
                json={"sourceId": "idx-website", "latestAttempt": None, "checkpoint": None},
            )
        return httpx.Response(401, json={"code": "UNAUTHORIZED"})

    client = SourceStateSynapseClient(
        _settings(tmp_path),
        source_id="idx-website",
        transport=httpx.MockTransport(handler),
        sleep=sleeps.append,
    )
    try:
        state = client.get_source_state()
    finally:
        client.close()

    assert state["sourceId"] == "idx-website"
    assert len(calls) == 3
    assert sleeps == [5.0, 15.0]


def test_source_state_get_does_not_retry_fatal_404(tmp_path) -> None:
    calls: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(1)
        return httpx.Response(404, json={"code": "NOT_FOUND"})

    client = SourceStateSynapseClient(
        _settings(tmp_path),
        source_id="idx-website",
        transport=httpx.MockTransport(handler),
        sleep=lambda _seconds: pytest.fail("fatal 404 must not backoff"),
    )
    try:
        with pytest.raises(httpx.HTTPStatusError) as exc_info:
            client.get_source_state()
    finally:
        client.close()

    assert exc_info.value.response.status_code == 404
    assert len(calls) == 1


def test_source_state_get_gives_up_after_backoff_ladder(tmp_path) -> None:
    calls: list[int] = []
    sleeps: list[float] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(1)
        return httpx.Response(503, json={"code": "UNAVAILABLE"})

    client = SourceStateSynapseClient(
        _settings(tmp_path),
        source_id="idx-website",
        transport=httpx.MockTransport(handler),
        sleep=sleeps.append,
    )
    try:
        with pytest.raises(httpx.HTTPStatusError) as exc_info:
            client.get_source_state()
    finally:
        client.close()

    assert exc_info.value.response.status_code == 503
    assert len(calls) == 4
    assert sleeps == [5.0, 15.0, 45.0]
