"""The CLI must forward the wide-page-probe cap to the website source.

The 2026-11-20 backfill incident: a 48h window with 1084 IDX rows fell into the
offset-pagination branch because ``IdxWebsiteSource`` was built without
``max_wide_page_size``, so it always used the constructor default (1000) instead
of the ``IDX_WIDE_PAGE_PROBE_MAX_SIZE`` setting (2000). That branch fails closed
with "metadata pagination is incomplete" and the checkpoint never commits.
"""

from __future__ import annotations

from datetime import datetime
from unittest.mock import patch
from zoneinfo import ZoneInfo

from typer.testing import CliRunner

from idx_digest.idx_website_cli import app

runner = CliRunner()
JAKARTA = ZoneInfo("Asia/Jakarta")


class _Observed(Exception):
    """Cut the CLI flow right after the source is constructed."""

    def __init__(self, max_wide_page_size: int) -> None:
        super().__init__(str(max_wide_page_size))
        self.max_wide_page_size = max_wide_page_size


def test_collect_forwards_wide_page_probe_max_size(monkeypatch, tmp_path) -> None:
    # Settings() requires these even though the test never contacts Synapse; CI
    # has no .env to fall back on.
    monkeypatch.setenv("SYNAPSE_INTERNAL_BASE_URL", "https://synapse.example")
    monkeypatch.setenv("SYNAPSE_INGESTION_SECRET", "test-secret")
    monkeypatch.setenv("IDX_WIDE_PAGE_PROBE_MAX_SIZE", "2000")
    monkeypatch.setenv("IDX_DAILY_ENABLED", "false")

    def _fake_source(_client, *args, **kwargs):
        raise _Observed(kwargs["max_wide_page_size"])

    # A local checkpoint file keeps the flow off the Synapse network path, so the
    # test exercises the source construction seam and nothing else.
    checkpoint = tmp_path / "checkpoint.json"

    with patch("idx_digest.idx_website_cli.IdxWebsiteSource", _fake_source):
        result = runner.invoke(
            app,
            [
                "collect",
                "--start", datetime(2026, 11, 8, tzinfo=JAKARTA).isoformat(),
                "--end", datetime(2026, 11, 10, tzinfo=JAKARTA).isoformat(),
                "--checkpoint", str(checkpoint),
                "--enable-source",
                "--confirm-publish",
                "--rules-only",
                "--max-source-requests", "100",
            ],
        )

    assert isinstance(result.exception, _Observed), result.output
    assert result.exception.max_wide_page_size == 2000
