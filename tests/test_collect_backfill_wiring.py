"""Backfill CLI wiring: collect must forward rules_only to the collector.

``collect`` is the MANUAL_BACKFILL entry point used to drain the 291-disclosure
backlog. Before 2026-11-27 it accepted no rules-only switch, so a backfill ran
the full AI + attachment-download path. These tests lock in the flag plumbing
without contacting IDX, Synapse, or AI.
"""

from __future__ import annotations

from datetime import datetime
from unittest.mock import patch
from zoneinfo import ZoneInfo

from typer.testing import CliRunner

from idx_digest.idx_website_cli import app, collect

runner = CliRunner()
JAKARTA = ZoneInfo("Asia/Jakarta")


def _window(start: datetime, end: datetime) -> list[str]:
    return ["--start", start.isoformat(), "--end", end.isoformat()]


_SWITCHES = ["--enable-source", "--confirm-publish", "--rules-only"]
_BACKFILL = _window(datetime(2026, 8, 26, tzinfo=JAKARTA), datetime(2026, 8, 28, tzinfo=JAKARTA))


def test_collect_exposes_rules_only_flag() -> None:
    import inspect

    assert "rules_only" in inspect.signature(collect).parameters


def test_collect_exposes_max_source_requests_flag() -> None:
    import inspect

    assert "max_source_requests" in inspect.signature(collect).parameters


def test_collect_requires_enable_source() -> None:
    result = runner.invoke(app, ["collect", *_BACKFILL, "--confirm-publish", "--rules-only"])
    assert result.exit_code != 0


def test_collect_requires_confirm_publish() -> None:
    result = runner.invoke(app, ["collect", *_BACKFILL, "--enable-source", "--rules-only"])
    assert result.exit_code != 0


def test_collect_requires_explicit_window() -> None:
    result = runner.invoke(app, ["collect", "--enable-source", "--confirm-publish", "--rules-only"])
    assert result.exit_code != 0


def test_rules_only_forwarded_to_run_collection() -> None:
    captured: dict = {}

    def _capture(**kwargs):
        captured.update(kwargs)
        return None

    with patch("idx_digest.idx_website_cli._run_collection", side_effect=_capture):
        result = runner.invoke(app, ["collect", *_BACKFILL, *_SWITCHES])

    assert result.exit_code == 0, result.output
    assert captured["rules_only"] is True
    assert captured["run_mode"] == "MANUAL_BACKFILL"
    assert captured["schedule_enabled"] is False


def test_backfill_window_wider_than_48h_is_refused() -> None:
    wide = _window(datetime(2026, 8, 24, tzinfo=JAKARTA), datetime(2026, 8, 28, tzinfo=JAKARTA))
    result = runner.invoke(app, ["collect", *wide, *_SWITCHES])
    assert result.exit_code != 0, "a >48h backfill window must be refused"


def test_max_source_requests_out_of_range_is_refused() -> None:
    for bad in ("0", "501"):
        result = runner.invoke(app, ["collect", *_BACKFILL, *_SWITCHES, "--max-source-requests", bad])
        assert result.exit_code != 0, f"--max-source-requests {bad} should fail"
