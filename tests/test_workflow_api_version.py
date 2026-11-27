"""Guardrail: every workflow must pin a GitHub API version GitHub still accepts.

GitHub rejects unsupported ``X-GitHub-Api-Version`` values with HTTP 400. The
IDX cron watchdog silently failed that way from 2026-11-20, so its fallback
``workflow_dispatch`` never fired. Asserting across all workflows keeps the next
one from drifting.
"""

from __future__ import annotations

import re
from pathlib import Path

WORKFLOWS_DIR = Path(".github/workflows")

# https://docs.github.com/en/rest/about-the-rest-api/api-versions
SUPPORTED_API_VERSIONS = {"2022-11-28", "2026-03-10"}

API_VERSION_PATTERN = re.compile(
    r"""["']?X-GitHub-Api-Version["']?\s*:\s*["']?([0-9]{4}-[0-9]{2}-[0-9]{2})["']?""",
    re.IGNORECASE,
)


def _workflow_files() -> list[Path]:
    files = sorted(WORKFLOWS_DIR.glob("*.yml")) + sorted(WORKFLOWS_DIR.glob("*.yaml"))
    assert files, f"no workflow files found under {WORKFLOWS_DIR}"
    return files


def _declared_versions(path: Path) -> list[str]:
    return API_VERSION_PATTERN.findall(path.read_text(encoding="utf-8"))


def test_every_workflow_uses_a_supported_github_api_version() -> None:
    offenders: list[str] = []
    for path in _workflow_files():
        for version in _declared_versions(path):
            if version not in SUPPORTED_API_VERSIONS:
                offenders.append(f"{path.name}: {version}")

    assert not offenders, (
        "Unsupported X-GitHub-Api-Version header(s): "
        + ", ".join(offenders)
        + f". Supported: {sorted(SUPPORTED_API_VERSIONS)}"
    )


def test_idx_cron_watchdog_pins_a_supported_version() -> None:
    watchdog = WORKFLOWS_DIR / "idx-cron-watchdog.yml"
    versions = _declared_versions(watchdog)

    assert versions, "idx-cron-watchdog.yml must declare X-GitHub-Api-Version"
    assert "2022-11-20" not in versions, "2022-11-20 is rejected by GitHub with HTTP 400"
    assert all(version in SUPPORTED_API_VERSIONS for version in versions)


def test_idx_cron_watchdog_still_guards_the_schedule() -> None:
    """The version bump must not drop the behaviour the watchdog exists for."""
    watchdog = (WORKFLOWS_DIR / "idx-cron-watchdog.yml").read_text(encoding="utf-8")

    assert 'cron: "0 6 * * *"' in watchdog
    assert "workflow_dispatch:" in watchdog
    assert "/actions/workflows/daily.yml/runs?event=schedule" in watchdog
    assert "timedelta(hours=12)" in watchdog
    assert "/actions/workflows/daily.yml/dispatches" in watchdog
    assert "actions: write" in watchdog


def test_idx_cron_watchdog_window_is_never_narrower_than_six_hours() -> None:
    """The window must cover GitHub's 4-10h cron lag.

    The watchdog runs at 06:00 UTC while the collector runs requested at 20:07
    and 20:37 UTC really land between 00:16 and 04:56 UTC. A window under six
    hours can miss those runs and silently re-introduce the false-positive.
    """
    watchdog = (WORKFLOWS_DIR / "idx-cron-watchdog.yml").read_text(encoding="utf-8")

    match = re.search(r"timedelta\(hours=(\d+)\)", watchdog)
    assert match, "watchdog must compute its window with timedelta(hours=N)"
    assert int(match.group(1)) >= 6, (
        f"cutoff window is {match.group(1)}h; it must stay >= 6h to cover "
        "GitHub's 4-10h cron delay"
    )
