"""Regression tests for the lightweight (metadata-only) rules-only collector.

The 2026-11-20 incident: the daily cron ran with ``--rules-only`` but
``IdxWebsiteSource`` still downloaded every selected attachment. The 100-request
budget was spent on PDFs nobody reads, ``requestBudgetDeferred`` became true,
and ``SelectiveMemoryCheckpointStore`` refused to advance ``latestAnnouncedAt``.
The watermark froze at 2026-11-20 for over a week.
"""

from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

from idx_digest.durable_checkpoint import SelectiveMemoryCheckpointStore
from idx_digest.idx_polite_http import PoliteFetchClient
from idx_digest.sources.idx_website import (
    IDX_WEBSITE_EXTERNAL_ID_PREFIX,
    FileCheckpointStore,
    IdxWebsiteCheckpoint,
    IdxWebsiteSource,
)

JAKARTA = ZoneInfo("Asia/Jakarta")


def _attachment(filename: str) -> dict[str, object]:
    return {
        "PDFFilename": filename,
        "OriginalFilename": filename,
        "FullSavePath": f"https://www.idx.co.id/StaticData/NewsAndAnnouncement/{filename}",
        "IsAttachment": True,
    }


def _announcement(index: int, stamp: str) -> dict[str, object]:
    return {
        "pengumuman": {
            "Id2": stamp,
            "NoPengumuman": f"TEST/{index:03d}/VIII/2026",
            "TglPengumuman": stamp[:4] + "-" + stamp[4:6] + "-" + stamp[6:8]
            + "T" + stamp[8:10] + ":" + stamp[10:12] + ":" + stamp[12:14],
            "JudulPengumuman": f"Pemberitahuan perubahan direksi {index}",
            "JenisPengumuman": "STOCK",
            "Kode_Emiten": "BBRI   ",
            "PerihalPengumuman": "fixture",
        },
        "attachments": [_attachment(f"fixture-{index}.pdf")],
    }


def _payload() -> dict[str, object]:
    return {"ResultCount": 0, "Replies": []}


class RecordingClient:
    """Fake polite client that records how many times it downloads."""

    base_url = "https://www.idx.co.id"

    def __init__(self, rows: list[dict[str, object]]) -> None:
        self._rows = rows
        self.request_count = 0
        self.downloaded_bytes = 0
        self.download_calls: list[str] = []

    def get_json(self, path, *, params):
        self.request_count += 1
        return {"ResultCount": len(self._rows), "Replies": list(self._rows)}

    def download(self, url: str, destination: Path) -> int:
        self.request_count += 1
        self.download_calls.append(url)
        body = b"%PDF-1.4\nfixture\n"
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(body)
        self.downloaded_bytes += len(body)
        return len(body)


def _source(client: PoliteFetchClient, tmp_path: Path, *, metadata_only: bool, checkpoint: IdxWebsiteCheckpoint | None = None):
    store: object = (
        SelectiveMemoryCheckpointStore(
            checkpoint or IdxWebsiteCheckpoint(),
            eligible_external_ids=set(),
        )
        if checkpoint is not None
        else FileCheckpointStore(tmp_path / "ckpt.json")
    )
    return IdxWebsiteSource(
        client,
        checkpoint_store=store,
        staging_dir=tmp_path / "stage",
        page_size=50,
        max_pages=10,
        timezone_name="Asia/Jakarta",
        metadata_only=metadata_only,
    )


def _stamp(base: datetime, hours: int) -> str:
    return (base + timedelta(hours=hours)).strftime("%Y%m%d%H%M%S")


def test_metadata_only_source_never_downloads_attachments(tmp_path) -> None:
    base = datetime(2026, 11, 25, 1, 0, 0, tzinfo=JAKARTA)
    rows = [_announcement(i, _stamp(base, i)) for i in range(4)]
    client = RecordingClient(rows)

    _source(client, tmp_path, metadata_only=True).collect_window(
        start_at=base, end_at=base + timedelta(hours=8)
    )

    assert client.download_calls == [], "rules-only source must not download attachments"
    assert client.request_count == 1, (
        f"metadata-only window should cost listing requests only, used {client.request_count}"
    )


def test_full_source_still_downloads_attachments(tmp_path) -> None:
    """Guard the guardrail: the download path must not be removed by accident."""
    base = datetime(2026, 11, 25, 1, 0, 0, tzinfo=JAKARTA)
    rows = [_announcement(i, _stamp(base, i)) for i in range(4)]
    client = RecordingClient(rows)

    _source(client, tmp_path, metadata_only=False).collect_window(
        start_at=base, end_at=base + timedelta(hours=8)
    )

    assert len(client.download_calls) == 4


def test_metadata_only_watermark_advances(tmp_path) -> None:
    """A metadata-only run must move the time watermark forward."""
    frozen = "2026-11-20T22:31:18+07:00"
    base = datetime(2026, 11, 27, 1, 0, 0, tzinfo=JAKARTA)
    rows = [_announcement(i, _stamp(base, i)) for i in range(3)]
    client = RecordingClient(rows)
    # Simulate a successful rules-only commit for every collected ID, the way
    # commit_analysis populates the live eligibility set (prefixed external IDs).
    eligible = {
        IDX_WEBSITE_EXTERNAL_ID_PREFIX + row["pengumuman"]["Id2"] for row in rows
    }
    store = SelectiveMemoryCheckpointStore(
        IdxWebsiteCheckpoint((), frozen),
        eligible_external_ids=eligible,
    )

    source = IdxWebsiteSource(
        client,
        checkpoint_store=store,
        staging_dir=tmp_path / "stage",
        page_size=50,
        max_pages=10,
        timezone_name="Asia/Jakarta",
        metadata_only=True,
    )
    result = source.collect_window(start_at=base, end_at=base + timedelta(hours=8))
    source.commit_checkpoint()

    saved = store.saved
    assert saved is not None
    assert saved.latest_announced_at is not None
    assert saved.latest_announced_at > frozen, (
        f"watermark did not advance past {frozen}: {saved.latest_announced_at}"
    )
    assert result.diagnostics["metadataOnly"] is True
    assert result.diagnostics["attachmentsMetadataOnly"] == 3
    assert result.diagnostics["requestBudgetDeferred"] is False


def test_metadata_only_marks_download_status_skipped(tmp_path) -> None:
    base = datetime(2026, 11, 25, 1, 0, 0, tzinfo=JAKARTA)
    rows = [_announcement(0, _stamp(base, 0))]
    client = RecordingClient(rows)

    result = _source(client, tmp_path, metadata_only=True).collect_window(
        start_at=base, end_at=base + timedelta(hours=8)
    )

    assert len(result.disclosures) == 1
    attachments = result.disclosures[0].attachments
    assert attachments, "metadata-only must still keep the official PDF URL"
    assert all(a.local_path is None for a in attachments)
    assert all(a.source_url for a in attachments)
    assert all(a.metadata.get("downloadStatus") == "SKIPPED" for a in attachments)

def test_metadata_only_wide_probe_window_stays_under_ten_requests(tmp_path) -> None:
    """A 200-row metadata-only window must cost far fewer than 10 requests.

    The 2026-11-20 incident burned 98 of 100 requests per window on attachment
    downloads. The listing itself costs 1-2 requests regardless of row count.
    """
    base = datetime(2026, 11, 25, 1, 0, 0, tzinfo=JAKARTA)
    rows = [
        _announcement(i, (base + timedelta(minutes=i)).strftime("%Y%m%d%H%M%S"))
        for i in range(200)
    ]
    client = RecordingClient(rows)

    result = _source(client, tmp_path, metadata_only=True).collect_window(
        start_at=base, end_at=base + timedelta(hours=48)
    )

    assert client.request_count < 10, (
        f"metadata-only 200-row window used {client.request_count} requests; "
        "attachment downloads must not have returned"
    )
    assert len(result.disclosures) == 200
    assert client.download_calls == []
