"""Unit tests for forensic ledger queries and signed compliance bundles."""

from __future__ import annotations

from datetime import UTC, datetime

import pytest

from nearfield360.selfcal.forensics import (
    LedgerQueryFilter,
    filter_ledger_entries,
    parse_utc_timestamp,
    summarize_ledger_entries,
)
from nearfield360.selfcal.ledger import CalibrationAuditLedger, LedgerEventType


def _sample_ledger() -> CalibrationAuditLedger:
    ledger = CalibrationAuditLedger()
    ledger.append(
        vehicle_id="AVP-01",
        event_type=LedgerEventType.PRELOADED,
        key_id="k1",
        cameras=["FV"],
        detail="preload",
        timestamp_utc="2027-01-01T10:00:00Z",
    )
    ledger.append(
        vehicle_id="AVP-01",
        event_type=LedgerEventType.EXPORTED,
        key_id="k2",
        cameras=["FV", "RV"],
        detail="export",
        timestamp_utc="2027-01-01T11:00:00Z",
    )
    ledger.append(
        vehicle_id="AVP-02",
        event_type=LedgerEventType.REVOKED_REJECTED,
        key_id="k1",
        cameras=["MVL"],
        detail="crl-hit",
        timestamp_utc="2027-01-01T12:00:00Z",
    )
    return ledger


def test_parse_utc_timestamp_handles_z_and_offsets() -> None:
    assert parse_utc_timestamp("2027-01-01T12:00:00Z") == datetime(2027, 1, 1, 12, 0, tzinfo=UTC)
    assert parse_utc_timestamp("2027-01-01T14:00:00+02:00") == datetime(
        2027, 1, 1, 12, 0, tzinfo=UTC
    )


@pytest.mark.parametrize("raw", ["", "   ", "2027-01-01T12:00:00", "not-a-timestamp"])
def test_parse_utc_timestamp_rejects_invalid_or_naive(raw: str) -> None:
    with pytest.raises(ValueError):
        parse_utc_timestamp(raw)


def test_filter_ledger_entries_by_vehicle_event_key_and_camera() -> None:
    entries = _sample_ledger().entries
    assert [e.seq for e in filter_ledger_entries(entries, LedgerQueryFilter())] == [0, 1, 2]
    assert [
        e.seq for e in filter_ledger_entries(entries, LedgerQueryFilter(vehicle_id="AVP-01"))
    ] == [0, 1]
    assert [
        e.seq
        for e in filter_ledger_entries(
            entries, LedgerQueryFilter(event_types=(LedgerEventType.REVOKED_REJECTED,))
        )
    ] == [2]
    assert [e.seq for e in filter_ledger_entries(entries, LedgerQueryFilter(key_id="k2"))] == [1]
    assert [e.seq for e in filter_ledger_entries(entries, LedgerQueryFilter(camera="FV"))] == [0, 1]
    assert (
        filter_ledger_entries(entries, LedgerQueryFilter(vehicle_id="AVP-01", key_id="k9")) == []
    )


def test_filter_ledger_entries_time_window_and_summary() -> None:
    entries = _sample_ledger().entries
    window = LedgerQueryFilter(
        since_utc="2027-01-01T12:30:00+02:00",  # 10:30Z
        until_utc="2027-01-01T12:00:00Z",
    )
    matched = filter_ledger_entries(entries, window)
    assert [e.seq for e in matched] == [1, 2]

    summary = summarize_ledger_entries(matched, total_scanned=len(entries))
    assert summary.total_scanned == 3
    assert summary.matched_count == 2
    assert summary.event_counts == {"EXPORTED": 1, "REVOKED_REJECTED": 1}
    assert summary.vehicle_ids == ["AVP-01", "AVP-02"]
    assert summary.cameras == ["FV", "MVL", "RV"]
    assert summary.first_timestamp_utc == "2027-01-01T11:00:00Z"
    assert summary.last_timestamp_utc == "2027-01-01T12:00:00Z"

    empty_summary = summarize_ledger_entries([], total_scanned=3)
    assert empty_summary.first_timestamp_utc is None
    assert empty_summary.last_timestamp_utc is None

    with pytest.raises(ValueError, match="since_utc must not be later than until_utc"):
        LedgerQueryFilter(
            since_utc="2027-01-01T13:00:00Z",
            until_utc="2027-01-01T12:00:00Z",
        )
    with pytest.raises(ValueError, match="total_scanned"):
        summarize_ledger_entries(matched, total_scanned=1)
