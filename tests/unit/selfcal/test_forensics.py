"""Unit tests for forensic ledger queries and signed compliance bundles."""

from __future__ import annotations

from datetime import UTC, datetime

import pytest

from nearfield360.selfcal.forensics import parse_utc_timestamp


def test_parse_utc_timestamp_handles_z_and_offsets() -> None:
    assert parse_utc_timestamp("2027-01-01T12:00:00Z") == datetime(2027, 1, 1, 12, 0, tzinfo=UTC)
    assert parse_utc_timestamp("2027-01-01T14:00:00+02:00") == datetime(
        2027, 1, 1, 12, 0, tzinfo=UTC
    )


@pytest.mark.parametrize("raw", ["", "   ", "2027-01-01T12:00:00", "not-a-timestamp"])
def test_parse_utc_timestamp_rejects_invalid_or_naive(raw: str) -> None:
    with pytest.raises(ValueError):
        parse_utc_timestamp(raw)
