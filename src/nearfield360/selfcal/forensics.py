"""Forensic ledger query helpers and HMAC-signed compliance bundles (UN R157 DSSAD)."""

from __future__ import annotations

from datetime import UTC, datetime


def parse_utc_timestamp(raw: str) -> datetime:
    """Parse an ISO-8601 timestamp string into a timezone-aware UTC ``datetime``.

    Accepts trailing ``Z`` or explicit numeric offsets. Rejects blank or naive
    timestamps so time-window filtering remains unambiguous.
    """
    cleaned = raw.strip()
    if not cleaned:
        raise ValueError("timestamp must be a non-empty ISO-8601 string")
    normalized = f"{cleaned[:-1]}+00:00" if cleaned.endswith("Z") else cleaned
    parsed = datetime.fromisoformat(normalized)
    if parsed.tzinfo is None:
        raise ValueError(f"timestamp must include a timezone offset or 'Z': {raw!r}")
    return parsed.astimezone(UTC)
