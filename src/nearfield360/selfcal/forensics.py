"""Forensic ledger query helpers and HMAC-signed compliance bundles (UN R157 DSSAD)."""

from __future__ import annotations

from datetime import UTC, datetime

from pydantic import BaseModel, ConfigDict, Field, model_validator

from nearfield360.selfcal.ledger import LedgerEventType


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


class LedgerQueryFilter(BaseModel):
    """Multi-criteria filter for querying calibration audit ledger entries."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    vehicle_id: str | None = Field(default=None, min_length=1)
    event_types: tuple[LedgerEventType, ...] = ()
    key_id: str | None = Field(default=None, min_length=1)
    camera: str | None = Field(default=None, min_length=1)
    since_utc: str | None = Field(default=None, min_length=1)
    until_utc: str | None = Field(default=None, min_length=1)

    @model_validator(mode="after")
    def _validate_window(self) -> LedgerQueryFilter:
        since_dt = parse_utc_timestamp(self.since_utc) if self.since_utc is not None else None
        until_dt = parse_utc_timestamp(self.until_utc) if self.until_utc is not None else None
        if since_dt is not None and until_dt is not None and since_dt > until_dt:
            raise ValueError("since_utc must not be later than until_utc")
        return self


class LedgerQuerySummary(BaseModel):
    """Aggregated summary metrics for a filtered slice of ledger entries."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    total_scanned: int = Field(..., ge=0)
    matched_count: int = Field(..., ge=0)
    event_counts: dict[str, int] = Field(default_factory=dict)
    vehicle_ids: list[str] = Field(default_factory=list)
    cameras: list[str] = Field(default_factory=list)
    first_timestamp_utc: str | None = None
    last_timestamp_utc: str | None = None
