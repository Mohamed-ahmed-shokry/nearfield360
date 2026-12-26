"""Tamper-evident SHA-256 hash-chained audit ledger for self-calibration lifecycle forensics."""

from __future__ import annotations

from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field

LEDGER_SCHEMA_VERSION = "1.0"
GENESIS_HASH = "0" * 64


class LedgerEventType(StrEnum):
    """Lifecycle event recorded in the self-calibration audit ledger."""

    PRELOADED = "PRELOADED"
    EXPORTED = "EXPORTED"
    ROTATED = "ROTATED"
    CROSSVIEW_ROLLBACK = "CROSSVIEW_ROLLBACK"
    REVOKED_REJECTED = "REVOKED_REJECTED"
    EXPIRED_REJECTED = "EXPIRED_REJECTED"
    TAMPER_REJECTED = "TAMPER_REJECTED"


class CalibrationLedgerEntry(BaseModel):
    """Single immutable SHA-256 hash-chained entry in a calibration audit ledger."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    seq: int = Field(..., ge=0)
    timestamp_utc: str = Field(..., min_length=1)
    vehicle_id: str = Field(..., min_length=1)
    event_type: LedgerEventType
    key_id: str | None = Field(default=None, min_length=1)
    override_sha256: str | None = Field(default=None, min_length=64, max_length=64)
    cameras: list[str] = Field(default_factory=list)
    detail: str = Field(default="")
    prev_hash: str = Field(..., min_length=64, max_length=64)
    entry_hash: str = Field(..., min_length=64, max_length=64)


class LedgerVerificationResult(BaseModel):
    """Cryptographic verification summary for a calibration audit ledger."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    valid: bool
    entry_count: int = Field(..., ge=0)
    first_broken_seq: int | None = Field(default=None, ge=0)
    reason: str | None = None
    event_counts: dict[str, int] = Field(default_factory=dict)
    tip_hash: str | None = None
