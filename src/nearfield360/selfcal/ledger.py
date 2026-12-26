"""Tamper-evident SHA-256 hash-chained audit ledger for self-calibration lifecycle forensics."""

from __future__ import annotations

import hashlib
import hmac
import json
from collections.abc import Sequence
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from nearfield360.utils.artifacts import read_json, write_json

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


def _compute_entry_hash(
    *,
    seq: int,
    timestamp_utc: str,
    vehicle_id: str,
    event_type: LedgerEventType,
    key_id: str | None,
    override_sha256: str | None,
    cameras: Sequence[str],
    detail: str,
    prev_hash: str,
) -> str:
    payload: dict[str, object] = {
        "seq": seq,
        "timestamp_utc": timestamp_utc,
        "vehicle_id": vehicle_id,
        "event_type": event_type.value,
        "key_id": key_id,
        "override_sha256": override_sha256,
        "cameras": list(cameras),
        "detail": detail,
        "prev_hash": prev_hash,
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def verify_ledger_entries(entries: Sequence[CalibrationLedgerEntry]) -> LedgerVerificationResult:
    """Verify sequence continuity, ``prev_hash`` links, and SHA-256 hashes of ledger entries."""
    counts: dict[str, int] = {}
    expected_prev = GENESIS_HASH
    for idx, entry in enumerate(entries):
        counts[entry.event_type.value] = counts.get(entry.event_type.value, 0) + 1
        if entry.seq != idx:
            return LedgerVerificationResult(
                valid=False,
                entry_count=len(entries),
                first_broken_seq=idx,
                reason=f"sequence mismatch at index {idx}: got seq={entry.seq}",
                event_counts=counts,
                tip_hash=entries[-1].entry_hash if entries else None,
            )
        if not hmac.compare_digest(entry.prev_hash, expected_prev):
            return LedgerVerificationResult(
                valid=False,
                entry_count=len(entries),
                first_broken_seq=idx,
                reason=f"broken prev_hash link at seq={idx}",
                event_counts=counts,
                tip_hash=entries[-1].entry_hash if entries else None,
            )
        expected_hash = _compute_entry_hash(
            seq=entry.seq,
            timestamp_utc=entry.timestamp_utc,
            vehicle_id=entry.vehicle_id,
            event_type=entry.event_type,
            key_id=entry.key_id,
            override_sha256=entry.override_sha256,
            cameras=entry.cameras,
            detail=entry.detail,
            prev_hash=entry.prev_hash,
        )
        if not hmac.compare_digest(entry.entry_hash, expected_hash):
            return LedgerVerificationResult(
                valid=False,
                entry_count=len(entries),
                first_broken_seq=idx,
                reason=f"entry_hash mismatch at seq={idx}",
                event_counts=counts,
                tip_hash=entries[-1].entry_hash if entries else None,
            )
        expected_prev = entry.entry_hash
    return LedgerVerificationResult(
        valid=True,
        entry_count=len(entries),
        first_broken_seq=None,
        reason=None,
        event_counts=counts,
        tip_hash=entries[-1].entry_hash if entries else None,
    )


class CalibrationAuditLedger:
    """Append-only SHA-256 hash-chained audit ledger for self-calibration lifecycle events."""

    def __init__(
        self,
        entries: Sequence[CalibrationLedgerEntry] = (),
        *,
        max_entries: int = 10000,
    ) -> None:
        if max_entries < 1:
            raise ValueError("max_entries must be >= 1")
        if len(entries) > max_entries:
            raise ValueError(f"ledger entry count {len(entries)} exceeds max_entries={max_entries}")
        self._max_entries = max_entries
        self._entries: list[CalibrationLedgerEntry] = list(entries)

    @property
    def entries(self) -> tuple[CalibrationLedgerEntry, ...]:
        """Return an immutable snapshot of all recorded ledger entries."""
        return tuple(self._entries)

    @property
    def max_entries(self) -> int:
        """Return the configured maximum entry capacity."""
        return self._max_entries

    @property
    def tip_hash(self) -> str:
        """Return the latest entry hash, or ``GENESIS_HASH`` when empty."""
        return self._entries[-1].entry_hash if self._entries else GENESIS_HASH

    def append(
        self,
        *,
        vehicle_id: str,
        event_type: LedgerEventType,
        key_id: str | None = None,
        override_sha256: str | None = None,
        cameras: Sequence[str] = (),
        detail: str = "",
        timestamp_utc: str | None = None,
    ) -> CalibrationLedgerEntry:
        """Append a new hash-chained event entry to the ledger."""
        if len(self._entries) >= self._max_entries:
            raise ValueError(f"calibration audit ledger capacity reached ({self._max_entries})")
        cleaned_vehicle = vehicle_id.strip()
        if not cleaned_vehicle:
            raise ValueError("vehicle_id must be non-empty")
        seq = len(self._entries)
        ts = timestamp_utc or datetime.now(UTC).isoformat().replace("+00:00", "Z")
        prev_hash = self.tip_hash
        camera_list = sorted({str(c) for c in cameras})
        entry_hash = _compute_entry_hash(
            seq=seq,
            timestamp_utc=ts,
            vehicle_id=cleaned_vehicle,
            event_type=event_type,
            key_id=key_id,
            override_sha256=override_sha256,
            cameras=camera_list,
            detail=detail,
            prev_hash=prev_hash,
        )
        entry = CalibrationLedgerEntry(
            seq=seq,
            timestamp_utc=ts,
            vehicle_id=cleaned_vehicle,
            event_type=event_type,
            key_id=key_id,
            override_sha256=override_sha256,
            cameras=camera_list,
            detail=detail,
            prev_hash=prev_hash,
            entry_hash=entry_hash,
        )
        self._entries.append(entry)
        return entry

    def verify(self) -> LedgerVerificationResult:
        """Verify cryptographic hash-chain integrity of all entries in this ledger."""
        return verify_ledger_entries(self._entries)

    def save(self, path: Path, *, overwrite: bool = True) -> Path:
        """Atomically persist the ledger to ``path`` as JSON."""
        payload = {
            "schema_version": LEDGER_SCHEMA_VERSION,
            "entries": [entry.model_dump(mode="json") for entry in self._entries],
        }
        write_json(path, payload, overwrite=overwrite)
        return path

    @classmethod
    def load(
        cls,
        path: Path,
        *,
        require_valid: bool = True,
        max_entries: int = 10000,
    ) -> CalibrationAuditLedger:
        """Load a calibration audit ledger from disk and optionally verify its hash chain."""
        raw = read_json(path)
        if not isinstance(raw, dict) or not isinstance(raw.get("entries"), list):
            raise ValueError("invalid calibration audit ledger format")
        entries = [CalibrationLedgerEntry.model_validate(item) for item in raw["entries"]]
        ledger = cls(entries, max_entries=max_entries)
        if require_valid:
            result = ledger.verify()
            if not result.valid:
                raise ValueError(f"calibration audit ledger verification failed: {result.reason}")
        return ledger
