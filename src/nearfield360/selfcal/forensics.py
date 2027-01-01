"""Forensic ledger query helpers and HMAC-signed compliance bundles (UN R157 DSSAD)."""

from __future__ import annotations

import hashlib
import hmac
import json
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING

from pydantic import BaseModel, ConfigDict, Field, model_validator

from nearfield360.selfcal.checkpoint import (
    SignedLedgerCheckpoint,
    verify_ledger_against_checkpoint,
)
from nearfield360.selfcal.ledger import (
    CalibrationAuditLedger,
    CalibrationLedgerEntry,
    LedgerEventType,
)
from nearfield360.selfcal.revocation import SignedRevocationList, verify_revocation_list
from nearfield360.utils.artifacts import read_json, write_json

if TYPE_CHECKING:
    from nearfield360.selfcal.persistence import OverrideKeyring

FORENSIC_BUNDLE_SCHEMA_VERSION = "1.0"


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


def filter_ledger_entries(
    entries: Sequence[CalibrationLedgerEntry],
    query: LedgerQueryFilter,
) -> list[CalibrationLedgerEntry]:
    """Return all ledger entries matching every specified criterion in ``query``."""
    since_dt = parse_utc_timestamp(query.since_utc) if query.since_utc is not None else None
    until_dt = parse_utc_timestamp(query.until_utc) if query.until_utc is not None else None
    allowed_events = set(query.event_types)
    matched: list[CalibrationLedgerEntry] = []
    for entry in entries:
        if query.vehicle_id is not None and entry.vehicle_id != query.vehicle_id:
            continue
        if allowed_events and entry.event_type not in allowed_events:
            continue
        if query.key_id is not None and entry.key_id != query.key_id:
            continue
        if query.camera is not None and query.camera not in entry.cameras:
            continue
        if since_dt is not None or until_dt is not None:
            entry_dt = parse_utc_timestamp(entry.timestamp_utc)
            if since_dt is not None and entry_dt < since_dt:
                continue
            if until_dt is not None and entry_dt > until_dt:
                continue
        matched.append(entry)
    return matched


def summarize_ledger_entries(
    matched: Sequence[CalibrationLedgerEntry],
    *,
    total_scanned: int,
) -> LedgerQuerySummary:
    """Summarize event counts, vehicles, cameras, and time bounds for matched entries."""
    if total_scanned < len(matched):
        raise ValueError("total_scanned must be >= len(matched)")
    counts: dict[str, int] = {}
    vehicles: set[str] = set()
    cameras: set[str] = set()
    for entry in matched:
        counts[entry.event_type.value] = counts.get(entry.event_type.value, 0) + 1
        vehicles.add(entry.vehicle_id)
        cameras.update(entry.cameras)
    timestamps = [entry.timestamp_utc for entry in matched]
    return LedgerQuerySummary(
        total_scanned=total_scanned,
        matched_count=len(matched),
        event_counts=dict(sorted(counts.items())),
        vehicle_ids=sorted(vehicles),
        cameras=sorted(cameras),
        first_timestamp_utc=min(timestamps, key=parse_utc_timestamp) if timestamps else None,
        last_timestamp_utc=max(timestamps, key=parse_utc_timestamp) if timestamps else None,
    )


class SelfCalForensicBundle(BaseModel):
    """Portable HMAC-SHA256-sealed UN R157 DSSAD / UN R155 compliance bundle."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: str = Field(default=FORENSIC_BUNDLE_SCHEMA_VERSION, min_length=1)
    issuer: str = Field(..., min_length=1)
    exported_utc: str = Field(..., min_length=1)
    key_id: str | None = Field(default=None, min_length=1)
    ledger_entry_count: int = Field(..., ge=0)
    ledger_tip_hash: str = Field(..., min_length=64, max_length=64)
    ledger_entries: list[CalibrationLedgerEntry] = Field(default_factory=list)
    checkpoint: SignedLedgerCheckpoint
    revocation_list: SignedRevocationList | None = None
    payload_sha256: str = Field(..., min_length=64, max_length=64)
    hmac_sha256: str = Field(..., min_length=64, max_length=64)


def _canonical_bundle_bytes(
    *,
    schema_version: str,
    issuer: str,
    exported_utc: str,
    ledger_entry_count: int,
    ledger_tip_hash: str,
    ledger_entries: Sequence[CalibrationLedgerEntry],
    checkpoint: SignedLedgerCheckpoint,
    revocation_list: SignedRevocationList | None,
    key_id: str | None = None,
) -> bytes:
    payload: dict[str, object] = {
        "schema_version": schema_version,
        "issuer": issuer,
        "exported_utc": exported_utc,
        "ledger_entry_count": ledger_entry_count,
        "ledger_tip_hash": ledger_tip_hash,
        "ledger_entries": [entry.model_dump(mode="json") for entry in ledger_entries],
        "checkpoint": checkpoint.model_dump(mode="json"),
        "revocation_list": (
            None if revocation_list is None else revocation_list.model_dump(mode="json")
        ),
    }
    if key_id is not None:
        payload["key_id"] = key_id
    return json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")


def _resolve_signing_key(
    *,
    secret_key: str | None,
    keyring: OverrideKeyring | None,
    key_id: str | None,
) -> tuple[str | None, str]:
    resolved_key_id = key_id
    if keyring is not None:
        if resolved_key_id is None:
            resolved_key_id = keyring.active_key_id
        resolved_secret = keyring.key_for(resolved_key_id)
        if not resolved_secret:
            raise ValueError(f"key_id '{resolved_key_id}' is not present in keyring")
    else:
        resolved_secret = secret_key or ""
        if not resolved_secret:
            raise ValueError("secret_key must be non-empty")

    if resolved_key_id is not None:
        resolved_key_id = resolved_key_id.strip()
        if not resolved_key_id:
            raise ValueError("key_id must be a non-empty string when provided")
    return resolved_key_id, resolved_secret


def build_forensic_bundle(
    ledger: CalibrationAuditLedger,
    checkpoint: SignedLedgerCheckpoint,
    *,
    revocation_list: SignedRevocationList | None = None,
    issuer: str = "NEARFIELD360-DSSAD",
    secret_key: str | None = None,
    keyring: OverrideKeyring | None = None,
    key_id: str | None = None,
    exported_utc: str | None = None,
) -> SelfCalForensicBundle:
    """Verify ledger, checkpoint, and optional CRL, then seal into a signed forensic bundle."""
    cleaned_issuer = issuer.strip()
    if not cleaned_issuer:
        raise ValueError("issuer must be a non-empty string")
    resolved_key_id, resolved_secret = _resolve_signing_key(
        secret_key=secret_key, keyring=keyring, key_id=key_id
    )

    cp_ok, cp_reason = verify_ledger_against_checkpoint(
        ledger, checkpoint, secret_key=secret_key, keyring=keyring
    )
    if not cp_ok:
        raise ValueError(f"cannot build forensic bundle: {cp_reason}")

    if revocation_list is not None:
        if keyring is not None and keyring.key_for(revocation_list.key_id) is None:
            raise ValueError(f"unknown revocation list key_id: {revocation_list.key_id}")
        if not verify_revocation_list(revocation_list, secret_key=secret_key, keyring=keyring):
            raise ValueError("cannot build forensic bundle: invalid revocation list signature")

    timestamp = exported_utc or datetime.now(UTC).isoformat().replace("+00:00", "Z")
    parse_utc_timestamp(timestamp)
    entry_list = list(ledger.entries)
    payload_bytes = _canonical_bundle_bytes(
        schema_version=FORENSIC_BUNDLE_SCHEMA_VERSION,
        issuer=cleaned_issuer,
        exported_utc=timestamp,
        ledger_entry_count=len(entry_list),
        ledger_tip_hash=ledger.tip_hash,
        ledger_entries=entry_list,
        checkpoint=checkpoint,
        revocation_list=revocation_list,
        key_id=resolved_key_id,
    )
    payload_sha256 = hashlib.sha256(payload_bytes).hexdigest()
    signature = hmac.new(resolved_secret.encode("utf-8"), payload_bytes, hashlib.sha256).hexdigest()
    return SelfCalForensicBundle(
        schema_version=FORENSIC_BUNDLE_SCHEMA_VERSION,
        issuer=cleaned_issuer,
        exported_utc=timestamp,
        key_id=resolved_key_id,
        ledger_entry_count=len(entry_list),
        ledger_tip_hash=ledger.tip_hash,
        ledger_entries=entry_list,
        checkpoint=checkpoint,
        revocation_list=revocation_list,
        payload_sha256=payload_sha256,
        hmac_sha256=signature,
    )


def verify_forensic_bundle(
    bundle: SelfCalForensicBundle,
    *,
    secret_key: str | None = None,
    keyring: OverrideKeyring | None = None,
) -> tuple[bool, str | None]:
    """Verify bundle signature, ledger hash chain, checkpoint anchor, and optional CRL."""
    if keyring is not None and keyring.key_for(bundle.key_id) is None:
        return False, f"unknown forensic bundle key_id: {bundle.key_id}"
    resolved_secret = (
        keyring.key_for(bundle.key_id) if keyring is not None else (secret_key or None)
    )
    if not resolved_secret:
        return False, "missing signing secret for forensic bundle verification"

    payload_bytes = _canonical_bundle_bytes(
        schema_version=bundle.schema_version,
        issuer=bundle.issuer,
        exported_utc=bundle.exported_utc,
        ledger_entry_count=bundle.ledger_entry_count,
        ledger_tip_hash=bundle.ledger_tip_hash,
        ledger_entries=bundle.ledger_entries,
        checkpoint=bundle.checkpoint,
        revocation_list=bundle.revocation_list,
        key_id=bundle.key_id,
    )
    expected_sha = hashlib.sha256(payload_bytes).hexdigest()
    expected_hmac = hmac.new(
        resolved_secret.encode("utf-8"), payload_bytes, hashlib.sha256
    ).hexdigest()
    if not (
        hmac.compare_digest(bundle.payload_sha256, expected_sha)
        and hmac.compare_digest(bundle.hmac_sha256, expected_hmac)
    ):
        return False, "invalid forensic bundle signature"

    if bundle.ledger_entry_count != len(bundle.ledger_entries):
        return False, "bundle ledger_entry_count does not match ledger_entries length"

    ledger = CalibrationAuditLedger(
        bundle.ledger_entries,
        max_entries=max(1, len(bundle.ledger_entries)),
    )
    if not hmac.compare_digest(bundle.ledger_tip_hash, ledger.tip_hash):
        return False, "bundle ledger_tip_hash does not match ledger entries"

    cp_ok, cp_reason = verify_ledger_against_checkpoint(
        ledger, bundle.checkpoint, secret_key=secret_key, keyring=keyring
    )
    if not cp_ok:
        return False, f"bundle checkpoint check failed: {cp_reason}"

    if bundle.revocation_list is not None:
        if keyring is not None and keyring.key_for(bundle.revocation_list.key_id) is None:
            return False, f"unknown revocation list key_id: {bundle.revocation_list.key_id}"
        if not verify_revocation_list(
            bundle.revocation_list, secret_key=secret_key, keyring=keyring
        ):
            return False, "bundle revocation list signature invalid"

    return True, None


def save_forensic_bundle(
    path: Path,
    bundle: SelfCalForensicBundle,
    *,
    overwrite: bool = False,
) -> Path:
    """Atomically write a signed forensic compliance bundle to ``path`` as JSON."""
    write_json(path, bundle.model_dump(mode="json"), overwrite=overwrite)
    return path


def load_forensic_bundle(
    path: Path,
    *,
    secret_key: str | None = None,
    keyring: OverrideKeyring | None = None,
    require_verified: bool = True,
) -> SelfCalForensicBundle:
    """Read a signed forensic bundle from disk and optionally verify all components."""
    raw = read_json(path)
    bundle = SelfCalForensicBundle.model_validate(raw)
    if require_verified:
        valid, reason = verify_forensic_bundle(bundle, secret_key=secret_key, keyring=keyring)
        if not valid:
            raise ValueError(f"invalid forensic bundle: {reason}")
    return bundle
