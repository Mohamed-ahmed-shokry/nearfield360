"""Signed anti-truncation checkpoints for calibration audit ledgers (UN R157 DSSAD)."""

from __future__ import annotations

import hashlib
import hmac
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING

from pydantic import BaseModel, ConfigDict, Field

from nearfield360.selfcal.ledger import GENESIS_HASH
from nearfield360.utils.artifacts import read_json, write_json

if TYPE_CHECKING:
    from nearfield360.selfcal.ledger import CalibrationAuditLedger
    from nearfield360.selfcal.persistence import OverrideKeyring

CHECKPOINT_SCHEMA_VERSION = "1.0"


class SignedLedgerCheckpoint(BaseModel):
    """HMAC-SHA256 signed anchor binding ledger length and tip hash."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: str = Field(default=CHECKPOINT_SCHEMA_VERSION, min_length=1)
    issuer: str = Field(..., min_length=1)
    checkpoint_utc: str = Field(..., min_length=1)
    key_id: str | None = Field(default=None, min_length=1)
    entry_count: int = Field(..., ge=0)
    tip_hash: str = Field(..., min_length=64, max_length=64)
    payload_sha256: str = Field(..., min_length=64, max_length=64)
    hmac_sha256: str = Field(..., min_length=64, max_length=64)


def _canonical_checkpoint_bytes(
    *,
    schema_version: str,
    issuer: str,
    checkpoint_utc: str,
    entry_count: int,
    tip_hash: str,
    key_id: str | None = None,
) -> bytes:
    payload: dict[str, object] = {
        "schema_version": schema_version,
        "issuer": issuer,
        "checkpoint_utc": checkpoint_utc,
        "entry_count": entry_count,
        "tip_hash": tip_hash,
    }
    if key_id is not None:
        payload["key_id"] = key_id
    return json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")


def create_ledger_checkpoint(
    ledger: CalibrationAuditLedger,
    *,
    issuer: str = "NEARFIELD360-DSSAD",
    secret_key: str | None = None,
    keyring: OverrideKeyring | None = None,
    key_id: str | None = None,
    checkpoint_utc: str | None = None,
) -> SignedLedgerCheckpoint:
    """Verify ``ledger`` and return an HMAC-SHA256 signed anti-truncation checkpoint."""
    verification = ledger.verify()
    if not verification.valid:
        raise ValueError(f"cannot checkpoint invalid ledger: {verification.reason}")

    cleaned_issuer = issuer.strip()
    if not cleaned_issuer:
        raise ValueError("issuer must be a non-empty string")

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

    timestamp = checkpoint_utc or datetime.now(UTC).isoformat().replace("+00:00", "Z")
    entry_count = len(ledger.entries)
    tip_hash = ledger.tip_hash
    payload_bytes = _canonical_checkpoint_bytes(
        schema_version=CHECKPOINT_SCHEMA_VERSION,
        issuer=cleaned_issuer,
        checkpoint_utc=timestamp,
        entry_count=entry_count,
        tip_hash=tip_hash,
        key_id=resolved_key_id,
    )
    payload_sha256 = hashlib.sha256(payload_bytes).hexdigest()
    signature = hmac.new(resolved_secret.encode("utf-8"), payload_bytes, hashlib.sha256).hexdigest()
    return SignedLedgerCheckpoint(
        schema_version=CHECKPOINT_SCHEMA_VERSION,
        issuer=cleaned_issuer,
        checkpoint_utc=timestamp,
        key_id=resolved_key_id,
        entry_count=entry_count,
        tip_hash=tip_hash,
        payload_sha256=payload_sha256,
        hmac_sha256=signature,
    )


def verify_ledger_checkpoint(
    checkpoint: SignedLedgerCheckpoint,
    *,
    secret_key: str | None = None,
    keyring: OverrideKeyring | None = None,
) -> bool:
    """Verify canonical SHA-256 and HMAC-SHA256 of a ``SignedLedgerCheckpoint``."""
    resolved_secret = (
        keyring.key_for(checkpoint.key_id) if keyring is not None else (secret_key or None)
    )
    if not resolved_secret:
        return False
    payload_bytes = _canonical_checkpoint_bytes(
        schema_version=checkpoint.schema_version,
        issuer=checkpoint.issuer,
        checkpoint_utc=checkpoint.checkpoint_utc,
        entry_count=checkpoint.entry_count,
        tip_hash=checkpoint.tip_hash,
        key_id=checkpoint.key_id,
    )
    expected_sha = hashlib.sha256(payload_bytes).hexdigest()
    expected_hmac = hmac.new(
        resolved_secret.encode("utf-8"), payload_bytes, hashlib.sha256
    ).hexdigest()
    return hmac.compare_digest(checkpoint.payload_sha256, expected_sha) and hmac.compare_digest(
        checkpoint.hmac_sha256, expected_hmac
    )


def save_ledger_checkpoint(
    path: Path,
    checkpoint: SignedLedgerCheckpoint,
    *,
    overwrite: bool = False,
) -> Path:
    """Atomically persist a signed ledger checkpoint to ``path`` as JSON."""
    write_json(path, checkpoint.model_dump(mode="json"), overwrite=overwrite)
    return path


def load_ledger_checkpoint(
    path: Path,
    *,
    secret_key: str | None = None,
    keyring: OverrideKeyring | None = None,
    require_verified: bool = True,
) -> SignedLedgerCheckpoint:
    """Read a signed ledger checkpoint from disk and optionally verify its HMAC."""
    raw = read_json(path)
    checkpoint = SignedLedgerCheckpoint.model_validate(raw)
    if require_verified:
        if keyring is not None and keyring.key_for(checkpoint.key_id) is None:
            raise ValueError(f"unknown ledger checkpoint key_id: {checkpoint.key_id}")
        if not verify_ledger_checkpoint(checkpoint, secret_key=secret_key, keyring=keyring):
            raise ValueError("invalid ledger checkpoint signature")
    return checkpoint


def verify_ledger_against_checkpoint(
    ledger: CalibrationAuditLedger,
    checkpoint: SignedLedgerCheckpoint,
    *,
    secret_key: str | None = None,
    keyring: OverrideKeyring | None = None,
) -> tuple[bool, str | None]:
    """Verify ``ledger`` integrity and confirm it extends ``checkpoint`` without truncation.

    Returns ``(True, None)`` when valid, or ``(False, reason)`` on signature failure,
    hash-chain tampering, tail truncation, or prefix replacement/fork.
    """
    if keyring is not None and keyring.key_for(checkpoint.key_id) is None:
        return False, f"unknown ledger checkpoint key_id: {checkpoint.key_id}"
    if not verify_ledger_checkpoint(checkpoint, secret_key=secret_key, keyring=keyring):
        return False, "invalid ledger checkpoint signature"

    chain_result = ledger.verify()
    if not chain_result.valid:
        return False, f"ledger hash-chain invalid: {chain_result.reason}"

    entry_count = len(ledger.entries)
    if entry_count < checkpoint.entry_count:
        return (
            False,
            f"ledger truncated: expected at least {checkpoint.entry_count} entries, "
            f"got {entry_count}",
        )

    if checkpoint.entry_count == 0:
        if not hmac.compare_digest(checkpoint.tip_hash, GENESIS_HASH):
            return False, "empty ledger checkpoint tip_hash must equal genesis hash"
        return True, None

    anchored_hash = ledger.entries[checkpoint.entry_count - 1].entry_hash
    if not hmac.compare_digest(anchored_hash, checkpoint.tip_hash):
        return (
            False,
            f"ledger prefix mismatch at seq={checkpoint.entry_count - 1}",
        )
    return True, None
