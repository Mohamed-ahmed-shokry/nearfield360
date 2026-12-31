"""Signed anti-truncation checkpoints for calibration audit ledgers (UN R157 DSSAD)."""

from __future__ import annotations

import json

from pydantic import BaseModel, ConfigDict, Field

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
