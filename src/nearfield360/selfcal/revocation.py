"""Signed calibration override revocation lists (CRL) for UN R155 key and override revocation."""

from __future__ import annotations

import hashlib
import hmac
import json
from collections.abc import Sequence
from datetime import UTC, datetime
from enum import StrEnum
from typing import TYPE_CHECKING

from pydantic import BaseModel, ConfigDict, Field, model_validator

if TYPE_CHECKING:
    from nearfield360.selfcal.persistence import OverrideKeyring

REVOCATION_SCHEMA_VERSION = "1.0"


class RevocationTargetType(StrEnum):
    """Identifier domain revoked by a calibration revocation entry."""

    OVERRIDE_SHA256 = "override_sha256"
    KEY_ID = "key_id"


class RevocationEntry(BaseModel):
    """Single revoked override digest or signing key identifier."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    target_type: RevocationTargetType
    target_value: str = Field(..., min_length=1)
    reason: str = Field(..., min_length=1)
    revoked_utc: str = Field(..., min_length=1)

    @model_validator(mode="after")
    def _validate_entry(self) -> RevocationEntry:
        if not self.target_value.strip():
            raise ValueError("revocation target_value must be non-empty")
        if not self.reason.strip():
            raise ValueError("revocation reason must be non-empty")
        if self.target_type is RevocationTargetType.OVERRIDE_SHA256:
            cleaned = self.target_value.strip()
            if len(cleaned) != 64 or any(ch not in "0123456789abcdef" for ch in cleaned):
                raise ValueError("override_sha256 target_value must be a 64-char lowercase hex")
        return self


class SignedRevocationList(BaseModel):
    """HMAC-SHA256 authenticated revocation list for calibration overrides and signing keys."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: str = Field(default=REVOCATION_SCHEMA_VERSION, min_length=1)
    issuer: str = Field(..., min_length=1)
    updated_utc: str = Field(..., min_length=1)
    key_id: str | None = Field(default=None, min_length=1)
    entries: list[RevocationEntry] = Field(default_factory=list)
    payload_sha256: str = Field(..., min_length=64, max_length=64)
    hmac_sha256: str = Field(..., min_length=64, max_length=64)


def _canonical_crl_bytes(
    *,
    schema_version: str,
    issuer: str,
    updated_utc: str,
    entries: Sequence[RevocationEntry],
    key_id: str | None = None,
) -> bytes:
    payload: dict[str, object] = {
        "schema_version": schema_version,
        "issuer": issuer,
        "updated_utc": updated_utc,
        "entries": [entry.model_dump(mode="json") for entry in entries],
    }
    if key_id is not None:
        payload["key_id"] = key_id
    return json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")


def sign_revocation_list(
    entries: Sequence[RevocationEntry],
    *,
    issuer: str = "NEARFIELD360-CSMS",
    secret_key: str | None = None,
    keyring: OverrideKeyring | None = None,
    key_id: str | None = None,
    updated_utc: str | None = None,
) -> SignedRevocationList:
    """Sign a calibration override revocation list with canonical SHA-256 and HMAC-SHA256."""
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

    timestamp = updated_utc or datetime.now(UTC).isoformat().replace("+00:00", "Z")
    entry_list = list(entries)
    payload_bytes = _canonical_crl_bytes(
        schema_version=REVOCATION_SCHEMA_VERSION,
        issuer=cleaned_issuer,
        updated_utc=timestamp,
        entries=entry_list,
        key_id=resolved_key_id,
    )
    payload_sha256 = hashlib.sha256(payload_bytes).hexdigest()
    signature = hmac.new(resolved_secret.encode("utf-8"), payload_bytes, hashlib.sha256).hexdigest()
    return SignedRevocationList(
        schema_version=REVOCATION_SCHEMA_VERSION,
        issuer=cleaned_issuer,
        updated_utc=timestamp,
        key_id=resolved_key_id,
        entries=entry_list,
        payload_sha256=payload_sha256,
        hmac_sha256=signature,
    )


def verify_revocation_list(
    crl: SignedRevocationList,
    *,
    secret_key: str | None = None,
    keyring: OverrideKeyring | None = None,
) -> bool:
    """Verify canonical SHA-256 and HMAC-SHA256 of a ``SignedRevocationList`` in constant time."""
    resolved_secret = keyring.key_for(crl.key_id) if keyring is not None else (secret_key or None)
    if not resolved_secret:
        return False
    payload_bytes = _canonical_crl_bytes(
        schema_version=crl.schema_version,
        issuer=crl.issuer,
        updated_utc=crl.updated_utc,
        entries=crl.entries,
        key_id=crl.key_id,
    )
    expected_sha = hashlib.sha256(payload_bytes).hexdigest()
    expected_hmac = hmac.new(
        resolved_secret.encode("utf-8"), payload_bytes, hashlib.sha256
    ).hexdigest()
    return hmac.compare_digest(crl.payload_sha256, expected_sha) and hmac.compare_digest(
        crl.hmac_sha256, expected_hmac
    )
