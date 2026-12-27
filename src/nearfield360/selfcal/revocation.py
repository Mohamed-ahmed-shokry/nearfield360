"""Signed calibration override revocation lists (CRL) for UN R155 key and override revocation."""

from __future__ import annotations

import hashlib
import hmac
import json
from collections.abc import Sequence
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import TYPE_CHECKING

from pydantic import BaseModel, ConfigDict, Field, model_validator

from nearfield360.utils.artifacts import read_json, write_json

if TYPE_CHECKING:
    from nearfield360.selfcal.persistence import OverrideKeyring, SignedCalibrationOverride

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


def save_revocation_list(
    path: Path,
    crl: SignedRevocationList,
    *,
    overwrite: bool = False,
) -> Path:
    """Atomically write a signed revocation list to ``path`` as JSON."""
    write_json(path, crl.model_dump(mode="json"), overwrite=overwrite)
    return path


def load_revocation_list(
    path: Path,
    *,
    secret_key: str | None = None,
    keyring: OverrideKeyring | None = None,
    require_verified: bool = True,
) -> SignedRevocationList:
    """Read a signed revocation list from disk and optionally verify its HMAC signature."""
    raw = read_json(path)
    crl = SignedRevocationList.model_validate(raw)
    if require_verified:
        if keyring is not None and keyring.key_for(crl.key_id) is None:
            raise ValueError(f"unknown revocation list key_id: {crl.key_id}")
        if not verify_revocation_list(crl, secret_key=secret_key, keyring=keyring):
            raise ValueError("invalid revocation list signature")
    return crl


def is_override_revoked(
    override: SignedCalibrationOverride,
    crl: SignedRevocationList,
) -> tuple[bool, str | None]:
    """Return ``(True, reason)`` if ``override`` or its ``key_id`` appears in ``crl``."""
    for entry in crl.entries:
        if (
            entry.target_type is RevocationTargetType.OVERRIDE_SHA256
            and entry.target_value == override.payload_sha256
        ):
            return True, entry.reason
        if (
            entry.target_type is RevocationTargetType.KEY_ID
            and override.key_id is not None
            and entry.target_value == override.key_id
        ):
            return True, entry.reason
    return False, None


def append_revocation_entry(
    crl: SignedRevocationList,
    entry: RevocationEntry,
    *,
    secret_key: str | None = None,
    keyring: OverrideKeyring | None = None,
    key_id: str | None = None,
    updated_utc: str | None = None,
) -> SignedRevocationList:
    """Append ``entry`` to ``crl`` (deduplicating by target) and re-sign."""
    filtered = [
        existing
        for existing in crl.entries
        if (existing.target_type, existing.target_value) != (entry.target_type, entry.target_value)
    ]
    filtered.append(entry)
    return sign_revocation_list(
        filtered,
        issuer=crl.issuer,
        secret_key=secret_key,
        keyring=keyring,
        key_id=key_id if key_id is not None else crl.key_id,
        updated_utc=updated_utc,
    )
