"""Signed calibration override revocation lists (CRL) for UN R155 key and override revocation."""

from __future__ import annotations

from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field, model_validator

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
