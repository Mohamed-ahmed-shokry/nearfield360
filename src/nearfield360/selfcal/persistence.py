"""HMAC-SHA256 signed calibration override persistence and safe rig application."""

from __future__ import annotations

import hashlib
import hmac
import json
import math
from collections.abc import Mapping
from datetime import UTC, datetime, timedelta
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, model_validator

from nearfield360.data.woodscape import CameraId
from nearfield360.geometry.rig import SurroundRig
from nearfield360.selfcal.compensation import apply_rotation_delta
from nearfield360.selfcal.models import RotationDelta
from nearfield360.selfcal.revocation import SignedRevocationList, is_override_revoked
from nearfield360.utils.artifacts import read_json, write_json

OVERRIDE_SCHEMA_VERSION = "1.0"


class OverrideKeyring(BaseModel):
    """Multi-key HMAC store supporting zero-downtime calibration override key rotation."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    active_key_id: str = Field(..., min_length=1)
    keys: dict[str, str] = Field(..., min_length=1)

    @model_validator(mode="after")
    def _validate_keyring(self) -> OverrideKeyring:
        for kid, secret in self.keys.items():
            if not kid.strip():
                raise ValueError("keyring key_id entries must be non-empty")
            if not secret:
                raise ValueError(f"keyring secret for key_id '{kid}' must be non-empty")
        if self.active_key_id not in self.keys:
            raise ValueError(f"active_key_id '{self.active_key_id}' is not present in keyring keys")
        return self

    @property
    def active_secret(self) -> str:
        """Return the secret material for ``active_key_id``."""
        return self.keys[self.active_key_id]

    def key_for(self, key_id: str | None) -> str | None:
        """Look up secret material by ``key_id``, defaulting to ``active_key_id`` when None."""
        resolved_id = self.active_key_id if key_id is None else key_id
        return self.keys.get(resolved_id)

    @classmethod
    def from_cli_spec(
        cls,
        spec: str,
        *,
        active_key_id: str | None = None,
    ) -> OverrideKeyring:
        """Parse a comma-separated ``id=secret,id2=secret2`` keyring specification."""
        entries: dict[str, str] = {}
        order: list[str] = []
        for raw_item in spec.split(","):
            item = raw_item.strip()
            if not item:
                continue
            if "=" not in item:
                raise ValueError("keyring entries must have 'key_id=secret' format")
            kid, secret = item.split("=", 1)
            kid = kid.strip()
            if not kid or not secret:
                raise ValueError("keyring entries must have non-empty key_id and secret")
            if kid in entries:
                raise ValueError(f"duplicate key_id '{kid}' in keyring specification")
            entries[kid] = secret
            order.append(kid)
        if not entries:
            raise ValueError("keyring specification must contain at least one key_id=secret entry")
        chosen_active = active_key_id or order[-1]
        return cls(active_key_id=chosen_active, keys=entries)


class SignedCalibrationOverride(BaseModel):
    """Integrity-checked persistent calibration override for a vehicle surround rig."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: str = Field(default=OVERRIDE_SCHEMA_VERSION, min_length=1)
    vehicle_id: str = Field(..., min_length=1)
    created_utc: str = Field(..., min_length=1)
    key_id: str | None = Field(default=None, min_length=1)
    expires_utc: str | None = Field(default=None, min_length=1)
    deltas: dict[str, RotationDelta]
    payload_sha256: str = Field(..., min_length=64, max_length=64)
    hmac_sha256: str = Field(..., min_length=64, max_length=64)


def _canonical_payload_bytes(
    *,
    schema_version: str,
    vehicle_id: str,
    created_utc: str,
    deltas: Mapping[str, RotationDelta],
    key_id: str | None = None,
    expires_utc: str | None = None,
) -> bytes:
    payload: dict[str, object] = {
        "schema_version": schema_version,
        "vehicle_id": vehicle_id,
        "created_utc": created_utc,
        "deltas": {
            cam_key: delta.model_dump(mode="json") for cam_key, delta in sorted(deltas.items())
        },
    }
    if key_id is not None:
        payload["key_id"] = key_id
    if expires_utc is not None:
        payload["expires_utc"] = expires_utc
    return json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")


def _parse_utc_timestamp(value: str) -> datetime:
    cleaned = value.strip()
    if cleaned.endswith("Z"):
        cleaned = f"{cleaned[:-1]}+00:00"
    parsed = datetime.fromisoformat(cleaned)
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=UTC)
    return parsed.astimezone(UTC)


def is_override_expired(
    override: SignedCalibrationOverride,
    *,
    now_utc: datetime | None = None,
) -> bool:
    """Return True when ``override.expires_utc`` is set and ``now_utc >= expires_utc``."""
    if override.expires_utc is None:
        return False
    now = datetime.now(UTC) if now_utc is None else now_utc.astimezone(UTC)
    expires = _parse_utc_timestamp(override.expires_utc)
    return now >= expires


def sign_calibration_override(
    deltas: Mapping[CameraId, RotationDelta],
    *,
    vehicle_id: str,
    secret_key: str | None = None,
    keyring: OverrideKeyring | None = None,
    key_id: str | None = None,
    created_utc: str | None = None,
    expires_utc: str | None = None,
    ttl_hours: float | None = None,
) -> SignedCalibrationOverride:
    """Sign per-camera rotation deltas with canonical SHA-256 and HMAC-SHA256."""
    cleaned_vehicle_id = vehicle_id.strip()
    if not cleaned_vehicle_id:
        raise ValueError("vehicle_id must be a non-empty string")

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

    created_dt = datetime.now(UTC) if created_utc is None else _parse_utc_timestamp(created_utc)
    timestamp = created_utc or created_dt.isoformat().replace("+00:00", "Z")

    resolved_expires = expires_utc
    if resolved_expires is None and ttl_hours is not None:
        if not math.isfinite(ttl_hours) or ttl_hours <= 0.0:
            raise ValueError("ttl_hours must be a positive finite duration")
        resolved_expires = (
            (created_dt + timedelta(hours=ttl_hours)).isoformat().replace("+00:00", "Z")
        )
    elif resolved_expires is not None:
        _parse_utc_timestamp(resolved_expires)

    string_deltas = {cam_id.value: delta for cam_id, delta in deltas.items()}
    payload_bytes = _canonical_payload_bytes(
        schema_version=OVERRIDE_SCHEMA_VERSION,
        vehicle_id=cleaned_vehicle_id,
        created_utc=timestamp,
        deltas=string_deltas,
        key_id=resolved_key_id,
        expires_utc=resolved_expires,
    )
    payload_sha256 = hashlib.sha256(payload_bytes).hexdigest()
    signature = hmac.new(resolved_secret.encode("utf-8"), payload_bytes, hashlib.sha256).hexdigest()

    return SignedCalibrationOverride(
        schema_version=OVERRIDE_SCHEMA_VERSION,
        vehicle_id=cleaned_vehicle_id,
        created_utc=timestamp,
        key_id=resolved_key_id,
        expires_utc=resolved_expires,
        deltas=string_deltas,
        payload_sha256=payload_sha256,
        hmac_sha256=signature,
    )


def _resolve_verification_secret(
    override: SignedCalibrationOverride,
    *,
    secret_key: str | None = None,
    keyring: OverrideKeyring | None = None,
) -> str | None:
    if keyring is not None:
        return keyring.key_for(override.key_id)
    if secret_key:
        return secret_key
    return None


def verify_calibration_override(
    override: SignedCalibrationOverride,
    *,
    secret_key: str | None = None,
    keyring: OverrideKeyring | None = None,
    now_utc: datetime | None = None,
    check_expiry: bool = True,
    revocation_list: SignedRevocationList | None = None,
) -> bool:
    """Verify canonical SHA-256, HMAC-SHA256, expiry, and revocation status in constant time."""
    resolved_secret = _resolve_verification_secret(override, secret_key=secret_key, keyring=keyring)
    if not resolved_secret:
        return False
    payload_bytes = _canonical_payload_bytes(
        schema_version=override.schema_version,
        vehicle_id=override.vehicle_id,
        created_utc=override.created_utc,
        deltas=override.deltas,
        key_id=override.key_id,
        expires_utc=override.expires_utc,
    )
    expected_sha256 = hashlib.sha256(payload_bytes).hexdigest()
    expected_hmac = hmac.new(
        resolved_secret.encode("utf-8"), payload_bytes, hashlib.sha256
    ).hexdigest()
    sha_ok = hmac.compare_digest(override.payload_sha256, expected_sha256)
    hmac_ok = hmac.compare_digest(override.hmac_sha256, expected_hmac)
    if not (sha_ok and hmac_ok):
        return False
    if check_expiry and is_override_expired(override, now_utc=now_utc):
        return False
    if revocation_list is not None:
        revoked, _ = is_override_revoked(override, revocation_list)
        if revoked:
            return False
    return True


def _assert_override_valid(
    override: SignedCalibrationOverride,
    *,
    secret_key: str | None = None,
    keyring: OverrideKeyring | None = None,
    now_utc: datetime | None = None,
    check_expiry: bool = True,
    revocation_list: SignedRevocationList | None = None,
) -> None:
    if keyring is not None and keyring.key_for(override.key_id) is None:
        raise ValueError(f"unknown calibration override key_id: {override.key_id}")
    if not verify_calibration_override(
        override,
        secret_key=secret_key,
        keyring=keyring,
        now_utc=now_utc,
        check_expiry=False,
    ):
        raise ValueError("invalid calibration override signature")
    if check_expiry and is_override_expired(override, now_utc=now_utc):
        raise ValueError(f"calibration override has expired ({override.expires_utc})")
    if revocation_list is not None:
        revoked, reason = is_override_revoked(override, revocation_list)
        if revoked:
            raise ValueError(f"calibration override has been revoked ({reason})")


def save_signed_override(
    path: Path,
    override: SignedCalibrationOverride,
    *,
    overwrite: bool = False,
) -> Path:
    """Atomically write a signed calibration override to ``path`` as JSON."""
    write_json(path, override.model_dump(mode="json"), overwrite=overwrite)
    return path


def load_signed_override(
    path: Path,
    *,
    secret_key: str | None = None,
    keyring: OverrideKeyring | None = None,
    now_utc: datetime | None = None,
    check_expiry: bool = True,
    revocation_list: SignedRevocationList | None = None,
) -> SignedCalibrationOverride:
    """Read and cryptographically verify a signed calibration override from disk."""
    raw = read_json(path)
    override = SignedCalibrationOverride.model_validate(raw)
    _assert_override_valid(
        override,
        secret_key=secret_key,
        keyring=keyring,
        now_utc=now_utc,
        check_expiry=check_expiry,
        revocation_list=revocation_list,
    )
    return override


def apply_signed_override_to_rig(
    rig: SurroundRig,
    override: SignedCalibrationOverride,
    *,
    secret_key: str | None = None,
    keyring: OverrideKeyring | None = None,
    now_utc: datetime | None = None,
    check_expiry: bool = True,
    revocation_list: SignedRevocationList | None = None,
) -> SurroundRig:
    """Verify ``override`` and return a new rig with matching camera deltas applied."""
    _assert_override_valid(
        override,
        secret_key=secret_key,
        keyring=keyring,
        now_utc=now_utc,
        check_expiry=check_expiry,
        revocation_list=revocation_list,
    )
    updated = [
        apply_rotation_delta(cam, override.deltas[cam.name.value])
        if cam.name.value in override.deltas
        else cam
        for cam in rig
    ]
    return SurroundRig(updated)


def rotate_signed_override(
    override: SignedCalibrationOverride,
    *,
    keyring: OverrideKeyring,
    ttl_hours: float | None = None,
    expires_utc: str | None = None,
    now_utc: datetime | None = None,
    check_expiry: bool = True,
    revocation_list: SignedRevocationList | None = None,
) -> SignedCalibrationOverride:
    """Verify ``override`` against ``keyring`` and re-sign it with ``keyring.active_key_id``."""
    _assert_override_valid(
        override,
        keyring=keyring,
        now_utc=now_utc,
        check_expiry=check_expiry,
        revocation_list=revocation_list,
    )
    deltas = {CameraId(cam_key): delta for cam_key, delta in override.deltas.items()}
    now_iso = (
        None if now_utc is None else now_utc.astimezone(UTC).isoformat().replace("+00:00", "Z")
    )
    resolved_expires = (
        expires_utc
        if expires_utc is not None
        else (None if ttl_hours is not None else override.expires_utc)
    )
    return sign_calibration_override(
        deltas,
        vehicle_id=override.vehicle_id,
        keyring=keyring,
        key_id=keyring.active_key_id,
        created_utc=now_iso,
        expires_utc=resolved_expires,
        ttl_hours=ttl_hours,
    )
