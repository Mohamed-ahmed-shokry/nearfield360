"""HMAC-SHA256 signed calibration override persistence and safe rig application."""

from __future__ import annotations

import hashlib
import hmac
import json
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from nearfield360.data.woodscape import CameraId
from nearfield360.geometry.rig import SurroundRig
from nearfield360.selfcal.compensation import apply_rotation_delta
from nearfield360.selfcal.models import RotationDelta
from nearfield360.utils.artifacts import read_json, write_json

OVERRIDE_SCHEMA_VERSION = "1.0"


class SignedCalibrationOverride(BaseModel):
    """Integrity-checked persistent calibration override for a vehicle surround rig."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: str = Field(default=OVERRIDE_SCHEMA_VERSION, min_length=1)
    vehicle_id: str = Field(..., min_length=1)
    created_utc: str = Field(..., min_length=1)
    deltas: dict[str, RotationDelta]
    payload_sha256: str = Field(..., min_length=64, max_length=64)
    hmac_sha256: str = Field(..., min_length=64, max_length=64)


def _canonical_payload_bytes(
    *,
    schema_version: str,
    vehicle_id: str,
    created_utc: str,
    deltas: Mapping[str, RotationDelta],
) -> bytes:
    payload = {
        "schema_version": schema_version,
        "vehicle_id": vehicle_id,
        "created_utc": created_utc,
        "deltas": {
            cam_key: delta.model_dump(mode="json") for cam_key, delta in sorted(deltas.items())
        },
    }
    return json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")


def sign_calibration_override(
    deltas: Mapping[CameraId, RotationDelta],
    *,
    vehicle_id: str,
    secret_key: str,
    created_utc: str | None = None,
) -> SignedCalibrationOverride:
    """Sign per-camera rotation deltas with canonical SHA-256 and HMAC-SHA256."""
    cleaned_vehicle_id = vehicle_id.strip()
    if not cleaned_vehicle_id:
        raise ValueError("vehicle_id must be a non-empty string")
    if not secret_key:
        raise ValueError("secret_key must be non-empty")

    timestamp = created_utc or datetime.now(UTC).isoformat().replace("+00:00", "Z")
    string_deltas = {cam_id.value: delta for cam_id, delta in deltas.items()}
    payload_bytes = _canonical_payload_bytes(
        schema_version=OVERRIDE_SCHEMA_VERSION,
        vehicle_id=cleaned_vehicle_id,
        created_utc=timestamp,
        deltas=string_deltas,
    )
    payload_sha256 = hashlib.sha256(payload_bytes).hexdigest()
    signature = hmac.new(secret_key.encode("utf-8"), payload_bytes, hashlib.sha256).hexdigest()

    return SignedCalibrationOverride(
        schema_version=OVERRIDE_SCHEMA_VERSION,
        vehicle_id=cleaned_vehicle_id,
        created_utc=timestamp,
        deltas=string_deltas,
        payload_sha256=payload_sha256,
        hmac_sha256=signature,
    )


def verify_calibration_override(
    override: SignedCalibrationOverride,
    *,
    secret_key: str,
) -> bool:
    """Verify canonical SHA-256 and HMAC-SHA256 in constant time."""
    if not secret_key:
        return False
    payload_bytes = _canonical_payload_bytes(
        schema_version=override.schema_version,
        vehicle_id=override.vehicle_id,
        created_utc=override.created_utc,
        deltas=override.deltas,
    )
    expected_sha256 = hashlib.sha256(payload_bytes).hexdigest()
    expected_hmac = hmac.new(secret_key.encode("utf-8"), payload_bytes, hashlib.sha256).hexdigest()
    sha_ok = hmac.compare_digest(override.payload_sha256, expected_sha256)
    hmac_ok = hmac.compare_digest(override.hmac_sha256, expected_hmac)
    return sha_ok and hmac_ok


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
    secret_key: str,
) -> SignedCalibrationOverride:
    """Read and cryptographically verify a signed calibration override from disk."""
    raw = read_json(path)
    override = SignedCalibrationOverride.model_validate(raw)
    if not verify_calibration_override(override, secret_key=secret_key):
        raise ValueError("invalid calibration override signature")
    return override


def apply_signed_override_to_rig(
    rig: SurroundRig,
    override: SignedCalibrationOverride,
    *,
    secret_key: str,
) -> SurroundRig:
    """Verify ``override`` and return a new rig with matching camera deltas applied."""
    if not verify_calibration_override(override, secret_key=secret_key):
        raise ValueError("invalid calibration override signature")
    updated = [
        apply_rotation_delta(cam, override.deltas[cam.name.value])
        if cam.name.value in override.deltas
        else cam
        for cam in rig
    ]
    return SurroundRig(updated)
