"""Unit tests for HMAC-SHA256 signed calibration override persistence."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pytest
from pydantic import ValidationError

from nearfield360.data.woodscape import CameraId
from nearfield360.selfcal.crossview import (
    check_crossview_consistency,
    demo_four_camera_rig,
    synthesize_crossview_correspondences,
)
from nearfield360.selfcal.models import RotationDelta
from nearfield360.selfcal.persistence import (
    OverrideKeyring,
    apply_signed_override_to_rig,
    is_override_expired,
    load_signed_override,
    rotate_signed_override,
    save_signed_override,
    sign_calibration_override,
    verify_calibration_override,
)
from nearfield360.utils.artifacts import ArtifactError

TEST_SIGNING_MATERIAL = "unit-test-selfcal-hmac-material"
WRONG_SIGNING_MATERIAL = "other-test-selfcal-hmac-material"


def test_sign_save_load_round_trip(tmp_path: Path) -> None:
    deltas = {
        CameraId.FRONT: RotationDelta.from_degrees(pitch=1.2, roll=-0.25, yaw=0.1),
        CameraId.MIRROR_LEFT: RotationDelta.from_degrees(pitch=-0.3),
    }
    signed = sign_calibration_override(
        deltas,
        vehicle_id="AVP-VEH-042",
        secret_key=TEST_SIGNING_MATERIAL,
        created_utc="2026-12-07T12:00:00Z",
    )
    assert verify_calibration_override(signed, secret_key=TEST_SIGNING_MATERIAL) is True

    out_path = tmp_path / "override.json"
    save_signed_override(out_path, signed)
    loaded = load_signed_override(out_path, secret_key=TEST_SIGNING_MATERIAL)
    assert loaded == signed

    with pytest.raises(ArtifactError):
        save_signed_override(out_path, signed, overwrite=False)
    save_signed_override(out_path, signed, overwrite=True)


def test_tamper_detection_on_disk_and_in_memory(tmp_path: Path) -> None:
    signed = sign_calibration_override(
        {CameraId.FRONT: RotationDelta.from_degrees(pitch=1.0)},
        vehicle_id="AVP-VEH-001",
        secret_key=TEST_SIGNING_MATERIAL,
    )
    out_path = tmp_path / "override.json"
    save_signed_override(out_path, signed)

    # Tamper with stored delta on disk
    raw = json.loads(out_path.read_text(encoding="utf-8"))
    raw["deltas"]["FV"]["pitch_rad"] += 0.01
    out_path.write_text(json.dumps(raw), encoding="utf-8")

    with pytest.raises(ValueError, match="invalid calibration override signature"):
        load_signed_override(out_path, secret_key=TEST_SIGNING_MATERIAL)

    # In-memory metadata tampering
    tampered_vehicle = signed.model_copy(update={"vehicle_id": "AVP-VEH-999"})
    tampered_time = signed.model_copy(update={"created_utc": "2099-01-01T00:00:00Z"})
    assert verify_calibration_override(tampered_vehicle, secret_key=TEST_SIGNING_MATERIAL) is False
    assert verify_calibration_override(tampered_time, secret_key=TEST_SIGNING_MATERIAL) is False
    assert verify_calibration_override(signed, secret_key=WRONG_SIGNING_MATERIAL) is False
    assert verify_calibration_override(signed, secret_key="") is False


def test_apply_signed_override_to_rig_restores_consistency_and_rejects_tampering() -> None:
    rig = demo_four_camera_rig()
    drift = RotationDelta.from_degrees(pitch=1.5)
    corr = synthesize_crossview_correspondences(
        rig,
        drifted_deltas={CameraId.FRONT: drift},
        points_per_pair=12,
        pixel_noise_px=0.2,
        seed=5,
    )
    assert check_crossview_consistency(rig, corr, threshold_m=0.15).overall_consistent is False

    signed = sign_calibration_override(
        {CameraId.FRONT: drift},
        vehicle_id="AVP-VEH-007",
        secret_key=TEST_SIGNING_MATERIAL,
    )
    updated_rig = apply_signed_override_to_rig(rig, signed, secret_key=TEST_SIGNING_MATERIAL)
    assert (
        check_crossview_consistency(updated_rig, corr, threshold_m=0.15).overall_consistent is True
    )
    # Non-overridden camera remains identical
    assert np.allclose(
        updated_rig.get(CameraId.REAR).camera_to_vehicle.rotation,
        rig.get(CameraId.REAR).camera_to_vehicle.rotation,
    )

    with pytest.raises(ValueError, match="invalid calibration override signature"):
        apply_signed_override_to_rig(rig, signed, secret_key=WRONG_SIGNING_MATERIAL)


def test_sign_validation_rejects_empty_vehicle_id_or_secret() -> None:
    delta = {CameraId.FRONT: RotationDelta.from_degrees(pitch=0.5)}
    with pytest.raises(ValueError, match="vehicle_id"):
        sign_calibration_override(delta, vehicle_id="   ", secret_key=TEST_SIGNING_MATERIAL)
    with pytest.raises(ValueError, match="secret_key"):
        sign_calibration_override(delta, vehicle_id="AVP-1", secret_key="")


def test_override_keyring_validation_and_cli_spec_parsing() -> None:
    ring = OverrideKeyring.from_cli_spec(f"k1={TEST_SIGNING_MATERIAL}, k2={WRONG_SIGNING_MATERIAL}")
    assert ring.active_key_id == "k2"
    assert ring.active_secret == WRONG_SIGNING_MATERIAL
    assert ring.key_for("k1") == TEST_SIGNING_MATERIAL
    assert ring.key_for(None) == WRONG_SIGNING_MATERIAL
    assert ring.key_for("missing") is None

    ring_explicit = OverrideKeyring.from_cli_spec(
        f"k1={TEST_SIGNING_MATERIAL},k2={WRONG_SIGNING_MATERIAL},", active_key_id="k1"
    )
    assert ring_explicit.active_key_id == "k1"

    with pytest.raises(ValueError, match="key_id=secret"):
        OverrideKeyring.from_cli_spec("bad-entry-without-equals")
    with pytest.raises(ValueError, match="non-empty"):
        OverrideKeyring.from_cli_spec("k1=")
    with pytest.raises(ValueError, match="duplicate"):
        OverrideKeyring.from_cli_spec("k1=a,k1=b")
    with pytest.raises(ValueError, match="at least one"):
        OverrideKeyring.from_cli_spec(" , ")
    with pytest.raises(ValidationError, match="non-empty"):
        OverrideKeyring(active_key_id="k1", keys={"   ": "sec", "k1": "sec"})
    with pytest.raises(ValidationError, match="must be non-empty"):
        OverrideKeyring(active_key_id="k1", keys={"k1": ""})
    with pytest.raises(ValidationError, match="not present"):
        OverrideKeyring(active_key_id="k9", keys={"k1": "sec"})


def test_keyring_signing_expiry_enforcement_and_rotation(tmp_path: Path) -> None:
    created = datetime(2026, 12, 16, 10, 0, 0, tzinfo=UTC)
    created_iso = created.isoformat().replace("+00:00", "Z")
    ring_v1 = OverrideKeyring(active_key_id="k1", keys={"k1": TEST_SIGNING_MATERIAL})
    ring_both = OverrideKeyring(
        active_key_id="k2",
        keys={"k1": TEST_SIGNING_MATERIAL, "k2": WRONG_SIGNING_MATERIAL},
    )
    ring_v2_only = OverrideKeyring(active_key_id="k2", keys={"k2": WRONG_SIGNING_MATERIAL})

    deltas = {CameraId.FRONT: RotationDelta.from_degrees(pitch=1.1)}
    signed = sign_calibration_override(
        deltas,
        vehicle_id="AVP-VEH-099",
        keyring=ring_v1,
        created_utc=created_iso,
        ttl_hours=24.0,
    )
    assert signed.key_id == "k1"
    assert signed.expires_utc == "2026-12-17T10:00:00Z"

    # Valid before expiry with dual-key ring
    assert is_override_expired(signed, now_utc=created + timedelta(hours=12)) is False
    assert (
        verify_calibration_override(
            signed, keyring=ring_both, now_utc=created + timedelta(hours=12)
        )
        is True
    )
    # Tampering with key_id or expires_utc invalidates signature
    assert (
        verify_calibration_override(
            signed.model_copy(update={"key_id": "k2"}),
            keyring=ring_both,
            now_utc=created,
        )
        is False
    )
    assert (
        verify_calibration_override(
            signed.model_copy(update={"expires_utc": "2099-01-01T00:00:00Z"}),
            keyring=ring_both,
            now_utc=created,
        )
        is False
    )

    # Expired fails closed unless check_expiry=False
    after_expiry = created + timedelta(hours=25)
    assert is_override_expired(signed, now_utc=after_expiry) is True
    assert verify_calibration_override(signed, keyring=ring_both, now_utc=after_expiry) is False
    assert (
        verify_calibration_override(
            signed, keyring=ring_both, now_utc=after_expiry, check_expiry=False
        )
        is True
    )

    out_path = tmp_path / "k1_override.json"
    save_signed_override(out_path, signed)
    with pytest.raises(ValueError, match="expired"):
        load_signed_override(out_path, keyring=ring_both, now_utc=after_expiry)
    with pytest.raises(ValueError, match="unknown calibration override key_id"):
        load_signed_override(out_path, keyring=ring_v2_only, now_utc=created)

    # Rotate k1 -> k2 with fresh 48h TTL
    rotated = rotate_signed_override(
        signed,
        keyring=ring_both,
        ttl_hours=48.0,
        now_utc=created + timedelta(hours=1),
    )
    assert rotated.key_id == "k2"
    assert rotated.deltas == signed.deltas
    assert rotated.expires_utc == "2026-12-18T11:00:00Z"
    assert (
        verify_calibration_override(
            rotated, keyring=ring_v2_only, now_utc=created + timedelta(hours=2)
        )
        is True
    )

    # Sign validation edge cases
    with pytest.raises(ValueError, match="not present in keyring"):
        sign_calibration_override(deltas, vehicle_id="AVP-1", keyring=ring_v1, key_id="missing")
    with pytest.raises(ValueError, match="key_id must be a non-empty"):
        sign_calibration_override(
            deltas, vehicle_id="AVP-1", secret_key=TEST_SIGNING_MATERIAL, key_id="   "
        )
    with pytest.raises(ValueError, match="ttl_hours"):
        sign_calibration_override(
            deltas, vehicle_id="AVP-1", secret_key=TEST_SIGNING_MATERIAL, ttl_hours=0.0
        )
    # Explicit expires_utc without Z suffix (naive UTC) is accepted
    explicit = sign_calibration_override(
        deltas,
        vehicle_id="AVP-1",
        secret_key=TEST_SIGNING_MATERIAL,
        expires_utc="2026-12-20T00:00:00",
    )
    assert is_override_expired(explicit, now_utc=created) is False


def test_revocation_list_blocks_verify_load_apply_and_rotate(tmp_path: Path) -> None:
    from nearfield360.selfcal.revocation import (
        RevocationEntry,
        RevocationTargetType,
        sign_revocation_list,
    )

    ring = OverrideKeyring(
        active_key_id="k2",
        keys={"k1": TEST_SIGNING_MATERIAL, "k2": WRONG_SIGNING_MATERIAL},
    )
    deltas = {CameraId.FRONT: RotationDelta.from_degrees(pitch=0.6)}
    signed = sign_calibration_override(
        deltas,
        vehicle_id="AVP-REV-1",
        keyring=ring,
        key_id="k1",
    )
    clean_crl = sign_revocation_list([], keyring=ring)
    assert verify_calibration_override(signed, keyring=ring, revocation_list=clean_crl) is True

    revoked_crl = sign_revocation_list(
        [
            RevocationEntry(
                target_type=RevocationTargetType.OVERRIDE_SHA256,
                target_value=signed.payload_sha256,
                reason="recalled override",
                revoked_utc="2026-12-26T10:00:00Z",
            )
        ],
        keyring=ring,
    )
    assert verify_calibration_override(signed, keyring=ring, revocation_list=revoked_crl) is False

    override_path = tmp_path / "revoked.json"
    save_signed_override(override_path, signed)
    with pytest.raises(ValueError, match="revoked"):
        load_signed_override(override_path, keyring=ring, revocation_list=revoked_crl)

    rig = demo_four_camera_rig()
    with pytest.raises(ValueError, match="revoked"):
        apply_signed_override_to_rig(rig, signed, keyring=ring, revocation_list=revoked_crl)

    with pytest.raises(ValueError, match="revoked"):
        rotate_signed_override(signed, keyring=ring, revocation_list=revoked_crl)
