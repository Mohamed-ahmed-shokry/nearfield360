"""Unit tests for HMAC-SHA256 signed calibration override persistence."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from nearfield360.data.woodscape import CameraId
from nearfield360.selfcal.crossview import (
    check_crossview_consistency,
    demo_four_camera_rig,
    synthesize_crossview_correspondences,
)
from nearfield360.selfcal.models import RotationDelta
from nearfield360.selfcal.persistence import (
    apply_signed_override_to_rig,
    load_signed_override,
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
