"""Tests for atomic online extrinsic compensation and factory rollback protection."""

from __future__ import annotations

import numpy as np
import pytest

from nearfield360.config import SelfCalConfig
from nearfield360.data.woodscape import CameraId
from nearfield360.geometry.ground import intersect_ground
from nearfield360.geometry.rig import SurroundRig
from nearfield360.selfcal.compensation import (
    CompensationDecision,
    CompensationRecord,
    ExtrinsicCompensationManager,
    apply_rotation_delta,
)
from nearfield360.selfcal.models import DriftReport, DriftStatus, RotationDelta
from nearfield360.selfcal.scene import (
    demo_fisheye_camera,
    demo_parking_aisle_map,
    demo_parking_aisle_polylines,
    synthesize_pixel_detections,
)


def _report(
    camera: CameraId,
    pitch_deg: float,
    *,
    status: DriftStatus,
    accepted: int = 5,
) -> DriftReport:
    delta = RotationDelta.from_degrees(pitch=pitch_deg)
    return DriftReport(
        camera_id=camera,
        status=status,
        smoothed_delta=delta,
        magnitude_deg=delta.magnitude_deg,
        accepted_updates=accepted,
        rejected_updates=0,
    )


def test_apply_rotation_delta_matches_rotated_rays_and_collapses_ground_error() -> None:
    factory = demo_fisheye_camera(CameraId.FRONT)
    truth = RotationDelta.from_degrees(roll=0.6, pitch=-1.0, yaw=0.4)
    pixels = synthesize_pixel_detections(
        factory,
        demo_parking_aisle_polylines(),
        truth,
        points_per_segment=10,
        pixel_noise_px=0.0,
        seed=0,
    )

    compensated = apply_rotation_delta(factory, truth)

    np.testing.assert_allclose(
        compensated.camera_to_vehicle.translation, factory.camera_to_vehicle.translation
    )
    nominal_rays = factory.pixel_rays_vehicle(pixels)
    comp_rays = compensated.pixel_rays_vehicle(pixels)
    np.testing.assert_allclose(
        comp_rays.directions, nominal_rays.directions @ truth.matrix().T, atol=1e-12
    )

    pmap = demo_parking_aisle_map()
    before_ground = intersect_ground(nominal_rays.origins, nominal_rays.directions)
    after_ground = intersect_ground(comp_rays.origins, comp_rays.directions)
    rms_before = float(np.sqrt(np.mean(pmap.nearest(before_ground.points[:, :2]).distances ** 2)))
    rms_after = float(np.sqrt(np.mean(pmap.nearest(after_ground.points[:, :2]).distances ** 2)))
    assert rms_before > 0.25
    assert rms_after < 1e-4


def test_manager_gates_fault_insufficient_updates_below_threshold_and_safety_cap() -> None:
    rig = SurroundRig([demo_fisheye_camera(CameraId.FRONT)])
    manager = ExtrinsicCompensationManager(rig, SelfCalConfig())

    fault = manager.evaluate_and_apply(
        _report(CameraId.FRONT, 3.5, status=DriftStatus.FAULT, accepted=5)
    )
    unobs = manager.evaluate_and_apply(
        _report(CameraId.FRONT, 0.0, status=DriftStatus.UNOBSERVABLE, accepted=0)
    )
    few = manager.evaluate_and_apply(
        _report(CameraId.FRONT, 1.2, status=DriftStatus.RECALIBRATE, accepted=2)
    )
    small = manager.evaluate_and_apply(
        _report(CameraId.FRONT, 0.5, status=DriftStatus.WARNING, accepted=5)
    )
    capped = manager.evaluate_and_apply(
        _report(CameraId.FRONT, 2.8, status=DriftStatus.RECALIBRATE, accepted=5)
    )

    assert fault.decision is CompensationDecision.REJECTED_UNTRUSTED_OR_FAULT
    assert unobs.decision is CompensationDecision.REJECTED_UNTRUSTED_OR_FAULT
    assert few.decision is CompensationDecision.SKIPPED_INSUFFICIENT_UPDATES
    assert small.decision is CompensationDecision.SKIPPED_BELOW_THRESHOLD
    assert capped.decision is CompensationDecision.REJECTED_EXCEEDS_SAFETY_CAP
    assert manager.applied_delta(CameraId.FRONT) == RotationDelta()
    assert len(manager.history) == 5


def test_manager_applies_atomically_and_rolls_back_to_factory_extrinsics() -> None:
    factory_cam = demo_fisheye_camera(CameraId.FRONT)
    manager = ExtrinsicCompensationManager(SurroundRig([factory_cam]))
    report = _report(CameraId.FRONT, 1.4, status=DriftStatus.RECALIBRATE, accepted=4)

    applied = manager.evaluate_and_apply(report)

    assert applied.decision is CompensationDecision.APPLIED
    assert applied.applied_delta == report.smoothed_delta
    assert CompensationRecord.model_validate_json(applied.model_dump_json()) == applied
    active_rot = manager.active_rig.get(CameraId.FRONT).camera_to_vehicle.rotation
    expected_rot = report.smoothed_delta.matrix() @ factory_cam.camera_to_vehicle.rotation
    np.testing.assert_allclose(active_rot, expected_rot, atol=1e-12)

    rolled = manager.rollback(CameraId.FRONT, reason="post-check failed")

    assert rolled.decision is CompensationDecision.ROLLED_BACK
    assert rolled.previous_delta == report.smoothed_delta
    assert manager.applied_delta(CameraId.FRONT) == RotationDelta()
    np.testing.assert_allclose(
        manager.active_camera(CameraId.FRONT).camera_to_vehicle.rotation,
        factory_cam.camera_to_vehicle.rotation,
        atol=1e-12,
    )


def test_manager_rejects_unknown_camera_id() -> None:
    manager = ExtrinsicCompensationManager(SurroundRig([demo_fisheye_camera(CameraId.FRONT)]))

    with pytest.raises(KeyError, match="RV"):
        manager.active_camera(CameraId.REAR)
    with pytest.raises(KeyError, match="RV"):
        manager.applied_delta(CameraId.REAR)
    with pytest.raises(KeyError, match="RV"):
        manager.evaluate_and_apply(_report(CameraId.REAR, 1.2, status=DriftStatus.RECALIBRATE))
    with pytest.raises(KeyError, match="RV"):
        manager.rollback(CameraId.REAR)


def test_manager_preload_deltas_applies_validates_cap_and_rolls_back() -> None:
    front_cam = demo_fisheye_camera(CameraId.FRONT)
    rear_cam = demo_fisheye_camera(CameraId.REAR)
    manager = ExtrinsicCompensationManager(SurroundRig([front_cam, rear_cam]))

    # Exceeding max_compensation_deg (2.5 deg) must reject atomically with no state mutation
    with pytest.raises(ValueError, match="exceeds safety cap"):
        manager.preload_deltas(
            {
                CameraId.FRONT: RotationDelta.from_degrees(pitch=1.0),
                CameraId.REAR: RotationDelta.from_degrees(yaw=2.9),
            }
        )
    assert manager.applied_deltas() == {
        CameraId.FRONT: RotationDelta(),
        CameraId.REAR: RotationDelta(),
    }
    assert manager.history == ()

    # Valid preload ignores unknown cameras and zero deltas, applies matching non-zero delta
    delta_fv = RotationDelta.from_degrees(pitch=1.2)
    records = manager.preload_deltas(
        {
            CameraId.FRONT: delta_fv,
            CameraId.REAR: RotationDelta(),
            CameraId.MIRROR_LEFT: RotationDelta.from_degrees(yaw=0.5),
        }
    )
    assert len(records) == 1
    assert records[0].camera_id is CameraId.FRONT
    assert records[0].decision is CompensationDecision.PRELOADED
    assert records[0].applied_delta == delta_fv
    assert manager.applied_deltas()[CameraId.FRONT] == delta_fv
    assert manager.applied_deltas()[CameraId.REAR] == RotationDelta()

    # Rollback still restores immutable factory extrinsics
    manager.rollback(CameraId.FRONT, reason="reset preloaded delta")
    np.testing.assert_allclose(
        manager.active_camera(CameraId.FRONT).camera_to_vehicle.rotation,
        front_cam.camera_to_vehicle.rotation,
        atol=1e-12,
    )
