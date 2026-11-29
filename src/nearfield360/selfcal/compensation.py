"""Atomic online extrinsic compensation for CalibratedCamera and SurroundRig with rollback."""

from __future__ import annotations

from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field

from nearfield360.data.woodscape import CameraId
from nearfield360.geometry.camera import CalibratedCamera
from nearfield360.geometry.transforms import RigidTransform
from nearfield360.selfcal.models import RotationDelta


class CompensationDecision(StrEnum):
    """Outcome of evaluating a DriftReport for online extrinsic write-back."""

    SKIPPED_BELOW_THRESHOLD = "SKIPPED_BELOW_THRESHOLD"
    SKIPPED_INSUFFICIENT_UPDATES = "SKIPPED_INSUFFICIENT_UPDATES"
    REJECTED_EXCEEDS_SAFETY_CAP = "REJECTED_EXCEEDS_SAFETY_CAP"
    REJECTED_UNTRUSTED_OR_FAULT = "REJECTED_UNTRUSTED_OR_FAULT"
    APPLIED = "APPLIED"
    ROLLED_BACK = "ROLLED_BACK"


class CompensationRecord(BaseModel):
    """Immutable audit record of one extrinsic compensation or rollback event."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    camera_id: CameraId
    decision: CompensationDecision
    applied_delta: RotationDelta
    previous_delta: RotationDelta
    magnitude_deg: float = Field(..., ge=0.0, allow_inf_nan=False)
    reason: str = ""


def apply_rotation_delta(camera: CalibratedCamera, delta: RotationDelta) -> CalibratedCamera:
    """Return a new CalibratedCamera whose vehicle-frame rays are rotated by ``delta``.

    Left-composes ``R(delta)`` onto ``camera.camera_to_vehicle.rotation`` while
    preserving the factory translation and fisheye intrinsics unchanged.
    """
    rotated = delta.matrix() @ camera.camera_to_vehicle.rotation
    compensated_transform = RigidTransform(
        rotation=rotated,
        translation=camera.camera_to_vehicle.translation,
    )
    return CalibratedCamera(
        name=camera.name,
        model=camera.model,
        camera_to_vehicle=compensated_transform,
    )
