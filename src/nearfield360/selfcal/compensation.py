"""Atomic online extrinsic compensation for CalibratedCamera and SurroundRig with rollback."""

from __future__ import annotations

from collections.abc import Mapping
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field

from nearfield360.config import SelfCalConfig
from nearfield360.data.woodscape import CameraId
from nearfield360.geometry.camera import CalibratedCamera
from nearfield360.geometry.rig import SurroundRig
from nearfield360.geometry.transforms import RigidTransform
from nearfield360.selfcal.models import DriftReport, DriftStatus, RotationDelta


class CompensationDecision(StrEnum):
    """Outcome of evaluating a DriftReport for online extrinsic write-back."""

    SKIPPED_BELOW_THRESHOLD = "SKIPPED_BELOW_THRESHOLD"
    SKIPPED_INSUFFICIENT_UPDATES = "SKIPPED_INSUFFICIENT_UPDATES"
    REJECTED_EXCEEDS_SAFETY_CAP = "REJECTED_EXCEEDS_SAFETY_CAP"
    REJECTED_UNTRUSTED_OR_FAULT = "REJECTED_UNTRUSTED_OR_FAULT"
    APPLIED = "APPLIED"
    PRELOADED = "PRELOADED"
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


class ExtrinsicCompensationManager:
    """Safely applies smoothed drift deltas to a SurroundRig with instant factory rollback.

    Keeps an immutable snapshot of every factory ``CalibratedCamera``. Updates
    always compose against the factory camera (never accumulating drift on top
    of prior compensations) and are gated by status, update count, recalibrate
    threshold, and ``max_compensation_deg``.
    """

    def __init__(self, factory_rig: SurroundRig, config: SelfCalConfig | None = None) -> None:
        self.config = config or SelfCalConfig()
        self._factory_cameras: dict[CameraId, CalibratedCamera] = {
            cam.name: cam for cam in factory_rig
        }
        self._active_cameras: dict[CameraId, CalibratedCamera] = dict(self._factory_cameras)
        self._applied_deltas: dict[CameraId, RotationDelta] = {
            cid: RotationDelta() for cid in self._factory_cameras
        }
        self._history: list[CompensationRecord] = []

    @property
    def active_rig(self) -> SurroundRig:
        """Return a SurroundRig containing the currently active (compensated) cameras."""
        return SurroundRig(tuple(self._active_cameras.values()))

    @property
    def history(self) -> tuple[CompensationRecord, ...]:
        """Immutable audit log of all compensation and rollback decisions."""
        return tuple(self._history)

    def active_camera(self, camera_id: CameraId) -> CalibratedCamera:
        """Return the currently active camera for ``camera_id``."""
        if camera_id not in self._active_cameras:
            raise KeyError(f"camera {camera_id.value} is not present in the rig")
        return self._active_cameras[camera_id]

    def applied_delta(self, camera_id: CameraId) -> RotationDelta:
        """Return the currently applied RotationDelta for ``camera_id``."""
        if camera_id not in self._applied_deltas:
            raise KeyError(f"camera {camera_id.value} is not present in the rig")
        return self._applied_deltas[camera_id]

    def applied_deltas(self) -> dict[CameraId, RotationDelta]:
        """Return a shallow copy of all currently applied per-camera rotation deltas."""
        return dict(self._applied_deltas)

    def evaluate_and_apply(self, report: DriftReport) -> CompensationRecord:
        """Gate ``report`` against safety limits and atomically update the active rig if valid."""
        cid = report.camera_id
        if cid not in self._factory_cameras:
            raise KeyError(f"camera {cid.value} is not present in the rig")
        previous = self._applied_deltas[cid]

        if report.status in {DriftStatus.FAULT, DriftStatus.UNOBSERVABLE}:
            record = CompensationRecord(
                camera_id=cid,
                decision=CompensationDecision.REJECTED_UNTRUSTED_OR_FAULT,
                applied_delta=previous,
                previous_delta=previous,
                magnitude_deg=report.magnitude_deg,
                reason=f"refused compensation in status {report.status.value}",
            )
            self._history.append(record)
            return record

        if report.accepted_updates < self.config.min_updates_to_apply:
            record = CompensationRecord(
                camera_id=cid,
                decision=CompensationDecision.SKIPPED_INSUFFICIENT_UPDATES,
                applied_delta=previous,
                previous_delta=previous,
                magnitude_deg=report.magnitude_deg,
                reason=(
                    f"need >= {self.config.min_updates_to_apply} accepted updates, "
                    f"got {report.accepted_updates}"
                ),
            )
            self._history.append(record)
            return record

        if report.magnitude_deg < self.config.recalibrate_deg:
            record = CompensationRecord(
                camera_id=cid,
                decision=CompensationDecision.SKIPPED_BELOW_THRESHOLD,
                applied_delta=previous,
                previous_delta=previous,
                magnitude_deg=report.magnitude_deg,
                reason=(
                    f"drift {report.magnitude_deg:.3f} deg below recalibrate threshold "
                    f"{self.config.recalibrate_deg:.3f} deg"
                ),
            )
            self._history.append(record)
            return record

        if report.magnitude_deg > self.config.max_compensation_deg:
            record = CompensationRecord(
                camera_id=cid,
                decision=CompensationDecision.REJECTED_EXCEEDS_SAFETY_CAP,
                applied_delta=previous,
                previous_delta=previous,
                magnitude_deg=report.magnitude_deg,
                reason=(
                    f"drift {report.magnitude_deg:.3f} deg exceeds safety cap "
                    f"{self.config.max_compensation_deg:.3f} deg"
                ),
            )
            self._history.append(record)
            return record

        compensated = apply_rotation_delta(self._factory_cameras[cid], report.smoothed_delta)
        self._active_cameras[cid] = compensated
        self._applied_deltas[cid] = report.smoothed_delta
        record = CompensationRecord(
            camera_id=cid,
            decision=CompensationDecision.APPLIED,
            applied_delta=report.smoothed_delta,
            previous_delta=previous,
            magnitude_deg=report.magnitude_deg,
            reason="applied smoothed extrinsic compensation against factory calibration",
        )
        self._history.append(record)
        return record

    def preload_deltas(
        self,
        deltas: Mapping[CameraId, RotationDelta],
        *,
        reason: str = "preloaded verified signed calibration override",
    ) -> list[CompensationRecord]:
        """Atomically preload verified per-camera deltas against factory calibration.

        Validates every matching delta against ``config.max_compensation_deg`` before
        mutating active cameras so rollback to immutable factory extrinsics remains intact.
        """
        validated: list[tuple[CameraId, RotationDelta, float]] = []
        for cid, delta in deltas.items():
            if cid not in self._factory_cameras or delta == RotationDelta():
                continue
            magnitude = delta.magnitude_deg
            if magnitude > self.config.max_compensation_deg:
                raise ValueError(
                    f"preloaded delta for {cid.value} ({magnitude:.3f} deg) exceeds safety cap "
                    f"{self.config.max_compensation_deg:.3f} deg"
                )
            validated.append((cid, delta, magnitude))

        records: list[CompensationRecord] = []
        for cid, delta, magnitude in validated:
            previous = self._applied_deltas[cid]
            self._active_cameras[cid] = apply_rotation_delta(self._factory_cameras[cid], delta)
            self._applied_deltas[cid] = delta
            record = CompensationRecord(
                camera_id=cid,
                decision=CompensationDecision.PRELOADED,
                applied_delta=delta,
                previous_delta=previous,
                magnitude_deg=magnitude,
                reason=reason,
            )
            self._history.append(record)
            records.append(record)
        return records

    def rollback(
        self, camera_id: CameraId, *, reason: str = "factory rollback"
    ) -> CompensationRecord:
        """Atomically restore ``camera_id`` to its immutable factory calibration."""
        if camera_id not in self._factory_cameras:
            raise KeyError(f"camera {camera_id.value} is not present in the rig")
        previous = self._applied_deltas[camera_id]
        self._active_cameras[camera_id] = self._factory_cameras[camera_id]
        self._applied_deltas[camera_id] = RotationDelta()
        record = CompensationRecord(
            camera_id=camera_id,
            decision=CompensationDecision.ROLLED_BACK,
            applied_delta=RotationDelta(),
            previous_delta=previous,
            magnitude_deg=0.0,
            reason=reason,
        )
        self._history.append(record)
        return record
