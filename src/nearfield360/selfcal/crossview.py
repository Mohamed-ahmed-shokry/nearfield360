"""Multi-camera cross-view extrinsic consistency checking across overlapping surround views."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from nearfield360.data.woodscape import CameraId
from nearfield360.geometry.ground import intersect_ground
from nearfield360.geometry.rig import SurroundRig

ADJACENT_CAMERA_PAIRS: tuple[tuple[CameraId, CameraId], ...] = (
    (CameraId.FRONT, CameraId.MIRROR_LEFT),
    (CameraId.FRONT, CameraId.MIRROR_RIGHT),
    (CameraId.REAR, CameraId.MIRROR_LEFT),
    (CameraId.REAR, CameraId.MIRROR_RIGHT),
)


class CrossViewPairResult(BaseModel):
    """Ground-plane reprojection consistency metrics for one adjacent camera pair."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    camera_a: CameraId
    camera_b: CameraId
    num_correspondences: int = Field(..., ge=0)
    rms_discrepancy_m: float = Field(..., ge=0.0, allow_inf_nan=False)
    max_discrepancy_m: float = Field(..., ge=0.0, allow_inf_nan=False)
    consistent: bool


class CrossViewConsistencyReport(BaseModel):
    """Aggregate cross-view consistency audit across all evaluated surround camera pairs."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    pairs: list[CrossViewPairResult]
    overall_consistent: bool
    worst_rms_m: float = Field(..., ge=0.0, allow_inf_nan=False)
    threshold_m: float = Field(..., gt=0.0, allow_inf_nan=False)


def check_crossview_consistency(
    rig: SurroundRig,
    pair_correspondences: Mapping[
        tuple[CameraId, CameraId], Sequence[tuple[tuple[float, float], tuple[float, float]]]
    ],
    *,
    threshold_m: float = 0.15,
    ground_z: float = 0.0,
    max_distance: float | None = 25.0,
) -> CrossViewConsistencyReport:
    """Measure ground-plane agreement between adjacent overlapping surround cameras.

    Each entry in ``pair_correspondences`` maps ``(cam_a, cam_b)`` to matched pixel
    pairs ``((u_a, v_a), (u_b, v_b))`` observing the same ground point. Both pixels
    are unprojected onto ``ground_z`` through ``rig`` and their Euclidean ground
    discrepancy is checked against ``threshold_m``.
    """
    if not math.isfinite(threshold_m) or threshold_m <= 0.0:
        raise ValueError("threshold_m must be a positive finite distance")

    results: list[CrossViewPairResult] = []
    for (cam_a_id, cam_b_id), pairs in pair_correspondences.items():
        cam_a = rig.get(cam_a_id)
        cam_b = rig.get(cam_b_id)
        if not pairs:
            results.append(
                CrossViewPairResult(
                    camera_a=cam_a_id,
                    camera_b=cam_b_id,
                    num_correspondences=0,
                    rms_discrepancy_m=0.0,
                    max_discrepancy_m=0.0,
                    consistent=False,
                )
            )
            continue

        px_a = np.asarray([p[0] for p in pairs], dtype=np.float64)
        px_b = np.asarray([p[1] for p in pairs], dtype=np.float64)
        rays_a = cam_a.pixel_rays_vehicle(px_a, check_image_bounds=True)
        rays_b = cam_b.pixel_rays_vehicle(px_b, check_image_bounds=True)
        gnd_a = intersect_ground(
            rays_a.origins, rays_a.directions, ground_z=ground_z, max_distance=max_distance
        )
        gnd_b = intersect_ground(
            rays_b.origins, rays_b.directions, ground_z=ground_z, max_distance=max_distance
        )
        valid = rays_a.valid & rays_b.valid & gnd_a.valid & gnd_b.valid
        count = int(np.count_nonzero(valid))
        if count == 0:
            results.append(
                CrossViewPairResult(
                    camera_a=cam_a_id,
                    camera_b=cam_b_id,
                    num_correspondences=0,
                    rms_discrepancy_m=0.0,
                    max_discrepancy_m=0.0,
                    consistent=False,
                )
            )
            continue

        diffs = gnd_a.points[valid, :2] - gnd_b.points[valid, :2]
        dists = np.linalg.norm(diffs, axis=1)
        rms = float(np.sqrt(np.mean(dists**2)))
        max_d = float(np.max(dists))
        results.append(
            CrossViewPairResult(
                camera_a=cam_a_id,
                camera_b=cam_b_id,
                num_correspondences=count,
                rms_discrepancy_m=rms,
                max_discrepancy_m=max_d,
                consistent=rms <= threshold_m,
            )
        )

    worst_rms = max((r.rms_discrepancy_m for r in results), default=0.0)
    overall = bool(results) and all(r.consistent for r in results)
    return CrossViewConsistencyReport(
        pairs=results,
        overall_consistent=overall,
        worst_rms_m=worst_rms,
        threshold_m=threshold_m,
    )
