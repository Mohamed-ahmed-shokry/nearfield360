"""Multi-camera cross-view extrinsic consistency checking across overlapping surround views."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from nearfield360.data.calibration import IntrinsicParameters
from nearfield360.data.woodscape import CameraId
from nearfield360.geometry.camera import CalibratedCamera
from nearfield360.geometry.fisheye import RadialPolynomialFisheye
from nearfield360.geometry.ground import intersect_ground
from nearfield360.geometry.rig import SurroundRig
from nearfield360.geometry.transforms import RigidTransform
from nearfield360.selfcal.compensation import apply_rotation_delta
from nearfield360.selfcal.models import RotationDelta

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


def identify_inconsistent_cameras(report: CrossViewConsistencyReport) -> list[CameraId]:
    """Isolate the camera(s) most responsible for failed cross-view pairs.

    In a 4-camera surround ring, a single miscalibrated camera fails both of its
    adjacent pairs (count=2) while its two neighbors each appear in only 1 failed
    pair, isolating the offending camera deterministically.
    """
    if report.overall_consistent:
        return []
    failure_counts: dict[CameraId, int] = {}
    for pair in report.pairs:
        if not pair.consistent:
            failure_counts[pair.camera_a] = failure_counts.get(pair.camera_a, 0) + 1
            failure_counts[pair.camera_b] = failure_counts.get(pair.camera_b, 0) + 1
    if not failure_counts:
        return []
    max_failures = max(failure_counts.values())
    return sorted(
        (cid for cid, count in failure_counts.items() if count == max_failures),
        key=lambda cid: cid.value,
    )


def _z_rotation(degrees: float) -> np.ndarray:
    rad = math.radians(degrees)
    c, s = math.cos(rad), math.sin(rad)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def demo_four_camera_rig() -> SurroundRig:
    """Build a 4-camera 174-deg HFOV surround fisheye rig with diagonal ground overlaps."""
    intrinsics = IntrinsicParameters(
        aspect_ratio=1.0,
        cx_offset=0.0,
        cy_offset=0.0,
        height=966,
        width=1280,
        k1=420.0,
        k2=0.0,
        k3=0.0,
        k4=0.0,
        model="radial_poly",
        poly_order=4,
    )
    model = RadialPolynomialFisheye(intrinsics, theta_max=2.2)
    # Camera Z -> vehicle +X, camera X -> vehicle -Y, camera Y -> vehicle -Z
    r_front = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]], dtype=np.float64)
    specs: tuple[tuple[CameraId, float, tuple[float, float, float]], ...] = (
        (CameraId.FRONT, 0.0, (2.2, 0.0, 0.8)),
        (CameraId.MIRROR_LEFT, 90.0, (0.5, 1.0, 1.0)),
        (CameraId.REAR, 180.0, (-2.2, 0.0, 0.8)),
        (CameraId.MIRROR_RIGHT, -90.0, (0.5, -1.0, 1.0)),
    )
    cameras = [
        CalibratedCamera(
            name=cid,
            model=model,
            camera_to_vehicle=RigidTransform(
                rotation=_z_rotation(yaw_deg) @ r_front,
                translation=np.asarray(origin, dtype=np.float64),
            ),
        )
        for cid, yaw_deg, origin in specs
    ]
    return SurroundRig(cameras)


def synthesize_crossview_correspondences(
    rig: SurroundRig,
    *,
    drifted_deltas: Mapping[CameraId, RotationDelta] | None = None,
    points_per_pair: int = 16,
    pixel_noise_px: float = 0.5,
    ground_z: float = 0.0,
    seed: int = 0,
) -> dict[tuple[CameraId, CameraId], list[tuple[tuple[float, float], tuple[float, float]]]]:
    """Generate matched pixel pairs in the 4 overlapping diagonal ground quadrants.

    When ``drifted_deltas`` specifies a camera's true misalignment relative to
    ``rig``, pixels for that camera are projected through the drifted camera so
    unprojecting them with the uncompensated ``rig`` reveals the discrepancy.
    """
    if points_per_pair < 1:
        raise ValueError("points_per_pair must be positive")
    rng = np.random.default_rng(seed)
    deltas = drifted_deltas or {}
    # For a camera drifted by `true_delta`, the true camera has R_true = R(true_delta) @ R_nom,
    # so a ground point projects via `apply_rotation_delta(cam, true_delta).project_vehicle(...)`?
    # Check: if ray_true = R(delta) @ ray_nom, then ray_nom = R(delta)^T @ ray_true, so
    # `apply_rotation_delta(cam, delta)` gives `R_new = R(delta) @ R_old`, whose inverse maps
    # `ray_true -> R_old^T @ R(delta)^T @ ray_true`, matching `synthesize_pixel_detections`!
    true_cams = {
        cam.name: (apply_rotation_delta(cam, deltas[cam.name]) if cam.name in deltas else cam)
        for cam in rig
    }
    quadrants: dict[tuple[CameraId, CameraId], tuple[tuple[float, float], tuple[float, float]]] = {
        (CameraId.FRONT, CameraId.MIRROR_LEFT): ((3.5, 6.5), (3.0, 6.0)),
        (CameraId.FRONT, CameraId.MIRROR_RIGHT): ((3.5, 6.5), (-6.0, -3.0)),
        (CameraId.REAR, CameraId.MIRROR_LEFT): ((-6.5, -3.5), (3.0, 6.0)),
        (CameraId.REAR, CameraId.MIRROR_RIGHT): ((-6.5, -3.5), (-6.0, -3.0)),
    }
    output: dict[
        tuple[CameraId, CameraId], list[tuple[tuple[float, float], tuple[float, float]]]
    ] = {}
    for pair, (xr, yr) in quadrants.items():
        cam_a_id, cam_b_id = pair
        pts = np.column_stack(
            [
                rng.uniform(xr[0], xr[1], size=points_per_pair),
                rng.uniform(yr[0], yr[1], size=points_per_pair),
                np.full(points_per_pair, ground_z, dtype=np.float64),
            ]
        )
        proj_a = true_cams[cam_a_id].project_vehicle(pts, check_image_bounds=True)
        proj_b = true_cams[cam_b_id].project_vehicle(pts, check_image_bounds=True)
        both = proj_a.valid & proj_b.valid
        px_a = proj_a.pixels[both].copy()
        px_b = proj_b.pixels[both].copy()
        if pixel_noise_px > 0.0 and len(px_a) > 0:
            px_a += rng.normal(0.0, pixel_noise_px, size=px_a.shape)
            px_b += rng.normal(0.0, pixel_noise_px, size=px_b.shape)
        output[pair] = [
            ((float(a[0]), float(a[1])), (float(b[0]), float(b[1])))
            for a, b in zip(px_a, px_b, strict=True)
        ]
    return output
