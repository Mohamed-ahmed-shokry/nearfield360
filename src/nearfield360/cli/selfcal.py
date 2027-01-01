"""CLI commands for map-anchored online extrinsic self-calibration and drift monitoring."""

from __future__ import annotations

import math
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Any

import numpy as np
import typer
from rich.console import Console
from rich.table import Table

from nearfield360.cli.state import get_state
from nearfield360.config import SelfCalConfig
from nearfield360.data.woodscape import CameraId
from nearfield360.geometry.ground import intersect_ground
from nearfield360.geometry.rig import SurroundRig
from nearfield360.selfcal.checkpoint import (
    create_ledger_checkpoint,
    load_ledger_checkpoint,
    save_ledger_checkpoint,
    verify_ledger_against_checkpoint,
    verify_ledger_checkpoint,
)
from nearfield360.selfcal.compensation import (
    ExtrinsicCompensationManager,
    apply_rotation_delta,
)
from nearfield360.selfcal.crossview import (
    check_crossview_consistency,
    demo_four_camera_rig,
    synthesize_crossview_correspondences,
)
from nearfield360.selfcal.estimator import ExtrinsicSelfCalibrator
from nearfield360.selfcal.forensics import (
    LedgerQueryFilter,
    build_forensic_bundle,
    filter_ledger_entries,
    load_forensic_bundle,
    save_forensic_bundle,
    summarize_ledger_entries,
    verify_forensic_bundle,
)
from nearfield360.selfcal.icp import ImageLandmarkCalibrator
from nearfield360.selfcal.ledger import (
    CalibrationAuditLedger,
    LedgerEventType,
    verify_ledger_entries,
)
from nearfield360.selfcal.mask_extractor import (
    extract_landmark_pixels,
    render_synthetic_semantic_mask,
)
from nearfield360.selfcal.models import CalibrationEstimate, RotationDelta
from nearfield360.selfcal.monitor import DriftMonitor
from nearfield360.selfcal.persistence import (
    OverrideKeyring,
    load_signed_override,
    rotate_signed_override,
    save_signed_override,
    sign_calibration_override,
    verify_calibration_override,
)
from nearfield360.selfcal.pipeline_stage import SurroundSelfCalStage
from nearfield360.selfcal.revocation import (
    RevocationEntry,
    RevocationTargetType,
    append_revocation_entry,
    load_revocation_list,
    save_revocation_list,
    sign_revocation_list,
    verify_revocation_list,
)
from nearfield360.selfcal.scene import (
    demo_fisheye_camera,
    demo_parking_aisle_map,
    demo_parking_aisle_polylines,
    synthesize_pixel_detections,
)
from nearfield360.selfcal.synthetic import DEFAULT_CAMERA_ORIGIN, synthesize_observations
from nearfield360.selfcal.viz import CAMERA_ORDER, render_selfcal_dashboard
from nearfield360.utils.artifacts import ArtifactError, write_json

selfcal_app = typer.Typer(
    help="Map-anchored online extrinsic self-calibration and camera drift monitoring.",
    no_args_is_help=True,
)

console = Console()

OutputOption = Annotated[
    Path | None,
    typer.Option("--output", "-o", resolve_path=True, help="Path to write a JSON artifact."),
]
JsonOption = Annotated[bool, typer.Option("--json", help="Emit raw JSON output.")]
CameraOption = Annotated[CameraId, typer.Option("--camera", help="Camera to misalign.")]
SeedOption = Annotated[int, typer.Option("--seed", help="Random seed for synthetic landmarks.")]


def _simulate(
    config: SelfCalConfig,
    camera: CameraId,
    final: RotationDelta,
    *,
    frames: int,
    points: int,
    outliers: float,
    noise_deg: float,
    seed: int,
) -> tuple[DriftMonitor, list[CalibrationEstimate]]:
    """Ramp ``camera`` from nominal to ``final`` while the others stay near nominal."""
    monitor = DriftMonitor(config)
    calibrator = ExtrinsicSelfCalibrator(config)
    latest: list[CalibrationEstimate] = []
    for frame in range(frames):
        latest = []
        fraction = (frame + 1) / frames
        for index, cam in enumerate(CAMERA_ORDER):
            truth = (
                RotationDelta.from_vector(final.as_vector() * fraction)
                if cam is camera
                else RotationDelta.from_degrees(pitch=0.05)
            )
            observations = synthesize_observations(
                cam,
                truth,
                num_points=points,
                outlier_fraction=outliers,
                noise_deg=noise_deg,
                seed=seed + frame * 10 + index,
            )
            estimate = calibrator.estimate(DEFAULT_CAMERA_ORIGIN, observations)
            monitor.update(estimate)
            latest.append(estimate)
    return monitor, latest


def _payload(monitor: DriftMonitor, estimates: list[CalibrationEstimate]) -> dict[str, Any]:
    return {
        "estimates": [e.model_dump(mode="json") for e in estimates],
        "reports": {c.value: r.model_dump(mode="json") for c, r in monitor.reports().items()},
        "history_deg": {c.value: monitor.history_deg(c) for c in CAMERA_ORDER},
    }


@selfcal_app.command("info")
def selfcal_info(
    context: typer.Context, as_json: JsonOption = False, output: OutputOption = None
) -> None:
    """Show self-calibration estimator and drift threshold configuration."""
    cfg = get_state(context).config.selfcal
    payload = cfg.model_dump(mode="json")
    if output is not None:
        write_json(output, payload, overwrite=True)
    if as_json:
        console.print_json(data=payload)
        return
    table = Table(title="Extrinsic Self-Calibration Configuration")
    table.add_column("Parameter", style="cyan")
    table.add_column("Value", style="green")
    for key, value in payload.items():
        table.add_row(key, str(value))
    console.print(table)


@selfcal_app.command("estimate")
def selfcal_estimate(
    context: typer.Context,
    camera: CameraOption = CameraId.FRONT,
    roll: Annotated[float, typer.Option("--roll", help="True roll error in degrees.")] = 0.5,
    pitch: Annotated[float, typer.Option("--pitch", help="True pitch error in degrees.")] = -0.3,
    yaw: Annotated[float, typer.Option("--yaw", help="True yaw error in degrees.")] = 0.4,
    points: Annotated[int, typer.Option("--points", min=1, help="Landmark count.")] = 40,
    outliers: Annotated[float, typer.Option("--outliers", min=0.0, max=0.95)] = 0.0,
    noise: Annotated[float, typer.Option("--noise", min=0.0, help="Ray noise in degrees.")] = 0.02,
    seed: SeedOption = 0,
    as_json: JsonOption = False,
    output: OutputOption = None,
) -> None:
    """Estimate a synthetic camera misalignment from map-anchored ground landmarks."""
    cfg = get_state(context).config.selfcal
    truth = RotationDelta.from_degrees(roll=roll, pitch=pitch, yaw=yaw)
    observations = synthesize_observations(
        camera, truth, num_points=points, outlier_fraction=outliers, noise_deg=noise, seed=seed
    )
    estimate = ExtrinsicSelfCalibrator(cfg).estimate(DEFAULT_CAMERA_ORIGIN, observations)
    status = DriftMonitor(cfg).classify(estimate.delta.magnitude_deg)
    payload = {
        "truth_deg": {"roll": roll, "pitch": pitch, "yaw": yaw},
        "status": status.value if estimate.observable else "UNOBSERVABLE",
        "estimate": estimate.model_dump(mode="json"),
    }
    if output is not None:
        write_json(output, payload, overwrite=True)
    if as_json:
        console.print_json(data=payload)
        return
    console.print(f"[bold]{camera.value}[/bold] status: {payload['status']}")
    console.print(
        f"Estimated roll/pitch/yaw: {math.degrees(estimate.delta.roll_rad):+.3f} / "
        f"{math.degrees(estimate.delta.pitch_rad):+.3f} / "
        f"{math.degrees(estimate.delta.yaw_rad):+.3f} deg"
    )
    console.print(
        f"RMS {estimate.rms_before_m * 100:.2f} cm -> {estimate.rms_after_m * 100:.2f} cm | "
        f"inliers {estimate.inlier_ratio * 100:.0f}% | iterations {estimate.iterations}"
    )
    if estimate.reason:
        console.print(f"[yellow]{estimate.reason}[/yellow]")


@selfcal_app.command("monitor")
def selfcal_monitor(
    context: typer.Context,
    camera: CameraOption = CameraId.FRONT,
    pitch: Annotated[float, typer.Option("--pitch", help="Final pitch drift in degrees.")] = 2.0,
    frames: Annotated[int, typer.Option("--frames", min=1, max=200)] = 8,
    seed: SeedOption = 0,
    as_json: JsonOption = False,
    output: OutputOption = None,
) -> None:
    """Simulate gradual drift of one camera and report per-frame monitor status."""
    cfg = get_state(context).config.selfcal
    monitor, estimates = _simulate(
        cfg,
        camera,
        RotationDelta.from_degrees(pitch=pitch),
        frames=frames,
        points=40,
        outliers=0.1,
        noise_deg=0.02,
        seed=seed,
    )
    payload = _payload(monitor, estimates)
    if output is not None:
        write_json(output, payload, overwrite=True)
    if as_json:
        console.print_json(data=payload)
        return
    table = Table(title=f"Drift monitor: {camera.value} ramping to {pitch:g} deg pitch")
    table.add_column("Camera", style="cyan")
    table.add_column("Status")
    table.add_column("Smoothed drift (deg)", justify="right")
    table.add_column("Accepted", justify="right")
    table.add_column("Rejected", justify="right")
    for cam, report in monitor.reports().items():
        table.add_row(
            cam.value,
            report.status.value,
            f"{report.magnitude_deg:.3f}",
            str(report.accepted_updates),
            str(report.rejected_updates),
        )
    console.print(table)


@selfcal_app.command("render")
def selfcal_render(
    context: typer.Context,
    camera: CameraOption = CameraId.MIRROR_RIGHT,
    pitch: Annotated[float, typer.Option("--pitch", help="Final pitch drift in degrees.")] = 3.5,
    output: Annotated[
        Path, typer.Option("--output", "-o", resolve_path=True, help="PNG destination.")
    ] = Path("outputs/selfcal_dashboard.png"),
    as_json: JsonOption = False,
) -> None:
    """Render the 1280x720 self-calibration HUD dashboard PNG."""
    cfg = get_state(context).config.selfcal
    monitor, estimates = _simulate(
        cfg,
        camera,
        RotationDelta.from_degrees(pitch=pitch, roll=pitch / 3),
        frames=8,
        points=40,
        outliers=0.1,
        noise_deg=0.02,
        seed=0,
    )
    canvas = render_selfcal_dashboard(
        estimates,
        monitor.reports(),
        {c: monitor.history_deg(c) for c in CAMERA_ORDER},
        cfg,
        output_path=output,
    )
    payload = {"rendered_image_path": str(output), "canvas_shape": list(canvas.shape)}
    if as_json:
        console.print_json(data=payload)
        return
    console.print(f"[green]Self-calibration dashboard rendered to {output}[/green]")
    console.print(f"Canvas: {canvas.shape[1]}x{canvas.shape[0]}")


@selfcal_app.command("image")
def selfcal_image(
    context: typer.Context,
    camera: CameraOption = CameraId.FRONT,
    roll: Annotated[float, typer.Option("--roll", help="True roll error in degrees.")] = 0.5,
    pitch: Annotated[float, typer.Option("--pitch", help="True pitch error in degrees.")] = -0.3,
    yaw: Annotated[float, typer.Option("--yaw", help="True yaw error in degrees.")] = 0.4,
    points_per_segment: Annotated[
        int, typer.Option("--points-per-segment", min=1, help="Samples per map segment.")
    ] = 40,
    noise_px: Annotated[
        float, typer.Option("--noise-px", min=0.0, help="Pixel detection noise (px).")
    ] = 1.0,
    clutter: Annotated[
        float, typer.Option("--clutter", min=0.0, max=0.95, help="Clutter detection fraction.")
    ] = 0.2,
    seed: SeedOption = 0,
    as_json: JsonOption = False,
    output: OutputOption = None,
) -> None:
    """Run pixel-space point-to-line ICP from fisheye detections to the parking-aisle HD map."""
    cfg = get_state(context).config.selfcal
    cam = demo_fisheye_camera(camera)
    truth = RotationDelta.from_degrees(roll=roll, pitch=pitch, yaw=yaw)
    pixels = synthesize_pixel_detections(
        cam,
        demo_parking_aisle_polylines(),
        truth,
        points_per_segment=points_per_segment,
        pixel_noise_px=noise_px,
        clutter_fraction=clutter,
        seed=seed,
    )
    result = ImageLandmarkCalibrator(cfg).calibrate(cam, pixels, demo_parking_aisle_map())
    status = (
        DriftMonitor(cfg).classify(result.estimate.delta.magnitude_deg).value
        if result.estimate.observable
        else "UNOBSERVABLE"
    )
    payload = {
        "truth_deg": {"roll": roll, "pitch": pitch, "yaw": yaw},
        "num_detections": len(pixels),
        "status": status,
        "result": result.model_dump(mode="json"),
    }
    if output is not None:
        write_json(output, payload, overwrite=True)
    if as_json:
        console.print_json(data=payload)
        return
    est = result.estimate
    console.print(
        f"[bold]{camera.value}[/bold] image-ICP status: {status} | "
        f"converged: {result.converged} | detections: {len(pixels)}"
    )
    console.print(
        f"Estimated roll/pitch/yaw: {math.degrees(est.delta.roll_rad):+.3f} / "
        f"{math.degrees(est.delta.pitch_rad):+.3f} / "
        f"{math.degrees(est.delta.yaw_rad):+.3f} deg"
    )
    table = Table(title="Coarse-to-Fine Association Trace")
    table.add_column("Round", justify="right", style="cyan")
    table.add_column("Gate (m)", justify="right")
    table.add_column("Matched", justify="right")
    table.add_column("Inliers", justify="right")
    table.add_column("RMS (cm)", justify="right")
    table.add_column("Step (deg)", justify="right")
    for rd in result.rounds:
        table.add_row(
            str(rd.round_index),
            f"{rd.gate_m:.3f}",
            str(rd.num_associated),
            f"{rd.inlier_ratio * 100:.0f}%",
            f"{rd.rms_after_m * 100:.2f}",
            f"{rd.step_deg:.4f}",
        )
    console.print(table)


@selfcal_app.command("mask")
def selfcal_mask(
    context: typer.Context,
    camera: CameraOption = CameraId.FRONT,
    roll: Annotated[float, typer.Option("--roll", help="True roll error in degrees.")] = 0.5,
    pitch: Annotated[float, typer.Option("--pitch", help="True pitch error in degrees.")] = -0.3,
    yaw: Annotated[float, typer.Option("--yaw", help="True yaw error in degrees.")] = 0.4,
    thickness: Annotated[
        int, typer.Option("--thickness", min=1, max=15, help="Painted stripe thickness (px).")
    ] = 3,
    clutter_blobs: Annotated[
        int, typer.Option("--clutter-blobs", min=0, max=50, help="Random road clutter blobs.")
    ] = 6,
    seed: SeedOption = 0,
    as_json: JsonOption = False,
    output: OutputOption = None,
) -> None:
    """Extract lane/curb centerlines from a WoodScape semantic mask and run point-to-line ICP."""
    cfg = get_state(context).config.selfcal
    cam = demo_fisheye_camera(camera)
    truth = RotationDelta.from_degrees(roll=roll, pitch=pitch, yaw=yaw)
    mask = render_synthetic_semantic_mask(
        cam,
        demo_parking_aisle_polylines(),
        truth,
        line_thickness_px=thickness,
        clutter_blobs=clutter_blobs,
        seed=seed,
    )
    extracted = extract_landmark_pixels(
        mask, class_ids=cfg.landmark_class_ids, max_pixels=cfg.max_extracted_pixels
    )
    result = ImageLandmarkCalibrator(cfg).calibrate(cam, extracted.pixels, demo_parking_aisle_map())
    status = (
        DriftMonitor(cfg).classify(result.estimate.delta.magnitude_deg).value
        if result.estimate.observable
        else "UNOBSERVABLE"
    )
    payload = {
        "truth_deg": {"roll": roll, "pitch": pitch, "yaw": yaw},
        "extraction": {
            "total_landmark_pixels": extracted.total_landmark_pixels,
            "extracted_count": extracted.extracted_count,
            "class_counts": {str(k): v for k, v in extracted.class_counts.items()},
        },
        "status": status,
        "result": result.model_dump(mode="json"),
    }
    if output is not None:
        write_json(output, payload, overwrite=True)
    if as_json:
        console.print_json(data=payload)
        return
    est = result.estimate
    console.print(
        f"[bold]{camera.value}[/bold] semantic-mask ICP status: {status} | "
        f"converged: {result.converged} | extracted {extracted.extracted_count}/"
        f"{extracted.total_landmark_pixels} landmark px"
    )
    console.print(
        f"Estimated roll/pitch/yaw: {math.degrees(est.delta.roll_rad):+.3f} / "
        f"{math.degrees(est.delta.pitch_rad):+.3f} / "
        f"{math.degrees(est.delta.yaw_rad):+.3f} deg"
    )


@selfcal_app.command("compensate")
def selfcal_compensate(
    context: typer.Context,
    camera: CameraOption = CameraId.FRONT,
    pitch: Annotated[
        float, typer.Option("--pitch", help="Simulated pitch drift in degrees.")
    ] = 1.4,
    frames: Annotated[int, typer.Option("--frames", min=1, max=50)] = 6,
    rollback: Annotated[
        bool, typer.Option("--rollback", help="Verify atomic factory rollback after applying.")
    ] = False,
    seed: SeedOption = 0,
    as_json: JsonOption = False,
    output: OutputOption = None,
) -> None:
    """Run DriftMonitor -> ExtrinsicCompensationManager and verify post-compensation RMS."""
    cfg = get_state(context).config.selfcal
    factory_cam = demo_fisheye_camera(camera)
    rig = SurroundRig([factory_cam])
    manager = ExtrinsicCompensationManager(rig, cfg)
    monitor = DriftMonitor(cfg)
    truth = RotationDelta.from_degrees(pitch=pitch)
    polylines = demo_parking_aisle_polylines()
    pmap = demo_parking_aisle_map()
    calibrator = ImageLandmarkCalibrator(cfg)

    for idx in range(frames):
        pixels = synthesize_pixel_detections(
            factory_cam,
            polylines,
            truth,
            points_per_segment=30,
            pixel_noise_px=0.5,
            clutter_fraction=0.1,
            seed=seed + idx,
        )
        icp = calibrator.calibrate(factory_cam, pixels, pmap)
        report = monitor.update(icp.estimate)

    decision_record = manager.evaluate_and_apply(report)

    eval_pixels = synthesize_pixel_detections(
        factory_cam, polylines, truth, points_per_segment=20, pixel_noise_px=0.0, seed=seed + 99
    )
    before_rays = factory_cam.pixel_rays_vehicle(eval_pixels)
    after_rays = manager.active_camera(camera).pixel_rays_vehicle(eval_pixels)
    rms_before_m = float(
        np.sqrt(
            np.mean(
                pmap.nearest(
                    intersect_ground(before_rays.origins, before_rays.directions).points[:, :2]
                ).distances
                ** 2
            )
        )
    )
    rms_after_m = float(
        np.sqrt(
            np.mean(
                pmap.nearest(
                    intersect_ground(after_rays.origins, after_rays.directions).points[:, :2]
                ).distances
                ** 2
            )
        )
    )

    rollback_record = (
        manager.rollback(camera, reason="cli rollback verification") if rollback else None
    )
    payload: dict[str, Any] = {
        "camera_id": camera.value,
        "report": report.model_dump(mode="json"),
        "compensation": decision_record.model_dump(mode="json"),
        "rms_before_m": rms_before_m,
        "rms_after_m": rms_after_m,
        "rollback": rollback_record.model_dump(mode="json") if rollback_record else None,
    }
    if output is not None:
        write_json(output, payload, overwrite=True)
    if as_json:
        console.print_json(data=payload)
        return
    console.print(
        f"[bold]{camera.value}[/bold] compensation decision: {decision_record.decision.value} "
        f"({decision_record.reason})"
    )
    console.print(f"Ground map RMS: {rms_before_m * 100:.2f} cm -> {rms_after_m * 100:.2f} cm")
    if rollback_record is not None:
        console.print(
            f"[yellow]Rolled back to factory extrinsics: {rollback_record.reason}[/yellow]"
        )


@selfcal_app.command("audit")
def selfcal_audit(
    context: typer.Context, as_json: JsonOption = False, output: OutputOption = None
) -> None:
    """Audit self-calibration configuration and verify estimator accuracy end to end."""
    cfg = get_state(context).config.selfcal
    truth = RotationDelta.from_degrees(roll=0.5, pitch=-0.3, yaw=0.4)
    observations = synthesize_observations(
        CameraId.FRONT, truth, num_points=60, outlier_fraction=0.2, noise_deg=0.02, seed=0
    )
    estimate = ExtrinsicSelfCalibrator(cfg).estimate(DEFAULT_CAMERA_ORIGIN, observations)
    error_deg = math.degrees(float(abs(estimate.delta.as_vector() - truth.as_vector()).max()))
    demo_cam = demo_fisheye_camera(CameraId.FRONT)
    demo_pixels = synthesize_pixel_detections(
        demo_cam,
        demo_parking_aisle_polylines(),
        truth,
        points_per_segment=40,
        pixel_noise_px=1.0,
        clutter_fraction=0.2,
        seed=0,
    )
    icp_result = ImageLandmarkCalibrator(cfg).calibrate(
        demo_cam, demo_pixels, demo_parking_aisle_map()
    )
    icp_error_deg = math.degrees(
        float(abs(icp_result.estimate.delta.as_vector() - truth.as_vector()).max())
    )
    mask = render_synthetic_semantic_mask(
        demo_cam,
        demo_parking_aisle_polylines(),
        truth,
        line_thickness_px=3,
        clutter_blobs=6,
        seed=0,
    )
    extracted = extract_landmark_pixels(
        mask, class_ids=cfg.landmark_class_ids, max_pixels=cfg.max_extracted_pixels
    )
    mask_icp = ImageLandmarkCalibrator(cfg).calibrate(
        demo_cam, extracted.pixels, demo_parking_aisle_map()
    )
    mask_error_deg = math.degrees(
        float(abs(mask_icp.estimate.delta.as_vector() - truth.as_vector()).max())
    )
    comp_manager = ExtrinsicCompensationManager(SurroundRig([demo_cam]), cfg)
    comp_monitor = DriftMonitor(cfg)
    comp_est = ExtrinsicSelfCalibrator(cfg).estimate(
        DEFAULT_CAMERA_ORIGIN,
        synthesize_observations(
            CameraId.FRONT, RotationDelta.from_degrees(pitch=1.2), num_points=40, seed=0
        ),
    )
    for _ in range(cfg.min_updates_to_apply):
        comp_report = comp_monitor.update(comp_est)
    comp_applied = comp_manager.evaluate_and_apply(comp_report)
    comp_rolled = comp_manager.rollback(CameraId.FRONT, reason="audit verification")
    comp_ok = (
        comp_applied.decision.value == "APPLIED"
        and comp_rolled.decision.value == "ROLLED_BACK"
        and comp_manager.applied_delta(CameraId.FRONT) == RotationDelta()
    )
    cv_rig = demo_four_camera_rig()
    cv_drift = RotationDelta.from_degrees(pitch=1.5)
    cv_corr = synthesize_crossview_correspondences(
        cv_rig,
        drifted_deltas={CameraId.FRONT: cv_drift},
        points_per_pair=12,
        pixel_noise_px=0.5,
        seed=0,
    )
    cv_before = check_crossview_consistency(cv_rig, cv_corr, threshold_m=0.15)
    cv_after = check_crossview_consistency(
        SurroundRig(
            [
                apply_rotation_delta(cam, cv_drift) if cam.name == CameraId.FRONT else cam
                for cam in cv_rig
            ]
        ),
        cv_corr,
        threshold_m=0.15,
    )
    crossview_ok = (not cv_before.overall_consistent) and cv_after.overall_consistent
    audit_hmac_material = "nearfield360-audit-hmac-material"
    signed_override = sign_calibration_override(
        {CameraId.FRONT: cv_drift},
        vehicle_id="AVP-AUDIT-001",
        secret_key=audit_hmac_material,
    )
    tampered_override = signed_override.model_copy(
        update={"deltas": {CameraId.FRONT.value: RotationDelta.from_degrees(pitch=2.0)}}
    )
    persistence_ok = verify_calibration_override(
        signed_override, secret_key=audit_hmac_material
    ) and (not verify_calibration_override(tampered_override, secret_key=audit_hmac_material))
    stage_audit = SurroundSelfCalStage(
        demo_parking_aisle_map(), cfg, initial_override=signed_override
    )
    stage_audit.process_frame(cv_rig, {CameraId.FRONT: mask})
    stage_re_exported = stage_audit.export_signed_override(
        secret_key=audit_hmac_material, vehicle_id="AVP-AUDIT-001"
    )
    stage_override_ok = (
        stage_audit.summary().override_loaded
        and "FV" in stage_audit.summary().override_applied_cameras
        and verify_calibration_override(stage_re_exported, secret_key=audit_hmac_material)
    )
    stage_cv_report = stage_audit.audit_crossview(cv_corr, threshold_m=cfg.crossview_threshold_m)
    stage_crossview_ok = stage_cv_report.overall_consistent
    audit_ring = OverrideKeyring(
        active_key_id="k2",
        keys={"k1": audit_hmac_material, "k2": f"{audit_hmac_material}-v2"},
    )
    k1_override = sign_calibration_override(
        {CameraId.FRONT: cv_drift},
        vehicle_id="AVP-AUDIT-001",
        keyring=audit_ring,
        key_id="k1",
        created_utc="2026-12-16T00:00:00Z",
        ttl_hours=24.0,
    )
    k2_override = rotate_signed_override(
        k1_override,
        keyring=audit_ring,
        ttl_hours=24.0,
        now_utc=datetime(2026, 12, 16, 1, 0, tzinfo=UTC),
    )
    keyring_lifecycle_ok = (
        k2_override.key_id == "k2"
        and verify_calibration_override(
            k2_override, keyring=audit_ring, now_utc=datetime(2026, 12, 16, 2, 0, tzinfo=UTC)
        )
        and not verify_calibration_override(
            k2_override, keyring=audit_ring, now_utc=datetime(2026, 12, 18, 0, 0, tzinfo=UTC)
        )
    )
    rb_stage = SurroundSelfCalStage(demo_parking_aisle_map(), cfg, initial_override=signed_override)
    clean_fv_mask = render_synthetic_semantic_mask(
        cv_rig.get(CameraId.FRONT),
        demo_parking_aisle_polylines(),
        RotationDelta(),
        line_thickness_px=3,
        seed=0,
    )
    rb_stage.process_frame(cv_rig, {CameraId.FRONT: clean_fv_mask})
    clean_cv_corr = synthesize_crossview_correspondences(cv_rig, pixel_noise_px=0.0, seed=0)
    rb_res = rb_stage.guard_crossview_or_rollback(
        clean_cv_corr, threshold_m=cfg.crossview_threshold_m
    )
    auto_rollback_ok = (
        rb_res.triggered and rb_res.rolled_back_cameras == ["FV"] and rb_res.restored_consistency
    )
    audit_crl = sign_revocation_list(
        [
            RevocationEntry(
                target_type=RevocationTargetType.OVERRIDE_SHA256,
                target_value=k1_override.payload_sha256,
                reason="audit revocation check",
                revoked_utc="2026-12-16T01:30:00Z",
            )
        ],
        keyring=audit_ring,
    )
    tampered_crl = audit_crl.model_copy(update={"issuer": "TAMPERED-ISSUER"})
    crl_ok = (
        verify_revocation_list(audit_crl, keyring=audit_ring)
        and not verify_revocation_list(tampered_crl, keyring=audit_ring)
        and not verify_calibration_override(
            k1_override,
            keyring=audit_ring,
            now_utc=datetime(2026, 12, 16, 2, 0, tzinfo=UTC),
            revocation_list=audit_crl,
        )
        and verify_calibration_override(
            k2_override,
            keyring=audit_ring,
            now_utc=datetime(2026, 12, 16, 2, 0, tzinfo=UTC),
            revocation_list=audit_crl,
        )
    )
    audit_ledger = CalibrationAuditLedger(max_entries=cfg.ledger_max_entries)
    e0 = audit_ledger.append(
        vehicle_id="AVP-AUDIT-001",
        event_type=LedgerEventType.PRELOADED,
        key_id="k1",
        override_sha256=k1_override.payload_sha256,
        cameras=["FV"],
        detail="audit preload",
    )
    e1 = audit_ledger.append(
        vehicle_id="AVP-AUDIT-001",
        event_type=LedgerEventType.EXPORTED,
        key_id="k2",
        override_sha256=k2_override.payload_sha256,
        cameras=["FV"],
        detail="audit export",
    )
    ledger_ok = audit_ledger.verify().valid and (
        not verify_ledger_entries([e0.model_copy(update={"detail": "tampered"}), e1]).valid
    )
    audit_checkpoint = create_ledger_checkpoint(audit_ledger, keyring=audit_ring)
    truncated_ledger = CalibrationAuditLedger([e0], max_entries=cfg.ledger_max_entries)
    checkpoint_ok = (
        verify_ledger_checkpoint(audit_checkpoint, keyring=audit_ring)
        and verify_ledger_against_checkpoint(audit_ledger, audit_checkpoint, keyring=audit_ring)[0]
        and not verify_ledger_against_checkpoint(
            truncated_ledger, audit_checkpoint, keyring=audit_ring
        )[0]
    )
    crl_verify_ok = verify_revocation_list(audit_crl, keyring=audit_ring) and (
        not verify_revocation_list(
            audit_crl.model_copy(update={"updated_utc": "2099-01-01T00:00:00Z"}),
            keyring=audit_ring,
        )
    )
    query_matched = filter_ledger_entries(
        audit_ledger.entries, LedgerQueryFilter(event_types=(LedgerEventType.EXPORTED,))
    )
    query_summary = summarize_ledger_entries(query_matched, total_scanned=len(audit_ledger.entries))
    forensic_query_ok = (
        query_summary.total_scanned == 2
        and query_summary.matched_count == 1
        and query_summary.event_counts == {"EXPORTED": 1}
    )
    audit_bundle = build_forensic_bundle(
        audit_ledger,
        audit_checkpoint,
        revocation_list=audit_crl,
        keyring=audit_ring,
    )
    bundle_ok = (
        verify_forensic_bundle(audit_bundle, keyring=audit_ring)[0]
        and not verify_forensic_bundle(
            audit_bundle.model_copy(update={"issuer": "TAMPERED-BUNDLE"}), keyring=audit_ring
        )[0]
    )
    checks = [
        (
            "Drift thresholds strictly ordered",
            cfg.warning_deg < cfg.recalibrate_deg < cfg.fault_deg,
        ),
        ("Warning threshold below 1 degree", cfg.warning_deg < 1.0),
        ("Minimum correspondences at least 8", cfg.min_correspondences >= 8),
        ("EWMA smoothing in (0, 1]", 0.0 < cfg.ewma_alpha <= 1.0),
        ("Estimator converges on 20% outlier scenario", estimate.converged and estimate.observable),
        ("Recovered rotation within 0.05 degrees of truth", error_deg < 0.05),
        ("Reprojection RMS reduced by estimate", estimate.rms_after_m < estimate.rms_before_m),
        (
            "Image-landmark ICP converges on 1 px / 20% clutter scene",
            icp_result.converged and icp_result.estimate.observable,
        ),
        ("Image-landmark ICP recovers rotation within 0.05 degrees", icp_error_deg < 0.05),
        (
            "Semantic-mask extraction -> ICP recovers rotation within 0.05 degrees",
            mask_icp.converged and mask_icp.estimate.observable and mask_error_deg < 0.05,
        ),
        ("Atomic extrinsic compensation applies and rolls back to factory rig", comp_ok),
        (
            "Cross-view consistency detects 1.5 deg drift and recovers after compensation",
            crossview_ok,
        ),
        (
            "HMAC-signed calibration override verifies valid payload and rejects tampering",
            persistence_ok,
        ),
        (
            "SurroundSelfCalStage warm-starts from signed override and exports re-signed deltas",
            stage_override_ok,
        ),
        (
            "SurroundSelfCalStage cross-view audit passes on compensated four-camera rig",
            stage_crossview_ok,
        ),
        (
            "Override keyring rotates keys (k1 -> k2) and rejects expired overrides",
            keyring_lifecycle_ok,
        ),
        (
            "Cross-view auto-rollback guard isolates and reverts faulty camera override",
            auto_rollback_ok,
        ),
        (
            "Signed revocation list rejects revoked overrides and tampered CRLs",
            crl_ok,
        ),
        (
            "Hash-chained calibration audit ledger verifies valid chain and detects tampering",
            ledger_ok,
        ),
        (
            "Signed ledger checkpoint anchors tip hash and detects tail truncation",
            checkpoint_ok,
        ),
        (
            "CRL verification accepts valid revocation lists and rejects metadata tampering",
            crl_verify_ok,
        ),
        (
            "Forensic ledger query filters events and computes accurate summary counts",
            forensic_query_ok,
        ),
        (
            "Signed forensic compliance bundle seals ledger, checkpoint, and CRL against tampering",
            bundle_ok,
        ),
    ]
    compliant = all(passed for _, passed in checks)
    payload = {
        "audit_target": "Online Extrinsic Self-Calibration & Drift Monitoring Subsystem",
        "compliant": compliant,
        "total_checks": len(checks),
        "passed_checks": sum(1 for _, passed in checks if passed),
        "checks": [{"name": name, "passed": passed} for name, passed in checks],
    }
    if output is not None:
        write_json(output, payload, overwrite=True)
    if as_json:
        console.print_json(data=payload)
        return
    console.print(
        "Self-Calibration Audit: "
        + ("[green]COMPLIANT[/green]" if compliant else "[red]NON-COMPLIANT[/red]")
    )
    for name, passed in checks:
        console.print(f"  [{'[green]PASS[/green]' if passed else '[red]FAIL[/red]'}] {name}")


@selfcal_app.command("crossview")
def crossview(
    drift_cam: Annotated[
        CameraId, typer.Option("--drift-cam", help="Camera to inject synthetic pitch drift into.")
    ] = CameraId.FRONT,
    drift_deg: Annotated[
        float, typer.Option("--drift-deg", help="Injected pitch drift in degrees.")
    ] = 1.5,
    threshold: Annotated[
        float, typer.Option("--threshold", help="Consistency RMS threshold in meters.")
    ] = 0.15,
    noise_px: Annotated[
        float, typer.Option("--noise-px", help="Pixel noise standard deviation.")
    ] = 0.5,
    seed: SeedOption = 0,
    as_json: JsonOption = False,
    output: OutputOption = None,
) -> None:
    """Audit ground-plane cross-view consistency across all 4 adjacent surround pairs."""
    rig = demo_four_camera_rig()
    drift = RotationDelta.from_degrees(pitch=drift_deg)
    correspondences = synthesize_crossview_correspondences(
        rig,
        drifted_deltas={drift_cam: drift},
        pixel_noise_px=noise_px,
        seed=seed,
    )
    before = check_crossview_consistency(rig, correspondences, threshold_m=threshold)
    compensated_rig = SurroundRig(
        [apply_rotation_delta(cam, drift) if cam.name == drift_cam else cam for cam in rig]
    )
    after = check_crossview_consistency(compensated_rig, correspondences, threshold_m=threshold)
    payload: dict[str, Any] = {
        "drift_camera": drift_cam.value,
        "drift_deg": drift_deg,
        "threshold_m": threshold,
        "before": before.model_dump(mode="json"),
        "after": after.model_dump(mode="json"),
    }
    if output is not None:
        write_json(output, payload, overwrite=True)
    if as_json:
        console.print_json(data=payload)
        return
    table = Table(
        title=(
            f"Cross-View Consistency Audit ({drift_cam.value} pitch={drift_deg:+.2f} deg, "
            f"threshold={threshold:.2f} m)"
        )
    )
    table.add_column("Pair")
    table.add_column("Pts", justify="right")
    table.add_column("Before RMS (m)", justify="right")
    table.add_column("Before OK")
    table.add_column("After RMS (m)", justify="right")
    table.add_column("After OK")
    for b_pair, a_pair in zip(before.pairs, after.pairs, strict=True):
        table.add_row(
            f"{b_pair.camera_a.value}-{b_pair.camera_b.value}",
            str(b_pair.num_correspondences),
            f"{b_pair.rms_discrepancy_m:.4f}",
            "[green]PASS[/green]" if b_pair.consistent else "[red]FAIL[/red]",
            f"{a_pair.rms_discrepancy_m:.4f}",
            "[green]PASS[/green]" if a_pair.consistent else "[red]FAIL[/red]",
        )
    console.print(table)
    console.print(
        f"Overall consistent: before={before.overall_consistent} "
        f"(worst {before.worst_rms_m:.4f} m) -> after={after.overall_consistent} "
        f"(worst {after.worst_rms_m:.4f} m)"
    )


@selfcal_app.command("persist")
def persist(
    vehicle_id: Annotated[
        str, typer.Option("--vehicle-id", help="Vehicle identifier embedded in the signed payload.")
    ] = "AVP-VEH-001",
    camera: CameraOption = CameraId.FRONT,
    pitch: Annotated[
        float, typer.Option("--pitch", help="Pitch rotation override in degrees.")
    ] = 1.2,
    roll: Annotated[float, typer.Option("--roll", help="Roll rotation override in degrees.")] = 0.0,
    yaw: Annotated[float, typer.Option("--yaw", help="Yaw rotation override in degrees.")] = 0.0,
    signing_material: Annotated[
        str, typer.Option("--secret", help="HMAC-SHA256 signing key for the override artifact.")
    ] = "nearfield360-selfcal-demo-hmac",
    key_id: Annotated[
        str | None,
        typer.Option("--key-id", help="Optional key identifier embedded in the signed payload."),
    ] = None,
    ttl_hours: Annotated[
        float | None,
        typer.Option("--ttl-hours", help="Optional override lifetime in hours before expiry."),
    ] = None,
    output: Annotated[
        Path,
        typer.Option(
            "--output",
            "-o",
            resolve_path=True,
            help="Destination path for the signed calibration override JSON.",
        ),
    ] = Path("outputs/selfcal_override.json"),
    as_json: JsonOption = False,
) -> None:
    """Sign, atomically save, and cryptographically verify a calibration override artifact."""
    delta = RotationDelta.from_degrees(roll=roll, pitch=pitch, yaw=yaw)
    signed = sign_calibration_override(
        {camera: delta},
        vehicle_id=vehicle_id,
        secret_key=signing_material,
        key_id=key_id,
        ttl_hours=ttl_hours,
    )
    save_signed_override(output, signed, overwrite=True)
    verified = load_signed_override(output, secret_key=signing_material)
    payload: dict[str, Any] = {
        "output_path": str(output),
        "verified": True,
        "override": verified.model_dump(mode="json"),
    }
    if as_json:
        console.print_json(data=payload)
        return
    console.print(
        f"Signed override written to [bold]{output}[/bold] "
        f"(vehicle={verified.vehicle_id}, camera={camera.value}, "
        f"sha256={verified.payload_sha256[:12]}..., hmac={verified.hmac_sha256[:12]}..., "
        "[green]VERIFIED[/green])"
    )


@selfcal_app.command("rotate")
def rotate(
    input_path: Annotated[
        Path,
        typer.Option(
            "--input",
            "-i",
            resolve_path=True,
            help="Existing signed calibration override JSON to verify and rotate.",
        ),
    ],
    keyring_spec: Annotated[
        str,
        typer.Option(
            "--keyring",
            envvar="NEARFIELD360_SELFCAL_KEYRING",
            help="Comma-separated 'key_id=secret' keyring containing old and new keys.",
        ),
    ],
    active_key_id: Annotated[
        str | None,
        typer.Option(
            "--active-key-id",
            help="Target key_id in the keyring to re-sign with (defaults to last keyring entry).",
        ),
    ] = None,
    ttl_hours: Annotated[
        float | None,
        typer.Option(
            "--ttl-hours", help="Optional new lifetime in hours for the rotated override."
        ),
    ] = None,
    output: Annotated[
        Path | None,
        typer.Option(
            "--output",
            "-o",
            resolve_path=True,
            help="Destination path for rotated override JSON (defaults to --input in place).",
        ),
    ] = None,
    as_json: JsonOption = False,
) -> None:
    """Verify a signed calibration override against a keyring and re-sign with the active key."""
    try:
        keyring = OverrideKeyring.from_cli_spec(keyring_spec, active_key_id=active_key_id)
        existing = load_signed_override(input_path, keyring=keyring)
        rotated = rotate_signed_override(existing, keyring=keyring, ttl_hours=ttl_hours)
        destination = output or input_path
        save_signed_override(destination, rotated, overwrite=True)
        verified = load_signed_override(destination, keyring=keyring)
    except (ArtifactError, OSError, ValueError) as exc:
        typer.secho(f"SelfCal rotate error: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from None

    payload: dict[str, Any] = {
        "input_path": str(input_path),
        "output_path": str(destination),
        "previous_key_id": existing.key_id,
        "active_key_id": verified.key_id,
        "verified": True,
        "override": verified.model_dump(mode="json"),
    }
    if as_json:
        console.print_json(data=payload)
        return
    console.print(
        f"Rotated override written to [bold]{destination}[/bold] "
        f"(key_id: {existing.key_id or 'legacy'} -> {verified.key_id}, "
        f"vehicle={verified.vehicle_id}, [green]VERIFIED[/green])"
    )


@selfcal_app.command("revoke")
def revoke(
    override_path: Annotated[
        Path | None,
        typer.Option(
            "--override",
            resolve_path=True,
            help="Signed calibration override JSON whose payload_sha256 should be revoked.",
        ),
    ] = None,
    revoke_key_id: Annotated[
        str | None,
        typer.Option(
            "--revoke-key-id",
            help="Signing key_id to revoke across all overrides.",
        ),
    ] = None,
    reason: Annotated[
        str,
        typer.Option("--reason", help="Human-readable justification for the revocation entry."),
    ] = "security revocation",
    output: Annotated[
        Path,
        typer.Option(
            "--output",
            "-o",
            resolve_path=True,
            help="Destination path for the signed revocation list JSON (appends if existing).",
        ),
    ] = Path("outputs/selfcal_crl.json"),
    secret_key: Annotated[
        str | None,
        typer.Option(
            "--secret",
            envvar="NEARFIELD360_SELFCAL_KEY",
            help="HMAC-SHA256 secret key used to sign/verify the revocation list.",
        ),
    ] = None,
    keyring_spec: Annotated[
        str | None,
        typer.Option(
            "--keyring",
            envvar="NEARFIELD360_SELFCAL_KEYRING",
            help="Comma-separated 'key_id=secret' keyring used to sign/verify the revocation list.",
        ),
    ] = None,
    key_id: Annotated[
        str | None,
        typer.Option("--key-id", help="Optional signing key_id for the revocation list."),
    ] = None,
    issuer: Annotated[
        str,
        typer.Option("--issuer", help="Issuer identifier embedded in the signed revocation list."),
    ] = "NEARFIELD360-CSMS",
    as_json: JsonOption = False,
) -> None:
    """Create or append to a signed calibration override revocation list (CRL)."""
    if override_path is None and not revoke_key_id:
        typer.secho(
            "SelfCal revoke error: provide --override and/or --revoke-key-id.",
            fg=typer.colors.RED,
            err=True,
        )
        raise typer.Exit(code=1)
    if not secret_key and not keyring_spec:
        typer.secho(
            "SelfCal revoke error: provide --secret or --keyring.",
            fg=typer.colors.RED,
            err=True,
        )
        raise typer.Exit(code=1)

    try:
        keyring = (
            OverrideKeyring.from_cli_spec(keyring_spec, active_key_id=key_id)
            if keyring_spec
            else None
        )
        now_iso = datetime.now(UTC).isoformat().replace("+00:00", "Z")
        new_entries: list[RevocationEntry] = []
        if override_path is not None:
            loaded_ov = load_signed_override(
                override_path, secret_key=secret_key, keyring=keyring, check_expiry=False
            )
            new_entries.append(
                RevocationEntry(
                    target_type=RevocationTargetType.OVERRIDE_SHA256,
                    target_value=loaded_ov.payload_sha256,
                    reason=reason,
                    revoked_utc=now_iso,
                )
            )
        if revoke_key_id:
            new_entries.append(
                RevocationEntry(
                    target_type=RevocationTargetType.KEY_ID,
                    target_value=revoke_key_id,
                    reason=reason,
                    revoked_utc=now_iso,
                )
            )

        if output.exists():
            crl = load_revocation_list(output, secret_key=secret_key, keyring=keyring)
            for entry in new_entries:
                crl = append_revocation_entry(
                    crl,
                    entry,
                    secret_key=secret_key,
                    keyring=keyring,
                    key_id=key_id,
                    updated_utc=now_iso,
                )
        else:
            crl = sign_revocation_list(
                new_entries,
                issuer=issuer,
                secret_key=secret_key,
                keyring=keyring,
                key_id=key_id,
                updated_utc=now_iso,
            )
        save_revocation_list(output, crl, overwrite=True)
        verified = load_revocation_list(output, secret_key=secret_key, keyring=keyring)
    except (ArtifactError, OSError, ValueError) as exc:
        typer.secho(f"SelfCal revoke error: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from None

    payload: dict[str, Any] = {
        "output_path": str(output),
        "verified": True,
        "entry_count": len(verified.entries),
        "revocation_list": verified.model_dump(mode="json"),
    }
    if as_json:
        console.print_json(data=payload)
        return
    console.print(
        f"Signed revocation list written to [bold]{output}[/bold] "
        f"(entries={len(verified.entries)}, issuer={verified.issuer}, [green]VERIFIED[/green])"
    )


@selfcal_app.command("ledger-verify")
def ledger_verify(
    input_path: Annotated[
        Path,
        typer.Option(
            "--input",
            "-i",
            resolve_path=True,
            help="Path to the hash-chained calibration audit ledger JSON file.",
        ),
    ],
    checkpoint_path: Annotated[
        Path | None,
        typer.Option(
            "--checkpoint",
            resolve_path=True,
            help="Optional signed checkpoint anchor JSON to detect truncation or prefix forks.",
        ),
    ] = None,
    secret_key: Annotated[
        str | None,
        typer.Option(
            "--key",
            envvar="NEARFIELD360_SELFCAL_KEY",
            help="HMAC secret key for verifying --checkpoint.",
        ),
    ] = None,
    keyring_spec: Annotated[
        str | None,
        typer.Option(
            "--keyring",
            envvar="NEARFIELD360_SELFCAL_KEYRING",
            help="Keyring spec 'active_id:id1=secret1,id2=secret2' for verifying --checkpoint.",
        ),
    ] = None,
    as_json: JsonOption = False,
) -> None:
    """Verify SHA-256 hash-chain integrity and optional signed checkpoint anchor."""
    try:
        ledger = CalibrationAuditLedger.load(input_path, require_valid=False)
        keyring = OverrideKeyring.from_cli_spec(keyring_spec) if keyring_spec else None
        checkpoint = None
        if checkpoint_path is not None:
            if keyring is None and not secret_key:
                raise ValueError(
                    "provide --key (NEARFIELD360_SELFCAL_KEY) or "
                    "--keyring (NEARFIELD360_SELFCAL_KEYRING) when using --checkpoint"
                )
            checkpoint = load_ledger_checkpoint(
                checkpoint_path,
                secret_key=secret_key,
                keyring=keyring,
                require_verified=False,
            )
    except (ArtifactError, OSError, ValueError) as exc:
        typer.secho(f"SelfCal ledger error: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from None

    result = ledger.verify()
    checkpoint_ok: bool | None = None
    checkpoint_reason: str | None = None
    if checkpoint is not None:
        checkpoint_ok, checkpoint_reason = verify_ledger_against_checkpoint(
            ledger,
            checkpoint,
            secret_key=secret_key,
            keyring=keyring,
        )

    overall_valid = result.valid and (checkpoint_ok is not False)
    payload: dict[str, Any] = {
        "input_path": str(input_path),
        **result.model_dump(mode="json"),
        "valid": overall_valid,
    }
    if checkpoint_path is not None:
        payload["checkpoint_path"] = str(checkpoint_path)
        payload["checkpoint_valid"] = checkpoint_ok
        payload["checkpoint_reason"] = checkpoint_reason

    if as_json:
        console.print_json(data=payload)
    else:
        status_label = "[green]VALID[/green]" if overall_valid else "[red]TAMPERED[/red]"
        console.print(
            f"Calibration Audit Ledger ({input_path}): {status_label} "
            f"(entries={result.entry_count}, tip={(result.tip_hash or 'genesis')[:12]}...)"
        )
        if not result.valid and result.reason:
            console.print(f"  Failure at seq={result.first_broken_seq}: {result.reason}")
        if checkpoint_ok is False and checkpoint_reason:
            console.print(f"  Checkpoint failure: {checkpoint_reason}")
    if not overall_valid:
        raise typer.Exit(code=1)


@selfcal_app.command("ledger-checkpoint")
def ledger_checkpoint(
    input_path: Annotated[
        Path,
        typer.Option(
            "--input",
            "-i",
            resolve_path=True,
            help="Path to the hash-chained calibration audit ledger JSON file.",
        ),
    ],
    output: Annotated[
        Path,
        typer.Option(
            "--output",
            "-o",
            resolve_path=True,
            help="Destination JSON path for the signed ledger checkpoint anchor.",
        ),
    ],
    secret_key: Annotated[
        str | None,
        typer.Option(
            "--key",
            envvar="NEARFIELD360_SELFCAL_KEY",
            help="HMAC secret key for signing the checkpoint.",
        ),
    ] = None,
    keyring_spec: Annotated[
        str | None,
        typer.Option(
            "--keyring",
            envvar="NEARFIELD360_SELFCAL_KEYRING",
            help="Keyring spec 'active_id:id1=secret1,id2=secret2' for rotated signing keys.",
        ),
    ] = None,
    key_id: Annotated[
        str | None,
        typer.Option("--key-id", help="Explicit key ID to record/select from keyring."),
    ] = None,
    issuer: Annotated[
        str,
        typer.Option("--issuer", help="Issuer identifier recorded in the checkpoint."),
    ] = "NEARFIELD360-DSSAD",
    as_json: JsonOption = False,
) -> None:
    """Create and persist an HMAC-signed anti-truncation checkpoint for an audit ledger."""
    try:
        keyring = OverrideKeyring.from_cli_spec(keyring_spec) if keyring_spec else None
        if keyring is None and not secret_key:
            raise ValueError(
                "provide --key (NEARFIELD360_SELFCAL_KEY) or "
                "--keyring (NEARFIELD360_SELFCAL_KEYRING)"
            )
        ledger = CalibrationAuditLedger.load(input_path, require_valid=True)
        cp = create_ledger_checkpoint(
            ledger,
            issuer=issuer,
            secret_key=secret_key,
            keyring=keyring,
            key_id=key_id,
        )
        save_ledger_checkpoint(output, cp, overwrite=True)
        verified = load_ledger_checkpoint(output, secret_key=secret_key, keyring=keyring)
    except (ArtifactError, OSError, ValueError) as exc:
        typer.secho(f"SelfCal ledger-checkpoint error: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from None

    payload: dict[str, Any] = {
        "output_path": str(output),
        "verified": True,
        "checkpoint": verified.model_dump(mode="json"),
    }
    if as_json:
        console.print_json(data=payload)
        return
    console.print(
        f"Signed ledger checkpoint written to [bold]{output}[/bold] "
        f"(entries={verified.entry_count}, tip={verified.tip_hash[:12]}..., "
        f"[green]VERIFIED[/green])"
    )


@selfcal_app.command("crl-verify")
def crl_verify(
    input_path: Annotated[
        Path,
        typer.Option(
            "--input",
            "-i",
            resolve_path=True,
            help="Path to the signed calibration override revocation list JSON file.",
        ),
    ],
    secret_key: Annotated[
        str | None,
        typer.Option(
            "--key",
            envvar="NEARFIELD360_SELFCAL_KEY",
            help="HMAC secret key for verifying the revocation list.",
        ),
    ] = None,
    keyring_spec: Annotated[
        str | None,
        typer.Option(
            "--keyring",
            envvar="NEARFIELD360_SELFCAL_KEYRING",
            help="Keyring spec 'active_id:id1=secret1,id2=secret2' for rotated signing keys.",
        ),
    ] = None,
    as_json: JsonOption = False,
) -> None:
    """Inspect and cryptographically verify a signed calibration override revocation list."""
    try:
        keyring = OverrideKeyring.from_cli_spec(keyring_spec) if keyring_spec else None
        if keyring is None and not secret_key:
            raise ValueError(
                "provide --key (NEARFIELD360_SELFCAL_KEY) or "
                "--keyring (NEARFIELD360_SELFCAL_KEYRING)"
            )
        crl = load_revocation_list(
            input_path,
            secret_key=secret_key,
            keyring=keyring,
            require_verified=False,
        )
    except (ArtifactError, OSError, ValueError) as exc:
        typer.secho(f"SelfCal crl-verify error: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from None

    reason: str | None = None
    if keyring is not None and keyring.key_for(crl.key_id) is None:
        valid = False
        reason = f"unknown revocation list key_id: {crl.key_id}"
    elif not verify_revocation_list(crl, secret_key=secret_key, keyring=keyring):
        valid = False
        reason = "invalid revocation list signature"
    else:
        valid = True

    payload: dict[str, Any] = {
        "input_path": str(input_path),
        "valid": valid,
        "reason": reason,
        "issuer": crl.issuer,
        "key_id": crl.key_id,
        "updated_utc": crl.updated_utc,
        "entry_count": len(crl.entries),
        "entries": [entry.model_dump(mode="json") for entry in crl.entries],
    }
    if as_json:
        console.print_json(data=payload)
    else:
        status_label = "[green]VALID[/green]" if valid else "[red]INVALID[/red]"
        console.print(
            f"Signed Revocation List ({input_path}): {status_label} "
            f"(entries={len(crl.entries)}, issuer={crl.issuer}, key_id={crl.key_id})"
        )
        if not valid and reason:
            console.print(f"  Failure: {reason}")
    if not valid:
        raise typer.Exit(code=1)


@selfcal_app.command("ledger-query")
def ledger_query(
    input_path: Annotated[
        Path,
        typer.Option(
            "--input",
            "-i",
            resolve_path=True,
            help="Path to the hash-chained calibration audit ledger JSON file.",
        ),
    ],
    vehicle_id: Annotated[
        str | None,
        typer.Option("--vehicle-id", help="Filter entries matching this vehicle ID."),
    ] = None,
    event_types: Annotated[
        list[LedgerEventType] | None,
        typer.Option("--event-type", help="Filter entries matching event type (repeatable)."),
    ] = None,
    key_id: Annotated[
        str | None,
        typer.Option("--key-id", help="Filter entries signed with this key ID."),
    ] = None,
    camera: Annotated[
        str | None,
        typer.Option("--camera", help="Filter entries involving this camera ID (e.g. FV)."),
    ] = None,
    since_utc: Annotated[
        str | None,
        typer.Option("--since-utc", help="Include entries at or after this ISO-8601 UTC time."),
    ] = None,
    until_utc: Annotated[
        str | None,
        typer.Option("--until-utc", help="Include entries at or before this ISO-8601 UTC time."),
    ] = None,
    as_json: JsonOption = False,
) -> None:
    """Filter and summarize calibration audit ledger entries for forensic investigation."""
    try:
        ledger = CalibrationAuditLedger.load(input_path, require_valid=True)
        query = LedgerQueryFilter(
            vehicle_id=vehicle_id,
            event_types=tuple(event_types or ()),
            key_id=key_id,
            camera=camera,
            since_utc=since_utc,
            until_utc=until_utc,
        )
        matched = filter_ledger_entries(ledger.entries, query)
        summary = summarize_ledger_entries(matched, total_scanned=len(ledger.entries))
    except (ArtifactError, OSError, ValueError) as exc:
        typer.secho(f"SelfCal ledger-query error: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from None

    payload: dict[str, Any] = {
        "input_path": str(input_path),
        "summary": summary.model_dump(mode="json"),
        "entries": [entry.model_dump(mode="json") for entry in matched],
    }
    if as_json:
        console.print_json(data=payload)
        return
    table = Table(title=f"Audit Ledger Query ({summary.matched_count}/{summary.total_scanned})")
    table.add_column("Seq", justify="right")
    table.add_column("Timestamp UTC")
    table.add_column("Vehicle")
    table.add_column("Event")
    table.add_column("Key")
    table.add_column("Cameras")
    for entry in matched:
        table.add_row(
            str(entry.seq),
            entry.timestamp_utc,
            entry.vehicle_id,
            entry.event_type.value,
            entry.key_id or "-",
            ",".join(entry.cameras) or "-",
        )
    console.print(table)


@selfcal_app.command("bundle-export")
def bundle_export(
    ledger_path: Annotated[
        Path,
        typer.Option(
            "--ledger",
            resolve_path=True,
            help="Path to the hash-chained calibration audit ledger JSON file.",
        ),
    ],
    checkpoint_path: Annotated[
        Path,
        typer.Option(
            "--checkpoint",
            resolve_path=True,
            help="Path to the signed anti-truncation ledger checkpoint JSON file.",
        ),
    ],
    output: Annotated[
        Path,
        typer.Option(
            "--output",
            "-o",
            resolve_path=True,
            help="Destination JSON path for the sealed forensic compliance bundle.",
        ),
    ],
    crl_path: Annotated[
        Path | None,
        typer.Option(
            "--crl",
            resolve_path=True,
            help="Optional signed revocation list (CRL) JSON file to include in the bundle.",
        ),
    ] = None,
    secret_key: Annotated[
        str | None,
        typer.Option(
            "--key",
            envvar="NEARFIELD360_SELFCAL_KEY",
            help="HMAC secret key for verifying inputs and sealing the bundle.",
        ),
    ] = None,
    keyring_spec: Annotated[
        str | None,
        typer.Option(
            "--keyring",
            envvar="NEARFIELD360_SELFCAL_KEYRING",
            help="Keyring spec 'active_id:id1=secret1,id2=secret2' for rotated signing keys.",
        ),
    ] = None,
    key_id: Annotated[
        str | None,
        typer.Option("--key-id", help="Explicit key ID to record/select from keyring."),
    ] = None,
    issuer: Annotated[
        str,
        typer.Option("--issuer", help="Issuer identifier recorded in the compliance bundle."),
    ] = "NEARFIELD360-DSSAD",
    as_json: JsonOption = False,
) -> None:
    """Seal an audit ledger, checkpoint, and optional CRL into a signed compliance bundle."""
    try:
        keyring = OverrideKeyring.from_cli_spec(keyring_spec) if keyring_spec else None
        if keyring is None and not secret_key:
            raise ValueError(
                "provide --key (NEARFIELD360_SELFCAL_KEY) or "
                "--keyring (NEARFIELD360_SELFCAL_KEYRING)"
            )
        ledger = CalibrationAuditLedger.load(ledger_path, require_valid=True)
        checkpoint = load_ledger_checkpoint(
            checkpoint_path, secret_key=secret_key, keyring=keyring
        )
        crl = (
            load_revocation_list(crl_path, secret_key=secret_key, keyring=keyring)
            if crl_path is not None
            else None
        )
        bundle = build_forensic_bundle(
            ledger,
            checkpoint,
            revocation_list=crl,
            issuer=issuer,
            secret_key=secret_key,
            keyring=keyring,
            key_id=key_id,
        )
        save_forensic_bundle(output, bundle, overwrite=True)
        verified = load_forensic_bundle(output, secret_key=secret_key, keyring=keyring)
    except (ArtifactError, OSError, ValueError) as exc:
        typer.secho(f"SelfCal bundle-export error: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from None

    payload: dict[str, Any] = {
        "output_path": str(output),
        "verified": True,
        "entry_count": verified.ledger_entry_count,
        "tip_hash": verified.ledger_tip_hash,
        "has_crl": verified.revocation_list is not None,
        "key_id": verified.key_id,
        "payload_sha256": verified.payload_sha256,
    }
    if as_json:
        console.print_json(data=payload)
        return
    console.print(
        f"Sealed forensic bundle written to [bold]{output}[/bold] "
        f"(entries={verified.ledger_entry_count}, crl={verified.revocation_list is not None}, "
        f"[green]SEALED[/green])"
    )


@selfcal_app.command("bundle-verify")
def bundle_verify(
    input_path: Annotated[
        Path,
        typer.Option(
            "--input",
            "-i",
            resolve_path=True,
            help="Path to the sealed forensic compliance bundle JSON file.",
        ),
    ],
    secret_key: Annotated[
        str | None,
        typer.Option(
            "--key",
            envvar="NEARFIELD360_SELFCAL_KEY",
            help="HMAC secret key for verifying the compliance bundle.",
        ),
    ] = None,
    keyring_spec: Annotated[
        str | None,
        typer.Option(
            "--keyring",
            envvar="NEARFIELD360_SELFCAL_KEYRING",
            help="Keyring spec 'active_id:id1=secret1,id2=secret2' for rotated signing keys.",
        ),
    ] = None,
    as_json: JsonOption = False,
) -> None:
    """Verify a sealed compliance bundle's HMAC, ledger chain, checkpoint, and optional CRL."""
    try:
        keyring = OverrideKeyring.from_cli_spec(keyring_spec) if keyring_spec else None
        if keyring is None and not secret_key:
            raise ValueError(
                "provide --key (NEARFIELD360_SELFCAL_KEY) or "
                "--keyring (NEARFIELD360_SELFCAL_KEYRING)"
            )
        bundle = load_forensic_bundle(
            input_path,
            secret_key=secret_key,
            keyring=keyring,
            require_verified=False,
        )
    except (ArtifactError, OSError, ValueError) as exc:
        typer.secho(f"SelfCal bundle-verify error: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from None

    valid, reason = verify_forensic_bundle(bundle, secret_key=secret_key, keyring=keyring)
    payload: dict[str, Any] = {
        "input_path": str(input_path),
        "valid": valid,
        "reason": reason,
        "issuer": bundle.issuer,
        "key_id": bundle.key_id,
        "exported_utc": bundle.exported_utc,
        "entry_count": bundle.ledger_entry_count,
        "tip_hash": bundle.ledger_tip_hash,
        "has_crl": bundle.revocation_list is not None,
    }
    if as_json:
        console.print_json(data=payload)
    else:
        status_label = "[green]VALID[/green]" if valid else "[red]INVALID[/red]"
        console.print(
            f"Forensic Compliance Bundle ({input_path}): {status_label} "
            f"(entries={bundle.ledger_entry_count}, crl={bundle.revocation_list is not None}, "
            f"issuer={bundle.issuer})"
        )
        if not valid and reason:
            console.print(f"  Failure: {reason}")
    if not valid:
        raise typer.Exit(code=1)
