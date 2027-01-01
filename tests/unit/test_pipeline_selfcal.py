"""Integration tests for four-camera surround pipeline runner with --selfcal option."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
from typer.testing import CliRunner

from nearfield360.cli import app
from nearfield360.data.woodscape import CameraId
from nearfield360.selfcal import (
    RotationDelta,
    demo_fisheye_camera,
    demo_parking_aisle_polylines,
    render_synthetic_semantic_mask,
    save_signed_override,
    sign_calibration_override,
)
from nearfield360.utils.artifacts import read_json

runner = CliRunner()

_DOWN_QUATERNION = [1.0, 0.0, 0.0, 0.0]
_CAMERAS = ("FV", "RV", "MVL", "MVR")


def _write_four_camera_frame(root: Path, frame_id: str) -> None:
    (root / "rgb_images").mkdir(parents=True, exist_ok=True)
    (root / "calibration_data").mkdir(parents=True, exist_ok=True)
    (root / "semantic_annotations/gtLabels").mkdir(parents=True, exist_ok=True)
    (root / "detection_annotations").mkdir(parents=True, exist_ok=True)

    img = np.zeros((2, 3, 3), dtype=np.uint8)
    mask = np.array([[1, 1, 1], [6, 6, 6]], dtype=np.uint8)

    for cam in _CAMERAS:
        stem = f"{frame_id}_{cam}"
        cv2.imwrite(str(root / f"rgb_images/{stem}.png"), img)
        cv2.imwrite(str(root / f"semantic_annotations/gtLabels/{stem}.png"), mask)
        calib = root / f"calibration_data/{stem}.json"
        calib.write_text(
            json.dumps(
                {
                    "extrinsic": {
                        "quaternion": _DOWN_QUATERNION,
                        "translation": [0.0, 0.0, 1.0],
                    },
                    "intrinsic": {
                        "aspect_ratio": 1.0,
                        "cx_offset": 0.0,
                        "cy_offset": 0.0,
                        "height": 2,
                        "k1": 100.0,
                        "k2": 0.0,
                        "k3": 0.0,
                        "k4": 0.0,
                        "model": "radial_poly",
                        "poly_order": 4,
                        "width": 3,
                    },
                    "name": cam,
                }
            ),
            encoding="utf-8",
        )
        (root / f"detection_annotations/{stem}.txt").write_text(
            "vehicles,0,40,40,60,80\n",
            encoding="utf-8",
        )


def test_pipeline_run_with_selfcal_and_hud_png(tmp_path: Path) -> None:
    dataset = tmp_path / "dataset"
    _write_four_camera_frame(dataset, "00001")
    output = tmp_path / "pipeline_selfcal_report.json"
    hud_png = tmp_path / "selfcal_hud.png"

    result = runner.invoke(
        app,
        [
            "pipeline",
            "run",
            "--root",
            str(dataset),
            "--output",
            str(output),
            "--selfcal",
            "--selfcal-png",
            str(hud_png),
        ],
    )

    assert result.exit_code == 0
    assert "Pipeline complete" in result.stdout
    assert "SelfCal complete:" in result.stdout

    payload = read_json(output)
    assert payload["samples"]["selfcal"] is True
    assert "selfcal_ms" in payload["timings"]
    assert payload["selfcal"]["status"] == "COMPLETED"
    assert payload["selfcal"]["frames_processed"] == 1
    assert set(payload["selfcal"]["cameras"].keys()) == set(_CAMERAS)
    assert set(payload["selfcal"]["evidence_weights"].keys()) == set(_CAMERAS)

    decoded = cv2.imread(str(hud_png))
    assert decoded is not None and decoded.shape == (720, 1280, 3)


def test_pipeline_run_without_selfcal(tmp_path: Path) -> None:
    dataset = tmp_path / "dataset"
    _write_four_camera_frame(dataset, "00001")
    output = tmp_path / "pipeline_no_selfcal_report.json"

    result = runner.invoke(
        app,
        [
            "pipeline",
            "run",
            "--root",
            str(dataset),
            "--output",
            str(output),
            "--no-selfcal",
        ],
    )

    assert result.exit_code == 0
    assert "SelfCal complete:" not in result.stdout
    payload = read_json(output)
    assert "selfcal" not in payload
    assert "selfcal_ms" not in payload["timings"]


def test_pipeline_run_selfcal_compensates_drifted_front_camera_across_frames(
    tmp_path: Path,
) -> None:
    dataset = tmp_path / "drifted_dataset"
    front_cam = demo_fisheye_camera(CameraId.FRONT)
    drifted_mask = render_synthetic_semantic_mask(
        front_cam,
        demo_parking_aisle_polylines(),
        RotationDelta.from_degrees(pitch=1.4),
        line_thickness_px=3,
        seed=0,
    )
    drifted_rgb = np.zeros((966, 1280, 3), dtype=np.uint8)
    front_calib = {
        "extrinsic": {
            "quaternion": [-0.5, 0.5, -0.5, 0.5],
            "translation": [3.6, 0.0, 0.8],
        },
        "intrinsic": {
            "aspect_ratio": 1.0,
            "cx_offset": 0.0,
            "cy_offset": 0.0,
            "height": 966,
            "k1": 420.0,
            "k2": 0.0,
            "k3": 0.0,
            "k4": 0.0,
            "model": "radial_poly",
            "poly_order": 4,
            "width": 1280,
        },
        "name": "FV",
    }

    for frame_id in ("00001", "00002", "00003"):
        _write_four_camera_frame(dataset, frame_id)
        cv2.imwrite(str(dataset / f"rgb_images/{frame_id}_FV.png"), drifted_rgb)
        cv2.imwrite(str(dataset / f"semantic_annotations/gtLabels/{frame_id}_FV.png"), drifted_mask)
        (dataset / f"calibration_data/{frame_id}_FV.json").write_text(
            json.dumps(front_calib), encoding="utf-8"
        )

    output = tmp_path / "drifted_report.json"
    result = runner.invoke(
        app,
        [
            "pipeline",
            "run",
            "--root",
            str(dataset),
            "--samples",
            "3",
            "--output",
            str(output),
            "--selfcal",
        ],
    )

    assert result.exit_code == 0
    payload = read_json(output)
    assert payload["selfcal"]["frames_processed"] == 3
    assert payload["selfcal"]["closed_loop_feedback"] is True
    assert payload["selfcal"]["compensated_camera_frames"] >= 1
    assert "FV" in payload["selfcal"]["compensated_cameras"]
    assert payload["selfcal"]["evidence_weights"]["FV"] == 1.0
    assert payload["selfcal"]["cameras"]["FV"]["icp_converged"] is True


def test_pipeline_run_selfcal_actively_discounts_bayesian_occupancy_evidence(
    tmp_path: Path,
) -> None:
    dataset = tmp_path / "discount_dataset"
    _write_four_camera_frame(dataset, "00001")
    out_off = tmp_path / "off.json"
    out_on = tmp_path / "on.json"

    res_off = runner.invoke(
        app, ["pipeline", "run", "--root", str(dataset), "--output", str(out_off), "--no-selfcal"]
    )
    res_on = runner.invoke(
        app, ["pipeline", "run", "--root", str(dataset), "--output", str(out_on), "--selfcal"]
    )

    assert res_off.exit_code == 0 and res_on.exit_code == 0
    p_off = read_json(out_off)
    p_on = read_json(out_on)
    # All 4 tiny synthetic cameras are UNOBSERVABLE (weight=0.5), so halving
    # Bayesian evidence mass strictly increases posterior uncertainty.
    assert p_on["selfcal"]["closed_loop_feedback"] is True
    assert p_on["evidence"]["mean_uncertainty"] > p_off["evidence"]["mean_uncertainty"]
    assert p_on["evidence"]["max_uncertainty"] > p_off["evidence"]["max_uncertainty"]


def test_pipeline_run_selfcal_suppresses_tracks_from_fault_quarantined_camera(
    tmp_path: Path,
) -> None:
    dataset = tmp_path / "fault_dataset"
    _write_four_camera_frame(dataset, "00001")
    # Clear detections on healthy cameras; place vehicle detection only on faulted FV
    for cam in ("RV", "MVL", "MVR"):
        (dataset / f"detection_annotations/00001_{cam}.txt").write_text("", encoding="utf-8")

    front_cam = demo_fisheye_camera(CameraId.FRONT)
    fault_mask = render_synthetic_semantic_mask(
        front_cam,
        demo_parking_aisle_polylines(),
        RotationDelta.from_degrees(yaw=3.5),
        line_thickness_px=3,
        seed=0,
    )
    cv2.imwrite(str(dataset / "rgb_images/00001_FV.png"), np.zeros((966, 1280, 3), dtype=np.uint8))
    cv2.imwrite(str(dataset / "semantic_annotations/gtLabels/00001_FV.png"), fault_mask)
    (dataset / "calibration_data/00001_FV.json").write_text(
        json.dumps(
            {
                "extrinsic": {
                    "quaternion": [-0.5, 0.5, -0.5, 0.5],
                    "translation": [3.6, 0.0, 0.8],
                },
                "intrinsic": {
                    "aspect_ratio": 1.0,
                    "cx_offset": 0.0,
                    "cy_offset": 0.0,
                    "height": 966,
                    "k1": 420.0,
                    "k2": 0.0,
                    "k3": 0.0,
                    "k4": 0.0,
                    "model": "radial_poly",
                    "poly_order": 4,
                    "width": 1280,
                },
                "name": "FV",
            }
        ),
        encoding="utf-8",
    )
    (dataset / "detection_annotations/00001_FV.txt").write_text(
        "vehicles,0,580,550,700,720\n", encoding="utf-8"
    )

    output = tmp_path / "fault_report.json"
    result = runner.invoke(
        app,
        ["pipeline", "run", "--root", str(dataset), "--output", str(output), "--selfcal"],
        env={"NEARFIELD360_SELFCAL__ASSOCIATION_GATE_START_M": "2.5"},
    )

    assert result.exit_code == 0
    payload = read_json(output)
    assert "FV" in payload["selfcal"]["quarantined_cameras"]
    assert payload["selfcal"]["quarantined_camera_frames"] == 1
    assert payload["selfcal"]["evidence_weights"]["FV"] == 0.0
    assert payload["summary"]["total_active_tracks"] == 0


def test_pipeline_run_selfcal_signed_override_roundtrip_and_crossview(tmp_path: Path) -> None:
    dataset = tmp_path / "roundtrip_dataset"
    front_cam = demo_fisheye_camera(CameraId.FRONT)
    drifted_mask = render_synthetic_semantic_mask(
        front_cam,
        demo_parking_aisle_polylines(),
        RotationDelta.from_degrees(pitch=1.4),
        line_thickness_px=3,
        seed=0,
    )
    drifted_rgb = np.zeros((966, 1280, 3), dtype=np.uint8)
    front_calib = {
        "extrinsic": {"quaternion": [-0.5, 0.5, -0.5, 0.5], "translation": [3.6, 0.0, 0.8]},
        "intrinsic": {
            "aspect_ratio": 1.0,
            "cx_offset": 0.0,
            "cy_offset": 0.0,
            "height": 966,
            "k1": 420.0,
            "k2": 0.0,
            "k3": 0.0,
            "k4": 0.0,
            "model": "radial_poly",
            "poly_order": 4,
            "width": 1280,
        },
        "name": "FV",
    }
    for frame_id in ("00001", "00002", "00003"):
        _write_four_camera_frame(dataset, frame_id)
        cv2.imwrite(str(dataset / f"rgb_images/{frame_id}_FV.png"), drifted_rgb)
        cv2.imwrite(str(dataset / f"semantic_annotations/gtLabels/{frame_id}_FV.png"), drifted_mask)
        (dataset / f"calibration_data/{frame_id}_FV.json").write_text(
            json.dumps(front_calib), encoding="utf-8"
        )

    hmac_key = "pipeline-e2e-hmac-material"
    override_path = tmp_path / "signed_override.json"
    out_run1 = tmp_path / "run1.json"
    res1 = runner.invoke(
        app,
        [
            "pipeline",
            "run",
            "--root",
            str(dataset),
            "--samples",
            "3",
            "--output",
            str(out_run1),
            "--selfcal-save-override",
            str(override_path),
            "--selfcal-key",
            hmac_key,
            "--selfcal-vehicle-id",
            "VEH-E2E-01",
            "--selfcal-crossview",
        ],
    )
    assert res1.exit_code == 0
    assert override_path.exists()
    assert "Wrote signed calibration override" in res1.stdout
    assert "CrossView audit:" in res1.stdout
    assert hmac_key not in res1.stdout

    p1 = read_json(out_run1)
    assert hmac_key not in json.dumps(p1)
    assert p1["selfcal"]["override_saved_path"] == str(override_path)
    assert p1["selfcal"]["crossview_report"] is not None
    assert "FV" in p1["selfcal"]["compensated_cameras"]

    # Run 2 (1 frame only): warm-starts FV from signed override BEFORE frame 1
    out_run2 = tmp_path / "run2.json"
    res2 = runner.invoke(
        app,
        [
            "pipeline",
            "run",
            "--root",
            str(dataset),
            "--samples",
            "1",
            "--output",
            str(out_run2),
            "--selfcal-override",
            str(override_path),
        ],
        env={"NEARFIELD360_SELFCAL_KEY": hmac_key},
    )
    assert res2.exit_code == 0
    p2 = read_json(out_run2)
    assert p2["selfcal"]["frames_processed"] == 1
    assert p2["selfcal"]["override_loaded"] is True
    assert p2["selfcal"]["override_vehicle_id"] == "VEH-E2E-01"
    assert p2["selfcal"]["override_applied_cameras"] == ["FV"]
    assert p2["selfcal"]["compensated_cameras"] == ["FV"]
    assert p2["selfcal"]["compensated_camera_frames"] == 1
    assert p2["selfcal"]["evidence_weights"]["FV"] == 1.0


def test_pipeline_run_selfcal_override_fails_closed_on_missing_key_or_tamper(
    tmp_path: Path,
) -> None:
    dataset = tmp_path / "tamper_dataset"
    _write_four_camera_frame(dataset, "00001")
    override_path = tmp_path / "override.json"
    out_missing = tmp_path / "missing_key.json"

    res_missing = runner.invoke(
        app,
        [
            "pipeline",
            "run",
            "--root",
            str(dataset),
            "--output",
            str(out_missing),
            "--selfcal-save-override",
            str(override_path),
        ],
    )
    assert res_missing.exit_code == 1
    assert not out_missing.exists()

    # Save a valid override, then tamper with vehicle_id and verify fail-closed rejection
    hmac_key = "tamper-test-hmac-material"
    out_ok = tmp_path / "ok.json"
    res_ok = runner.invoke(
        app,
        [
            "pipeline",
            "run",
            "--root",
            str(dataset),
            "--output",
            str(out_ok),
            "--selfcal-save-override",
            str(override_path),
            "--selfcal-key",
            hmac_key,
        ],
    )
    assert res_ok.exit_code == 0

    tampered = read_json(override_path)
    tampered["vehicle_id"] = "VEH-TAMPERED"
    override_path.write_text(json.dumps(tampered), encoding="utf-8")

    out_tamper = tmp_path / "tamper_out.json"
    res_tamper = runner.invoke(
        app,
        [
            "pipeline",
            "run",
            "--root",
            str(dataset),
            "--output",
            str(out_tamper),
            "--selfcal-override",
            str(override_path),
            "--selfcal-key",
            hmac_key,
        ],
    )
    assert res_tamper.exit_code == 1
    assert not out_tamper.exists()


def test_pipeline_run_selfcal_keyring_round_trip_and_expired_rejection(tmp_path: Path) -> None:
    dataset = tmp_path / "keyring_dataset"
    _write_four_camera_frame(dataset, "00001")
    k1_material = "pipeline-keyring-material-v1"
    k2_material = "pipeline-keyring-material-v2"
    keyring_spec = f"k1={k1_material},k2={k2_material}"

    ov_k1 = tmp_path / "ov_k1.json"
    out_1 = tmp_path / "out_1.json"
    res_1 = runner.invoke(
        app,
        [
            "pipeline",
            "run",
            "--root",
            str(dataset),
            "--output",
            str(out_1),
            "--selfcal-save-override",
            str(ov_k1),
            "--selfcal-keyring",
            keyring_spec,
            "--selfcal-key-id",
            "k1",
            "--selfcal-ttl-hours",
            "24",
            "--selfcal-crossview-rollback",
        ],
    )
    assert res_1.exit_code == 0, res_1.stdout
    saved_k1 = read_json(ov_k1)
    assert saved_k1["key_id"] == "k1"
    assert saved_k1["expires_utc"] is not None
    p1 = read_json(out_1)
    assert p1["selfcal"]["crossview_rollback"] is not None
    assert "before_report" in p1["selfcal"]["crossview_rollback"]
    assert "after_report" in p1["selfcal"]["crossview_rollback"]

    # Reload k1-signed override using dual keyring (active=k2) and persist rotated k2 override
    ov_k2 = tmp_path / "ov_k2.json"
    out_2 = tmp_path / "out_2.json"
    res_2 = runner.invoke(
        app,
        [
            "pipeline",
            "run",
            "--root",
            str(dataset),
            "--output",
            str(out_2),
            "--selfcal-override",
            str(ov_k1),
            "--selfcal-save-override",
            str(ov_k2),
            "--selfcal-keyring",
            keyring_spec,
            "--selfcal-ttl-hours",
            "48",
        ],
    )
    assert res_2.exit_code == 0, res_2.stdout
    p2 = read_json(out_2)
    assert p2["selfcal"]["override_loaded"] is True
    assert p2["selfcal"]["override_key_id"] == "k1"
    assert read_json(ov_k2)["key_id"] == "k2"

    # Expired override fails closed
    expired_path = tmp_path / "expired.json"
    expired_ov = sign_calibration_override(
        {CameraId.FRONT: RotationDelta.from_degrees(pitch=1.0)},
        vehicle_id="VEH-EXPIRED",
        secret_key=k1_material,
        key_id="k1",
        created_utc="2020-01-01T00:00:00Z",
        expires_utc="2020-01-02T00:00:00Z",
    )
    save_signed_override(expired_path, expired_ov)
    out_exp = tmp_path / "out_exp.json"
    res_exp = runner.invoke(
        app,
        [
            "pipeline",
            "run",
            "--root",
            str(dataset),
            "--output",
            str(out_exp),
            "--selfcal-override",
            str(expired_path),
            "--selfcal-keyring",
            keyring_spec,
        ],
    )
    assert res_exp.exit_code == 1
    assert not out_exp.exists()

    # Malformed keyring fails closed
    res_bad_ring = runner.invoke(
        app,
        [
            "pipeline",
            "run",
            "--root",
            str(dataset),
            "--output",
            str(tmp_path / "bad_ring.json"),
            "--selfcal-override",
            str(ov_k1),
            "--selfcal-keyring",
            "malformed-no-equals",
        ],
    )
    assert res_bad_ring.exit_code == 1


def test_pipeline_run_selfcal_revocation_list_and_audit_ledger(tmp_path: Path) -> None:
    from nearfield360.selfcal import (
        CalibrationAuditLedger,
        RevocationEntry,
        RevocationTargetType,
        append_revocation_entry,
        save_revocation_list,
        sign_revocation_list,
    )

    dataset = tmp_path / "crl_ledger_dataset"
    _write_four_camera_frame(dataset, "00001")

    k1_material = "pipeline-crl-hmac-k1"
    keyring_spec = f"k1={k1_material}"
    ov_path = tmp_path / "ov_k1.json"
    signed_ov = sign_calibration_override(
        {CameraId.FRONT: RotationDelta.from_degrees(pitch=0.6)},
        vehicle_id="VEH-CRL-LEDGER",
        secret_key=k1_material,
        key_id="k1",
    )
    save_signed_override(ov_path, signed_ov)

    crl_path = tmp_path / "crl.json"
    clean_crl = sign_revocation_list([], secret_key=k1_material, key_id="k1")
    save_revocation_list(crl_path, clean_crl, overwrite=True)

    ledger_path = tmp_path / "selfcal_ledger.json"
    saved_ov_path = tmp_path / "exported_ov.json"
    out_ok = tmp_path / "out_ok.json"
    res_ok = runner.invoke(
        app,
        [
            "pipeline",
            "run",
            "--root",
            str(dataset),
            "--output",
            str(out_ok),
            "--selfcal-override",
            str(ov_path),
            "--selfcal-save-override",
            str(saved_ov_path),
            "--selfcal-keyring",
            keyring_spec,
            "--selfcal-revocation-list",
            str(crl_path),
            "--selfcal-ledger",
            str(ledger_path),
        ],
    )
    assert res_ok.exit_code == 0, res_ok.stdout
    payload = read_json(out_ok)
    assert payload["selfcal"]["revocation_checked"] is True
    assert payload["selfcal"]["ledger_entries_appended"] == 2
    ledger = CalibrationAuditLedger.load(ledger_path)
    assert ledger.verify().valid is True
    assert payload["selfcal"]["ledger_tip_hash"] == ledger.tip_hash
    assert [e.event_type.value for e in ledger.entries] == ["PRELOADED", "EXPORTED"]

    # Revoke the override digest -> pipeline fails closed and logs REVOKED_REJECTED
    revoked_crl = append_revocation_entry(
        clean_crl,
        RevocationEntry(
            target_type=RevocationTargetType.OVERRIDE_SHA256,
            target_value=signed_ov.payload_sha256,
            reason="field recall",
            revoked_utc="2026-12-26T12:00:00Z",
        ),
        secret_key=k1_material,
        key_id="k1",
    )
    save_revocation_list(crl_path, revoked_crl, overwrite=True)
    out_revoked = tmp_path / "out_revoked.json"
    res_rev = runner.invoke(
        app,
        [
            "pipeline",
            "run",
            "--root",
            str(dataset),
            "--output",
            str(out_revoked),
            "--selfcal-override",
            str(ov_path),
            "--selfcal-keyring",
            keyring_spec,
            "--selfcal-revocation-list",
            str(crl_path),
            "--selfcal-ledger",
            str(ledger_path),
        ],
    )
    assert res_rev.exit_code == 1
    assert not out_revoked.exists()
    ledger_after = CalibrationAuditLedger.load(ledger_path)
    assert ledger_after.verify().valid is True
    assert len(ledger_after.entries) == 3
    assert ledger_after.entries[-1].event_type.value == "REVOKED_REJECTED"

    # Tampered ledger fails closed before pipeline runs
    raw_ledger = json.loads(ledger_path.read_text(encoding="utf-8"))
    raw_ledger["entries"][0]["detail"] = "tampered entry"
    ledger_path.write_text(json.dumps(raw_ledger), encoding="utf-8")
    res_tampered = runner.invoke(
        app,
        [
            "pipeline",
            "run",
            "--root",
            str(dataset),
            "--output",
            str(tmp_path / "out_tampered.json"),
            "--selfcal-ledger",
            str(ledger_path),
        ],
    )
    assert res_tampered.exit_code == 1


def test_pipeline_run_selfcal_ledger_checkpoint_anchoring(tmp_path: Path) -> None:
    from nearfield360.selfcal import (
        CalibrationAuditLedger,
        load_ledger_checkpoint,
        verify_ledger_against_checkpoint,
    )

    dataset = tmp_path / "cp_dataset"
    _write_four_camera_frame(dataset, "00001")
    ledger_path = tmp_path / "ledger.json"
    cp_path = tmp_path / "ledger.checkpoint.json"
    ov_path = tmp_path / "ov.json"
    k1_material = "pipeline-cp-key-v1"
    k2_material = "pipeline-cp-key-v2"
    keyring_spec = f"k1={k1_material},k2={k2_material}"

    # Fail closed when --selfcal-ledger is omitted or signing material is missing
    assert (
        runner.invoke(
            app,
            [
                "pipeline",
                "run",
                "--root",
                str(dataset),
                "--output",
                str(tmp_path / "missing_ledger.json"),
                "--selfcal-ledger-checkpoint",
                str(cp_path),
                "--selfcal-keyring",
                keyring_spec,
            ],
        ).exit_code
        == 1
    )
    assert (
        runner.invoke(
            app,
            [
                "pipeline",
                "run",
                "--root",
                str(dataset),
                "--output",
                str(tmp_path / "missing_key.json"),
                "--selfcal-ledger",
                str(ledger_path),
                "--selfcal-ledger-checkpoint",
                str(cp_path),
            ],
        ).exit_code
        == 1
    )

    # Run 1: creates ledger + signed checkpoint anchor
    out1 = tmp_path / "out1.json"
    res1 = runner.invoke(
        app,
        [
            "pipeline",
            "run",
            "--root",
            str(dataset),
            "--output",
            str(out1),
            "--selfcal-save-override",
            str(ov_path),
            "--selfcal-keyring",
            keyring_spec,
            "--selfcal-ledger",
            str(ledger_path),
            "--selfcal-ledger-checkpoint",
            str(cp_path),
        ],
    )
    assert res1.exit_code == 0, res1.stdout
    p1 = read_json(out1)
    assert p1["selfcal"]["ledger_checkpoint_verified"] is False
    assert p1["selfcal"]["ledger_checkpoint_saved"] is True
    assert cp_path.exists()
    cp1 = load_ledger_checkpoint(cp_path, secret_key=k2_material)
    assert cp1.entry_count == 1
    assert cp1.key_id == "k2"

    # Run 2: verifies existing checkpoint, appends EXPORTED, and advances checkpoint
    ov_path2 = tmp_path / "ov2.json"
    out2 = tmp_path / "out2.json"
    res2 = runner.invoke(
        app,
        [
            "pipeline",
            "run",
            "--root",
            str(dataset),
            "--output",
            str(out2),
            "--selfcal-save-override",
            str(ov_path2),
            "--selfcal-keyring",
            keyring_spec,
            "--selfcal-ledger",
            str(ledger_path),
            "--selfcal-ledger-checkpoint",
            str(cp_path),
        ],
    )
    assert res2.exit_code == 0, res2.stdout
    p2 = read_json(out2)
    assert p2["selfcal"]["ledger_checkpoint_verified"] is True
    assert p2["selfcal"]["ledger_checkpoint_saved"] is True
    ledger2 = CalibrationAuditLedger.load(ledger_path)
    cp2 = load_ledger_checkpoint(cp_path, secret_key=k2_material)
    assert cp2.entry_count == 2
    assert verify_ledger_against_checkpoint(ledger2, cp2, secret_key=k2_material) == (True, None)

    # Truncate ledger between runs -> Run 3 fails closed and does not overwrite checkpoint
    CalibrationAuditLedger(ledger2.entries[:1]).save(ledger_path, overwrite=True)
    out3 = tmp_path / "out3.json"
    res3 = runner.invoke(
        app,
        [
            "pipeline",
            "run",
            "--root",
            str(dataset),
            "--output",
            str(out3),
            "--selfcal-ledger",
            str(ledger_path),
            "--selfcal-ledger-checkpoint",
            str(cp_path),
            "--selfcal-keyring",
            keyring_spec,
        ],
    )
    assert res3.exit_code == 1
    assert not out3.exists()
    assert load_ledger_checkpoint(cp_path, secret_key=k2_material).entry_count == 2
