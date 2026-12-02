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
    assert "FV" in payload["selfcal"]["compensated_cameras"]
    assert payload["selfcal"]["evidence_weights"]["FV"] == 1.0
    assert payload["selfcal"]["cameras"]["FV"]["icp_converged"] is True
