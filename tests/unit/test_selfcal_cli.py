"""Unit tests for the nearfield360 selfcal CLI command group."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import pytest
from typer.testing import CliRunner

from nearfield360.cli.app import app

runner = CliRunner()


def test_cli_selfcal_info(tmp_path: Path) -> None:
    res = runner.invoke(app, ["selfcal", "info"])
    assert res.exit_code == 0
    assert "Extrinsic Self-Calibration" in res.stdout

    json_res = runner.invoke(app, ["selfcal", "info", "--json"])
    data = json.loads(json_res.stdout)
    assert data["warning_deg"] == 0.3
    assert data["fault_deg"] == 3.0

    out_file = tmp_path / "info.json"
    assert runner.invoke(app, ["selfcal", "info", "-o", str(out_file)]).exit_code == 0
    assert json.loads(out_file.read_text(encoding="utf-8"))["min_correspondences"] == 12


def test_cli_selfcal_estimate_recovers_truth_and_writes_artifact(tmp_path: Path) -> None:
    out_file = tmp_path / "estimate.json"

    res = runner.invoke(
        app,
        [
            "selfcal",
            "estimate",
            "--outliers",
            "0.2",
            "--points",
            "60",
            "--json",
            "-o",
            str(out_file),
        ],
    )

    assert res.exit_code == 0
    data = json.loads(res.stdout)
    assert data["status"] == "WARNING"
    assert data["estimate"]["observable"] is True
    assert abs(data["estimate"]["delta"]["roll_rad"] - 0.00873) < 0.001
    assert json.loads(out_file.read_text(encoding="utf-8")) == data


def test_cli_selfcal_estimate_text_and_unobservable() -> None:
    text = runner.invoke(app, ["selfcal", "estimate", "--camera", "RV"])
    assert text.exit_code == 0
    assert "RV" in text.stdout and "RMS" in text.stdout

    sparse = runner.invoke(app, ["selfcal", "estimate", "--points", "5", "--json"])
    assert sparse.exit_code == 0
    payload = json.loads(sparse.stdout)
    assert payload["status"] == "UNOBSERVABLE"
    assert payload["estimate"]["sigma_deg"] is None


def test_cli_selfcal_estimate_rejects_bad_options() -> None:
    assert runner.invoke(app, ["selfcal", "estimate", "--camera", "XX"]).exit_code != 0
    assert runner.invoke(app, ["selfcal", "estimate", "--outliers", "1.5"]).exit_code != 0


def test_cli_selfcal_monitor_flags_only_the_drifting_camera() -> None:
    res = runner.invoke(
        app, ["selfcal", "monitor", "--camera", "MVR", "--pitch", "4.0", "--frames", "6", "--json"]
    )

    assert res.exit_code == 0
    reports = json.loads(res.stdout)["reports"]
    assert reports["MVR"]["status"] in {"RECALIBRATE", "FAULT"}
    assert {reports[c]["status"] for c in ("FV", "RV", "MVL")} == {"NOMINAL"}
    history = json.loads(res.stdout)["history_deg"]["MVR"]
    assert history == sorted(history) and len(history) == 6


def test_cli_selfcal_monitor_table_output() -> None:
    res = runner.invoke(app, ["selfcal", "monitor", "--frames", "3"])

    assert res.exit_code == 0
    assert "Drift monitor" in res.stdout


def test_cli_selfcal_render_writes_png(tmp_path: Path) -> None:
    target = tmp_path / "dash.png"

    res = runner.invoke(app, ["selfcal", "render", "-o", str(target), "--json"])

    assert res.exit_code == 0
    assert json.loads(res.stdout)["canvas_shape"] == [720, 1280, 3]
    image = cv2.imread(str(target))
    assert image is not None and image.shape == (720, 1280, 3)

    plain = runner.invoke(app, ["selfcal", "render", "-o", str(tmp_path / "plain.png")])
    assert plain.exit_code == 0 and "1280x720" in plain.stdout


@pytest.mark.parametrize("as_json", [False, True])
def test_cli_selfcal_audit_is_compliant(as_json: bool, tmp_path: Path) -> None:
    args = ["selfcal", "audit", "-o", str(tmp_path / "audit.json")]
    res = runner.invoke(app, [*args, "--json"] if as_json else args)

    assert res.exit_code == 0
    saved = json.loads((tmp_path / "audit.json").read_text(encoding="utf-8"))
    assert saved["compliant"] is True
    assert saved["passed_checks"] == saved["total_checks"] == 23
    assert ("COMPLIANT" in res.stdout) or as_json


def test_release_audit_includes_selfcal_group() -> None:
    res = runner.invoke(app, ["release", "audit"])

    assert res.exit_code == 0
    assert "selfcal" in res.stdout


def test_cli_selfcal_image_json_and_artifact(tmp_path: Path) -> None:
    out_file = tmp_path / "image_icp.json"

    res = runner.invoke(
        app,
        [
            "selfcal",
            "image",
            "--camera",
            "FV",
            "--roll",
            "0.5",
            "--pitch",
            "-0.3",
            "--yaw",
            "0.4",
            "--noise-px",
            "1.0",
            "--clutter",
            "0.2",
            "--json",
            "-o",
            str(out_file),
        ],
    )

    assert res.exit_code == 0
    data = json.loads(res.stdout)
    assert data["status"] == "WARNING"
    assert data["result"]["converged"] is True
    assert data["result"]["estimate"]["observable"] is True
    assert len(data["result"]["rounds"]) == 8
    assert json.loads(out_file.read_text(encoding="utf-8")) == data


def test_cli_selfcal_image_table_and_validation() -> None:
    text = runner.invoke(app, ["selfcal", "image", "--noise-px", "0.0", "--clutter", "0.0"])
    assert text.exit_code == 0
    assert "Coarse-to-Fine Association Trace" in text.stdout
    assert "converged: True" in text.stdout

    assert runner.invoke(app, ["selfcal", "image", "--clutter", "1.5"]).exit_code != 0
    assert runner.invoke(app, ["selfcal", "image", "--noise-px", "-1.0"]).exit_code != 0


def test_cli_selfcal_mask_json_text_and_artifact(tmp_path: Path) -> None:
    out_file = tmp_path / "mask_icp.json"
    res = runner.invoke(
        app,
        [
            "selfcal",
            "mask",
            "--thickness",
            "3",
            "--clutter-blobs",
            "6",
            "--json",
            "-o",
            str(out_file),
        ],
    )

    assert res.exit_code == 0
    data = json.loads(res.stdout)
    assert data["status"] == "WARNING"
    assert data["extraction"]["extracted_count"] == 400
    assert data["result"]["converged"] is True
    assert json.loads(out_file.read_text(encoding="utf-8")) == data

    text = runner.invoke(app, ["selfcal", "mask", "--thickness", "1", "--clutter-blobs", "0"])
    assert text.exit_code == 0
    assert "semantic-mask ICP status" in text.stdout


def test_cli_selfcal_compensate_applies_reduces_rms_and_rolls_back(tmp_path: Path) -> None:
    out_file = tmp_path / "comp.json"
    res = runner.invoke(
        app,
        [
            "selfcal",
            "compensate",
            "--pitch",
            "1.4",
            "--frames",
            "5",
            "--rollback",
            "--json",
            "-o",
            str(out_file),
        ],
    )

    assert res.exit_code == 0
    data = json.loads(res.stdout)
    assert data["compensation"]["decision"] == "APPLIED"
    assert data["rms_after_m"] < data["rms_before_m"] * 0.1
    assert data["rollback"]["decision"] == "ROLLED_BACK"
    assert json.loads(out_file.read_text(encoding="utf-8")) == data

    text = runner.invoke(app, ["selfcal", "compensate", "--pitch", "1.4", "--frames", "4"])
    assert text.exit_code == 0
    assert "compensation decision: APPLIED" in text.stdout


def test_cli_selfcal_crossview_json_artifact_and_table(tmp_path: Path) -> None:
    out_file = tmp_path / "crossview.json"
    res = runner.invoke(
        app,
        [
            "selfcal",
            "crossview",
            "--drift-cam",
            "FV",
            "--drift-deg",
            "1.5",
            "--threshold",
            "0.15",
            "--json",
            "-o",
            str(out_file),
        ],
    )

    assert res.exit_code == 0
    data = json.loads(res.stdout)
    assert data["drift_camera"] == "FV"
    assert data["before"]["overall_consistent"] is False
    assert data["after"]["overall_consistent"] is True
    assert data["after"]["worst_rms_m"] < data["before"]["worst_rms_m"]
    assert json.loads(out_file.read_text(encoding="utf-8")) == data

    text = runner.invoke(app, ["selfcal", "crossview", "--drift-deg", "1.5"])
    assert text.exit_code == 0
    assert "Cross-View Consistency Audit" in text.stdout
    assert "FV-MVL" in text.stdout


def test_cli_selfcal_persist_signs_writes_and_verifies(tmp_path: Path) -> None:
    out_file = tmp_path / "signed_override.json"
    res = runner.invoke(
        app,
        [
            "selfcal",
            "persist",
            "--vehicle-id",
            "AVP-TEST-099",
            "--camera",
            "MVL",
            "--pitch",
            "1.25",
            "--output",
            str(out_file),
            "--json",
        ],
    )

    assert res.exit_code == 0
    data = json.loads(res.stdout)
    assert data["verified"] is True
    assert data["override"]["vehicle_id"] == "AVP-TEST-099"
    assert "MVL" in data["override"]["deltas"]
    assert out_file.exists()
    assert json.loads(out_file.read_text(encoding="utf-8")) == data["override"]

    plain_path = tmp_path / "plain_override.json"
    plain = runner.invoke(
        app,
        ["selfcal", "persist", "--vehicle-id", "AVP-TEST-100", "--output", str(plain_path)],
    )
    assert plain.exit_code == 0
    assert "VERIFIED" in plain.stdout
    assert plain_path.exists()


def test_cli_selfcal_persist_lifecycle_and_rotate(tmp_path: Path) -> None:
    orig_file = tmp_path / "k1_override.json"
    rotated_file = tmp_path / "k2_override.json"
    key_v1 = "cli-rotate-test-key-v1"
    key_v2 = "cli-rotate-test-key-v2"

    persist_res = runner.invoke(
        app,
        [
            "selfcal",
            "persist",
            "--vehicle-id",
            "AVP-ROT-001",
            "--camera",
            "FV",
            "--pitch",
            "1.1",
            "--secret",
            key_v1,
            "--key-id",
            "k1",
            "--ttl-hours",
            "24",
            "--output",
            str(orig_file),
            "--json",
        ],
    )
    assert persist_res.exit_code == 0
    p_data = json.loads(persist_res.stdout)
    assert p_data["override"]["key_id"] == "k1"
    assert p_data["override"]["expires_utc"] is not None

    rot_res = runner.invoke(
        app,
        [
            "selfcal",
            "rotate",
            "--input",
            str(orig_file),
            "--keyring",
            f"k1={key_v1},k2={key_v2}",
            "--ttl-hours",
            "48",
            "--output",
            str(rotated_file),
            "--json",
        ],
    )
    assert rot_res.exit_code == 0
    r_data = json.loads(rot_res.stdout)
    assert r_data["previous_key_id"] == "k1"
    assert r_data["active_key_id"] == "k2"
    assert r_data["verified"] is True
    assert rotated_file.exists()

    # Plain-text in-place rotation
    in_place = runner.invoke(
        app,
        [
            "selfcal",
            "rotate",
            "--input",
            str(rotated_file),
            "--keyring",
            f"k2={key_v2},k3={key_v1}",
        ],
    )
    assert in_place.exit_code == 0
    assert "k2 -> k3" in in_place.stdout

    # Fail-closed when keyring does not contain the signing key
    bad = runner.invoke(
        app,
        [
            "selfcal",
            "rotate",
            "--input",
            str(orig_file),
            "--keyring",
            f"k2={key_v2}",
        ],
    )
    assert bad.exit_code == 1


def test_cli_selfcal_revoke_and_ledger_verify(tmp_path: Path) -> None:
    from nearfield360.selfcal import CalibrationAuditLedger, LedgerEventType

    ov_file = tmp_path / "ov.json"
    crl_file = tmp_path / "crl.json"
    key_v1 = "cli-crl-test-key-v1"
    key_v2 = "cli-crl-test-key-v2"

    # Persist an override to revoke
    p_res = runner.invoke(
        app,
        [
            "selfcal",
            "persist",
            "--vehicle-id",
            "AVP-CLI-REV",
            "--secret",
            key_v1,
            "--key-id",
            "k1",
            "--output",
            str(ov_file),
        ],
    )
    assert p_res.exit_code == 0

    # Revoke by override file (creates CRL)
    r1 = runner.invoke(
        app,
        [
            "selfcal",
            "revoke",
            "--override",
            str(ov_file),
            "--reason",
            "service recall",
            "--keyring",
            f"k1={key_v1},k2={key_v2}",
            "--output",
            str(crl_file),
            "--json",
        ],
    )
    assert r1.exit_code == 0, r1.stdout
    d1 = json.loads(r1.stdout)
    assert d1["verified"] is True
    assert d1["entry_count"] == 1

    # Append a key_id revocation to existing CRL (plain text)
    r2 = runner.invoke(
        app,
        [
            "selfcal",
            "revoke",
            "--revoke-key-id",
            "k1",
            "--reason",
            "key retired",
            "--keyring",
            f"k1={key_v1},k2={key_v2}",
            "--output",
            str(crl_file),
        ],
    )
    assert r2.exit_code == 0
    assert "entries=2" in r2.stdout

    # Validation errors fail closed
    assert runner.invoke(app, ["selfcal", "revoke", "--secret", key_v1]).exit_code == 1
    assert runner.invoke(app, ["selfcal", "revoke", "--revoke-key-id", "k1"]).exit_code == 1

    # Audit ledger verification CLI (valid + tampered)
    ledger_file = tmp_path / "ledger.json"
    ledger = CalibrationAuditLedger()
    ledger.append(
        vehicle_id="AVP-CLI-REV",
        event_type=LedgerEventType.PRELOADED,
        key_id="k1",
        detail="preload ok",
    )
    ledger.save(ledger_file)

    lv_json = runner.invoke(app, ["selfcal", "ledger-verify", "-i", str(ledger_file), "--json"])
    assert lv_json.exit_code == 0
    lv_data = json.loads(lv_json.stdout)
    assert lv_data["valid"] is True
    assert lv_data["entry_count"] == 1

    lv_text = runner.invoke(app, ["selfcal", "ledger-verify", "-i", str(ledger_file)])
    assert lv_text.exit_code == 0
    assert "VALID" in lv_text.stdout

    # Tamper ledger on disk -> exits 1
    raw = json.loads(ledger_file.read_text(encoding="utf-8"))
    raw["entries"][0]["detail"] = "tampered"
    ledger_file.write_text(json.dumps(raw), encoding="utf-8")
    lv_bad = runner.invoke(app, ["selfcal", "ledger-verify", "-i", str(ledger_file)])
    assert lv_bad.exit_code == 1
    assert "TAMPERED" in lv_bad.stdout


def test_cli_selfcal_ledger_checkpoint_and_crl_verify(tmp_path: Path) -> None:
    from nearfield360.selfcal import CalibrationAuditLedger, LedgerEventType

    key_v1 = "cli-cp-test-key-v1"
    key_v2 = "cli-cp-test-key-v2"
    keyring_v2 = f"k1={key_v1},k2={key_v2}"
    ledger_file = tmp_path / "ledger.json"
    cp_file = tmp_path / "checkpoint.json"
    crl_file = tmp_path / "crl.json"

    ledger = CalibrationAuditLedger()
    ledger.append(vehicle_id="AVP-CP", event_type=LedgerEventType.PRELOADED, key_id="k1")
    ledger.append(vehicle_id="AVP-CP", event_type=LedgerEventType.EXPORTED, key_id="k2")
    ledger.save(ledger_file)

    # Create checkpoint with keyring
    cp_res = runner.invoke(
        app,
        [
            "selfcal",
            "ledger-checkpoint",
            "-i",
            str(ledger_file),
            "-o",
            str(cp_file),
            "--keyring",
            keyring_v2,
            "--json",
        ],
    )
    assert cp_res.exit_code == 0, cp_res.stdout
    cp_data = json.loads(cp_res.stdout)
    assert cp_data["verified"] is True
    assert cp_data["checkpoint"]["entry_count"] == 2
    assert cp_data["checkpoint"]["key_id"] == "k2"

    # Missing key fails closed
    assert (
        runner.invoke(
            app,
            ["selfcal", "ledger-checkpoint", "-i", str(ledger_file), "-o", str(cp_file)],
        ).exit_code
        == 1
    )
    assert (
        runner.invoke(
            app,
            ["selfcal", "ledger-verify", "-i", str(ledger_file), "--checkpoint", str(cp_file)],
        ).exit_code
        == 1
    )

    # Verify exact match + valid append
    ok_res = runner.invoke(
        app,
        [
            "selfcal",
            "ledger-verify",
            "-i",
            str(ledger_file),
            "--checkpoint",
            str(cp_file),
            "--keyring",
            keyring_v2,
            "--json",
        ],
    )
    assert ok_res.exit_code == 0
    assert json.loads(ok_res.stdout)["checkpoint_valid"] is True

    ledger.append(vehicle_id="AVP-CP", event_type=LedgerEventType.REVOKED_REJECTED)
    ledger.save(ledger_file)
    append_res = runner.invoke(
        app,
        [
            "selfcal",
            "ledger-verify",
            "-i",
            str(ledger_file),
            "--checkpoint",
            str(cp_file),
            "--keyring",
            keyring_v2,
        ],
    )
    assert append_res.exit_code == 0
    assert "VALID" in append_res.stdout

    # Truncated ledger fails against checkpoint
    truncated_file = tmp_path / "truncated.json"
    CalibrationAuditLedger(ledger.entries[:1]).save(truncated_file)
    trunc_res = runner.invoke(
        app,
        [
            "selfcal",
            "ledger-verify",
            "-i",
            str(truncated_file),
            "--checkpoint",
            str(cp_file),
            "--keyring",
            keyring_v2,
        ],
    )
    assert trunc_res.exit_code == 1
    assert "truncated" in trunc_res.stdout

    # Create CRL via revoke and verify with crl-verify
    rev_res = runner.invoke(
        app,
        [
            "selfcal",
            "revoke",
            "--revoke-key-id",
            "k1",
            "--reason",
            "retired",
            "--keyring",
            keyring_v2,
            "--output",
            str(crl_file),
        ],
    )
    assert rev_res.exit_code == 0

    cv_ok = runner.invoke(
        app,
        ["selfcal", "crl-verify", "-i", str(crl_file), "--keyring", keyring_v2, "--json"],
    )
    assert cv_ok.exit_code == 0
    cv_data = json.loads(cv_ok.stdout)
    assert cv_data["valid"] is True
    assert cv_data["entry_count"] == 1

    # Unknown key_id in keyring fails closed
    cv_bad_key = runner.invoke(
        app,
        ["selfcal", "crl-verify", "-i", str(crl_file), "--keyring", f"k1={key_v1}"],
    )
    assert cv_bad_key.exit_code == 1
    assert "INVALID" in cv_bad_key.stdout

    # Tampered CRL fails closed
    raw_crl = json.loads(crl_file.read_text(encoding="utf-8"))
    raw_crl["issuer"] = "EVIL-ISSUER"
    crl_file.write_text(json.dumps(raw_crl), encoding="utf-8")
    cv_tampered = runner.invoke(
        app,
        ["selfcal", "crl-verify", "-i", str(crl_file), "--keyring", keyring_v2],
    )
    assert cv_tampered.exit_code == 1
    assert "INVALID" in cv_tampered.stdout


def test_cli_selfcal_ledger_query(tmp_path: Path) -> None:
    from nearfield360.selfcal import CalibrationAuditLedger, LedgerEventType

    ledger_file = tmp_path / "query_ledger.json"
    ledger = CalibrationAuditLedger()
    ledger.append(
        vehicle_id="AVP-Q1",
        event_type=LedgerEventType.PRELOADED,
        key_id="k1",
        cameras=["FV"],
        timestamp_utc="2027-01-01T10:00:00Z",
    )
    ledger.append(
        vehicle_id="AVP-Q2",
        event_type=LedgerEventType.EXPORTED,
        key_id="k2",
        cameras=["FV", "RV"],
        timestamp_utc="2027-01-01T12:00:00Z",
    )
    ledger.save(ledger_file)

    q_json = runner.invoke(
        app,
        [
            "selfcal",
            "ledger-query",
            "-i",
            str(ledger_file),
            "--vehicle-id",
            "AVP-Q2",
            "--event-type",
            "EXPORTED",
            "--camera",
            "RV",
            "--since-utc",
            "2027-01-01T11:00:00Z",
            "--json",
        ],
    )
    assert q_json.exit_code == 0, q_json.stdout
    q_data = json.loads(q_json.stdout)
    assert q_data["summary"]["total_scanned"] == 2
    assert q_data["summary"]["matched_count"] == 1
    assert q_data["entries"][0]["vehicle_id"] == "AVP-Q2"

    q_table = runner.invoke(app, ["selfcal", "ledger-query", "-i", str(ledger_file)])
    assert q_table.exit_code == 0
    assert "AVP-Q1" in q_table.stdout and "AVP-Q2" in q_table.stdout

    q_bad = runner.invoke(
        app,
        ["selfcal", "ledger-query", "-i", str(ledger_file), "--since-utc", "not-a-time"],
    )
    assert q_bad.exit_code == 1


def test_cli_selfcal_bundle_export_and_verify(tmp_path: Path) -> None:
    from nearfield360.selfcal import CalibrationAuditLedger, LedgerEventType

    key_v1 = "cli-bundle-test-key-v1"
    key_v2 = "cli-bundle-test-key-v2"
    keyring_spec = f"k1={key_v1},k2={key_v2}"
    ledger_file = tmp_path / "b_ledger.json"
    cp_file = tmp_path / "b_checkpoint.json"
    crl_file = tmp_path / "b_crl.json"
    bundle_file = tmp_path / "b_bundle.json"

    ledger = CalibrationAuditLedger()
    ledger.append(vehicle_id="AVP-B1", event_type=LedgerEventType.PRELOADED, key_id="k1")
    ledger.save(ledger_file)

    assert (
        runner.invoke(
            app,
            [
                "selfcal",
                "ledger-checkpoint",
                "-i",
                str(ledger_file),
                "-o",
                str(cp_file),
                "--keyring",
                keyring_spec,
            ],
        ).exit_code
        == 0
    )
    assert (
        runner.invoke(
            app,
            [
                "selfcal",
                "revoke",
                "--revoke-key-id",
                "k0",
                "--reason",
                "retired",
                "--keyring",
                keyring_spec,
                "--output",
                str(crl_file),
            ],
        ).exit_code
        == 0
    )

    # Missing key fails closed
    assert (
        runner.invoke(
            app,
            [
                "selfcal",
                "bundle-export",
                "--ledger",
                str(ledger_file),
                "--checkpoint",
                str(cp_file),
                "-o",
                str(bundle_file),
            ],
        ).exit_code
        == 1
    )

    exp = runner.invoke(
        app,
        [
            "selfcal",
            "bundle-export",
            "--ledger",
            str(ledger_file),
            "--checkpoint",
            str(cp_file),
            "--crl",
            str(crl_file),
            "--keyring",
            keyring_spec,
            "-o",
            str(bundle_file),
            "--json",
        ],
    )
    assert exp.exit_code == 0, exp.stdout
    exp_data = json.loads(exp.stdout)
    assert exp_data["verified"] is True
    assert exp_data["has_crl"] is True
    assert exp_data["entry_count"] == 1

    ver_ok = runner.invoke(
        app,
        [
            "selfcal",
            "bundle-verify",
            "-i",
            str(bundle_file),
            "--keyring",
            keyring_spec,
            "--json",
        ],
    )
    assert ver_ok.exit_code == 0
    assert json.loads(ver_ok.stdout)["valid"] is True

    ver_text = runner.invoke(
        app,
        ["selfcal", "bundle-verify", "-i", str(bundle_file), "--keyring", keyring_spec],
    )
    assert ver_text.exit_code == 0
    assert "VALID" in ver_text.stdout

    # Missing key on verify fails closed
    assert runner.invoke(app, ["selfcal", "bundle-verify", "-i", str(bundle_file)]).exit_code == 1

    # Tampered bundle fails closed
    raw = json.loads(bundle_file.read_text(encoding="utf-8"))
    raw["issuer"] = "TAMPERED-ISSUER"
    bundle_file.write_text(json.dumps(raw), encoding="utf-8")
    ver_bad = runner.invoke(
        app,
        ["selfcal", "bundle-verify", "-i", str(bundle_file), "--keyring", keyring_spec],
    )
    assert ver_bad.exit_code == 1
    assert "INVALID" in ver_bad.stdout
