"""Unit tests for signed calibration override revocation lists (CRL)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from nearfield360.data.woodscape import CameraId
from nearfield360.selfcal.models import RotationDelta
from nearfield360.selfcal.persistence import OverrideKeyring, sign_calibration_override
from nearfield360.selfcal.revocation import (
    RevocationEntry,
    RevocationTargetType,
    append_revocation_entry,
    is_override_revoked,
    load_revocation_list,
    save_revocation_list,
    sign_revocation_list,
    verify_revocation_list,
)

_CRL_KEY = "crl-unit-test-hmac-material"
_CRL_KEY_V2 = "crl-unit-test-hmac-material-v2"


def _sample_override(key_id: str | None = "k1"):
    return sign_calibration_override(
        {CameraId.FRONT: RotationDelta.from_degrees(roll=0.4, pitch=-0.2, yaw=0.1)},
        vehicle_id="VEH-CRL-01",
        secret_key=_CRL_KEY,
        key_id=key_id,
    )


def test_revocation_entry_validation() -> None:
    valid_digest = "a" * 64
    entry = RevocationEntry(
        target_type=RevocationTargetType.OVERRIDE_SHA256,
        target_value=valid_digest,
        reason="compromised service station",
        revoked_utc="2026-12-26T10:00:00Z",
    )
    assert entry.target_value == valid_digest

    with pytest.raises(ValidationError):
        RevocationEntry(
            target_type=RevocationTargetType.OVERRIDE_SHA256,
            target_value="not-a-64-hex-digest",
            reason="bad",
            revoked_utc="2026-12-26T10:00:00Z",
        )
    with pytest.raises(ValidationError):
        RevocationEntry(
            target_type=RevocationTargetType.KEY_ID,
            target_value="   ",
            reason="blank",
            revoked_utc="2026-12-26T10:00:00Z",
        )
    with pytest.raises(ValidationError):
        RevocationEntry(
            target_type=RevocationTargetType.KEY_ID,
            target_value="k1",
            reason="   ",
            revoked_utc="2026-12-26T10:00:00Z",
        )


def test_sign_and_verify_revocation_list_single_key_and_keyring() -> None:
    entry = RevocationEntry(
        target_type=RevocationTargetType.KEY_ID,
        target_value="k0",
        reason="scheduled retirement",
        revoked_utc="2026-12-26T10:00:00Z",
    )
    crl = sign_revocation_list([entry], secret_key=_CRL_KEY, issuer="CSMS-TEST")
    assert verify_revocation_list(crl, secret_key=_CRL_KEY) is True
    assert verify_revocation_list(crl, secret_key=_CRL_KEY_V2) is False
    assert verify_revocation_list(crl) is False

    keyring = OverrideKeyring(active_key_id="k2", keys={"k1": _CRL_KEY, "k2": _CRL_KEY_V2})
    crl_kr = sign_revocation_list([entry], keyring=keyring, issuer="CSMS-TEST")
    assert crl_kr.key_id == "k2"
    assert verify_revocation_list(crl_kr, keyring=keyring) is True

    with pytest.raises(ValueError, match="issuer"):
        sign_revocation_list([entry], secret_key=_CRL_KEY, issuer="   ")
    with pytest.raises(ValueError, match="secret_key"):
        sign_revocation_list([entry], secret_key="")
    with pytest.raises(ValueError, match="key_id"):
        sign_revocation_list([entry], keyring=keyring, key_id="missing")


def test_save_and_load_revocation_list_fail_closed(tmp_path: Path) -> None:
    entry = RevocationEntry(
        target_type=RevocationTargetType.KEY_ID,
        target_value="k0",
        reason="key leak",
        revoked_utc="2026-12-26T10:00:00Z",
    )
    keyring = OverrideKeyring(active_key_id="k1", keys={"k1": _CRL_KEY})
    crl = sign_revocation_list([entry], keyring=keyring)
    crl_path = tmp_path / "crl.json"
    save_revocation_list(crl_path, crl, overwrite=True)

    loaded = load_revocation_list(crl_path, keyring=keyring)
    assert loaded == crl

    # Tamper with issuer on disk
    raw = json.loads(crl_path.read_text(encoding="utf-8"))
    raw["issuer"] = "ATTACKER"
    crl_path.write_text(json.dumps(raw), encoding="utf-8")

    with pytest.raises(ValueError, match="invalid revocation list signature"):
        load_revocation_list(crl_path, keyring=keyring)

    unverified = load_revocation_list(crl_path, require_verified=False)
    assert unverified.issuer == "ATTACKER"

    # Unknown key_id fails closed
    crl_path.write_text(json.dumps(crl.model_dump(mode="json")), encoding="utf-8")
    other_kr = OverrideKeyring(active_key_id="k2", keys={"k2": _CRL_KEY_V2})
    with pytest.raises(ValueError, match="unknown revocation list key_id"):
        load_revocation_list(crl_path, keyring=other_kr)


def test_is_override_revoked_and_append_deduplicates() -> None:
    override = _sample_override(key_id="k1")
    empty_crl = sign_revocation_list([], secret_key=_CRL_KEY)
    assert is_override_revoked(override, empty_crl) == (False, None)

    by_digest = RevocationEntry(
        target_type=RevocationTargetType.OVERRIDE_SHA256,
        target_value=override.payload_sha256,
        reason="recalled calibration batch",
        revoked_utc="2026-12-26T11:00:00Z",
    )
    crl_1 = append_revocation_entry(empty_crl, by_digest, secret_key=_CRL_KEY)
    assert verify_revocation_list(crl_1, secret_key=_CRL_KEY) is True
    assert is_override_revoked(override, crl_1) == (True, "recalled calibration batch")

    # Appending same target replaces reason without duplicating
    updated = RevocationEntry(
        target_type=RevocationTargetType.OVERRIDE_SHA256,
        target_value=override.payload_sha256,
        reason="superseded recall",
        revoked_utc="2026-12-26T12:00:00Z",
    )
    crl_2 = append_revocation_entry(crl_1, updated, secret_key=_CRL_KEY)
    assert len(crl_2.entries) == 1
    assert is_override_revoked(override, crl_2) == (True, "superseded recall")

    # Revocation by key_id
    by_key = RevocationEntry(
        target_type=RevocationTargetType.KEY_ID,
        target_value="k1",
        reason="k1 compromised",
        revoked_utc="2026-12-26T12:30:00Z",
    )
    crl_key = sign_revocation_list([by_key], secret_key=_CRL_KEY)
    assert is_override_revoked(override, crl_key) == (True, "k1 compromised")
