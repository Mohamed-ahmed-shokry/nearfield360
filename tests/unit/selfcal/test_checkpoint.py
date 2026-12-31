"""Unit tests for signed anti-truncation calibration audit ledger checkpoints."""

from __future__ import annotations

from pathlib import Path

import pytest

from nearfield360.selfcal.checkpoint import (
    create_ledger_checkpoint,
    load_ledger_checkpoint,
    save_ledger_checkpoint,
    verify_ledger_against_checkpoint,
    verify_ledger_checkpoint,
)
from nearfield360.selfcal.ledger import GENESIS_HASH, CalibrationAuditLedger, LedgerEventType
from nearfield360.selfcal.persistence import OverrideKeyring

_CP_KEY = "cp-unit-test-hmac-material"
_CP_WRONG_KEY = "cp-unit-test-wrong-material"
_CP_KEY_V2 = "cp-unit-test-hmac-material-v2"


def _sample_ledger(count: int = 2) -> CalibrationAuditLedger:
    ledger = CalibrationAuditLedger()
    for idx in range(count):
        ledger.append(
            vehicle_id="AVP-01",
            event_type=LedgerEventType.EXPORTED if idx % 2 == 0 else LedgerEventType.PRELOADED,
            key_id="k1",
            cameras=["FV", "RV"],
            detail=f"event-{idx}",
            timestamp_utc=f"2026-12-31T12:00:0{idx}Z",
        )
    return ledger


def test_checkpoint_roundtrip_single_key(tmp_path: Path) -> None:
    ledger = _sample_ledger(3)
    cp = create_ledger_checkpoint(ledger, secret_key=_CP_KEY)
    assert cp.entry_count == 3
    assert cp.tip_hash == ledger.tip_hash
    assert verify_ledger_checkpoint(cp, secret_key=_CP_KEY)
    assert not verify_ledger_checkpoint(cp, secret_key=_CP_WRONG_KEY)

    cp_path = tmp_path / "ledger.checkpoint.json"
    save_ledger_checkpoint(cp_path, cp)
    loaded = load_ledger_checkpoint(cp_path, secret_key=_CP_KEY)
    assert loaded == cp

    ok, reason = verify_ledger_against_checkpoint(ledger, loaded, secret_key=_CP_KEY)
    assert ok is True
    assert reason is None


def test_checkpoint_allows_valid_post_checkpoint_append() -> None:
    ledger = _sample_ledger(2)
    cp = create_ledger_checkpoint(ledger, secret_key=_CP_KEY)

    ledger.append(
        vehicle_id="AVP-01",
        event_type=LedgerEventType.REVOKED_REJECTED,
        detail="crl-hit",
        timestamp_utc="2026-12-31T12:05:00Z",
    )
    ok, reason = verify_ledger_against_checkpoint(ledger, cp, secret_key=_CP_KEY)
    assert ok is True
    assert reason is None


def test_checkpoint_detects_truncation_and_prefix_fork() -> None:
    ledger = _sample_ledger(3)
    cp = create_ledger_checkpoint(ledger, secret_key=_CP_KEY)

    truncated = CalibrationAuditLedger(ledger.entries[:2])
    ok_trunc, reason_trunc = verify_ledger_against_checkpoint(truncated, cp, secret_key=_CP_KEY)
    assert ok_trunc is False
    assert reason_trunc is not None and "truncated" in reason_trunc

    forked = _sample_ledger(3)
    replaced = CalibrationAuditLedger()
    for idx, entry in enumerate(forked.entries):
        replaced.append(
            vehicle_id="AVP-99" if idx == 0 else entry.vehicle_id,
            event_type=entry.event_type,
            key_id=entry.key_id,
            cameras=entry.cameras,
            detail=entry.detail,
            timestamp_utc=entry.timestamp_utc,
        )
    ok_fork, reason_fork = verify_ledger_against_checkpoint(replaced, cp, secret_key=_CP_KEY)
    assert ok_fork is False
    assert reason_fork is not None and "prefix mismatch" in reason_fork


def test_checkpoint_keyring_rotation_and_unknown_key(tmp_path: Path) -> None:
    ledger = _sample_ledger(2)
    ring_v1 = OverrideKeyring(active_key_id="k1", keys={"k1": _CP_KEY})
    ring_v2 = OverrideKeyring(active_key_id="k2", keys={"k1": _CP_KEY, "k2": _CP_KEY_V2})
    ring_dropped = OverrideKeyring(active_key_id="k2", keys={"k2": _CP_KEY_V2})

    cp = create_ledger_checkpoint(ledger, keyring=ring_v1)
    assert cp.key_id == "k1"
    assert verify_ledger_checkpoint(cp, keyring=ring_v2)
    assert not verify_ledger_checkpoint(cp, keyring=ring_dropped)

    cp_path = tmp_path / "cp.json"
    save_ledger_checkpoint(cp_path, cp)
    with pytest.raises(ValueError, match="unknown ledger checkpoint key_id"):
        load_ledger_checkpoint(cp_path, keyring=ring_dropped)

    ok, reason = verify_ledger_against_checkpoint(ledger, cp, keyring=ring_dropped)
    assert ok is False
    assert reason is not None and "unknown ledger checkpoint key_id" in reason


def test_checkpoint_rejects_tampered_payload_and_empty_mismatch(tmp_path: Path) -> None:
    empty_ledger = CalibrationAuditLedger()
    cp_empty = create_ledger_checkpoint(empty_ledger, secret_key=_CP_KEY)
    assert cp_empty.entry_count == 0
    assert cp_empty.tip_hash == GENESIS_HASH
    assert verify_ledger_against_checkpoint(empty_ledger, cp_empty, secret_key=_CP_KEY) == (
        True,
        None,
    )

    tampered = cp_empty.model_copy(update={"entry_count": 5})
    assert not verify_ledger_checkpoint(tampered, secret_key=_CP_KEY)
    cp_path = tmp_path / "tampered.json"
    save_ledger_checkpoint(cp_path, tampered)
    with pytest.raises(ValueError, match="invalid ledger checkpoint signature"):
        load_ledger_checkpoint(cp_path, secret_key=_CP_KEY)

    bad_empty = create_ledger_checkpoint(empty_ledger, secret_key=_CP_KEY)
    bad_ledger = _sample_ledger(1)
    mutated = bad_ledger.entries[0].model_copy(update={"detail": "tampered"})
    corrupted_ledger = CalibrationAuditLedger([mutated])
    with pytest.raises(ValueError, match="cannot checkpoint invalid ledger"):
        create_ledger_checkpoint(corrupted_ledger, secret_key=_CP_KEY)
    ok_corrupt, reason_corrupt = verify_ledger_against_checkpoint(
        corrupted_ledger, bad_empty, secret_key=_CP_KEY
    )
    assert ok_corrupt is False
    assert reason_corrupt is not None and "hash-chain invalid" in reason_corrupt


def test_checkpoint_input_validation_errors() -> None:
    ledger = _sample_ledger(1)
    ring = OverrideKeyring(active_key_id="k1", keys={"k1": _CP_KEY})
    with pytest.raises(ValueError, match="issuer must be a non-empty"):
        create_ledger_checkpoint(ledger, issuer="   ", secret_key=_CP_KEY)
    with pytest.raises(ValueError, match="secret_key must be non-empty"):
        create_ledger_checkpoint(ledger, secret_key="")
    with pytest.raises(ValueError, match="not present in keyring"):
        create_ledger_checkpoint(ledger, keyring=ring, key_id="missing")
    with pytest.raises(ValueError, match="key_id must be a non-empty"):
        create_ledger_checkpoint(ledger, secret_key=_CP_KEY, key_id="   ")
