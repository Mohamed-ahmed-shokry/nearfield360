"""Unit tests for the tamper-evident SHA-256 hash-chained calibration audit ledger."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from nearfield360.selfcal.ledger import (
    GENESIS_HASH,
    CalibrationAuditLedger,
    LedgerEventType,
    verify_ledger_entries,
)


def test_ledger_append_verify_and_roundtrip(tmp_path: Path) -> None:
    ledger = CalibrationAuditLedger(max_entries=10)
    assert ledger.tip_hash == GENESIS_HASH
    assert ledger.max_entries == 10
    empty_check = ledger.verify()
    assert empty_check.valid is True
    assert empty_check.entry_count == 0
    assert empty_check.tip_hash is None

    e0 = ledger.append(
        vehicle_id="AVP-LED-01",
        event_type=LedgerEventType.PRELOADED,
        key_id="k1",
        override_sha256="a" * 64,
        cameras=["FV", "MVL"],
        detail="warm-started signed override",
    )
    e1 = ledger.append(
        vehicle_id="AVP-LED-01",
        event_type=LedgerEventType.CROSSVIEW_ROLLBACK,
        cameras=["MVL"],
        detail="rolled back MVL after cross-view audit",
    )
    e2 = ledger.append(
        vehicle_id="AVP-LED-01",
        event_type=LedgerEventType.EXPORTED,
        key_id="k2",
        override_sha256="b" * 64,
        cameras=["FV"],
        detail="exported rotated override",
    )

    assert e0.prev_hash == GENESIS_HASH
    assert e1.prev_hash == e0.entry_hash
    assert e2.prev_hash == e1.entry_hash
    assert ledger.tip_hash == e2.entry_hash

    res = ledger.verify()
    assert res.valid is True
    assert res.entry_count == 3
    assert res.first_broken_seq is None
    assert res.tip_hash == e2.entry_hash
    assert res.event_counts == {
        "PRELOADED": 1,
        "CROSSVIEW_ROLLBACK": 1,
        "EXPORTED": 1,
    }

    out_path = tmp_path / "selfcal_ledger.json"
    ledger.save(out_path)
    reloaded = CalibrationAuditLedger.load(out_path)
    assert reloaded.entries == ledger.entries
    assert reloaded.verify().valid is True


def test_ledger_detects_tampering_reordering_and_broken_links(tmp_path: Path) -> None:
    ledger = CalibrationAuditLedger()
    e0 = ledger.append(
        vehicle_id="AVP-LED-02",
        event_type=LedgerEventType.PRELOADED,
        detail="initial preload",
    )
    e1 = ledger.append(
        vehicle_id="AVP-LED-02",
        event_type=LedgerEventType.EXPORTED,
        detail="export deltas",
    )

    # 1. Mutate detail in entry 0 -> entry_hash mismatch
    tampered_detail = e0.model_copy(update={"detail": "forged detail"})
    r_detail = verify_ledger_entries([tampered_detail, e1])
    assert r_detail.valid is False
    assert r_detail.first_broken_seq == 0
    assert r_detail.reason is not None and "entry_hash" in r_detail.reason

    # 2. Break prev_hash link on entry 1
    broken_link = e1.model_copy(update={"prev_hash": "f" * 64})
    r_link = verify_ledger_entries([e0, broken_link])
    assert r_link.valid is False
    assert r_link.first_broken_seq == 1
    assert r_link.reason is not None and "prev_hash" in r_link.reason

    # 3. Sequence mismatch (reordered entries)
    r_seq = verify_ledger_entries([e1, e0])
    assert r_seq.valid is False
    assert r_seq.first_broken_seq == 0
    assert r_seq.reason is not None and "sequence" in r_seq.reason

    # 4. On-disk tamper fails closed on load()
    path = tmp_path / "tampered_ledger.json"
    ledger.save(path)
    raw = json.loads(path.read_text(encoding="utf-8"))
    raw["entries"][1]["detail"] = "tampered on disk"
    path.write_text(json.dumps(raw), encoding="utf-8")

    with pytest.raises(ValueError, match="verification failed"):
        CalibrationAuditLedger.load(path, require_valid=True)

    loaded_unverified = CalibrationAuditLedger.load(path, require_valid=False)
    assert loaded_unverified.verify().valid is False


def test_ledger_capacity_and_validation_guards(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="max_entries"):
        CalibrationAuditLedger(max_entries=0)

    ledger = CalibrationAuditLedger(max_entries=1)
    with pytest.raises(ValueError, match="vehicle_id"):
        ledger.append(vehicle_id="   ", event_type=LedgerEventType.PRELOADED)

    ledger.append(vehicle_id="AVP-CAP", event_type=LedgerEventType.PRELOADED)
    with pytest.raises(ValueError, match="capacity reached"):
        ledger.append(vehicle_id="AVP-CAP", event_type=LedgerEventType.EXPORTED)

    with pytest.raises(ValueError, match="exceeds max_entries"):
        CalibrationAuditLedger([*ledger.entries, *ledger.entries], max_entries=1)

    bad_path = tmp_path / "bad_ledger.json"
    bad_path.write_text(json.dumps({"not_entries": 123}), encoding="utf-8")
    with pytest.raises(ValueError, match="invalid calibration audit ledger format"):
        CalibrationAuditLedger.load(bad_path)
