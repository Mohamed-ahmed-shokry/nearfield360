"""Unit tests for forensic ledger queries and signed compliance bundles."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import pytest

from nearfield360.selfcal.checkpoint import create_ledger_checkpoint
from nearfield360.selfcal.forensics import (
    LedgerQueryFilter,
    build_forensic_bundle,
    filter_ledger_entries,
    load_forensic_bundle,
    parse_utc_timestamp,
    save_forensic_bundle,
    summarize_ledger_entries,
    verify_forensic_bundle,
)
from nearfield360.selfcal.ledger import CalibrationAuditLedger, LedgerEventType
from nearfield360.selfcal.persistence import OverrideKeyring
from nearfield360.selfcal.revocation import (
    RevocationEntry,
    RevocationTargetType,
    sign_revocation_list,
)

_BUNDLE_KEY = "forensic-bundle-hmac-material-v1"
_BUNDLE_KEY_V2 = "forensic-bundle-hmac-material-v2"


def _sample_ledger() -> CalibrationAuditLedger:
    ledger = CalibrationAuditLedger()
    ledger.append(
        vehicle_id="AVP-01",
        event_type=LedgerEventType.PRELOADED,
        key_id="k1",
        cameras=["FV"],
        detail="preload",
        timestamp_utc="2027-01-01T10:00:00Z",
    )
    ledger.append(
        vehicle_id="AVP-01",
        event_type=LedgerEventType.EXPORTED,
        key_id="k2",
        cameras=["FV", "RV"],
        detail="export",
        timestamp_utc="2027-01-01T11:00:00Z",
    )
    ledger.append(
        vehicle_id="AVP-02",
        event_type=LedgerEventType.REVOKED_REJECTED,
        key_id="k1",
        cameras=["MVL"],
        detail="crl-hit",
        timestamp_utc="2027-01-01T12:00:00Z",
    )
    return ledger


def test_parse_utc_timestamp_handles_z_and_offsets() -> None:
    assert parse_utc_timestamp("2027-01-01T12:00:00Z") == datetime(2027, 1, 1, 12, 0, tzinfo=UTC)
    assert parse_utc_timestamp("2027-01-01T14:00:00+02:00") == datetime(
        2027, 1, 1, 12, 0, tzinfo=UTC
    )


@pytest.mark.parametrize("raw", ["", "   ", "2027-01-01T12:00:00", "not-a-timestamp"])
def test_parse_utc_timestamp_rejects_invalid_or_naive(raw: str) -> None:
    with pytest.raises(ValueError):
        parse_utc_timestamp(raw)


def test_filter_ledger_entries_by_vehicle_event_key_and_camera() -> None:
    entries = _sample_ledger().entries
    assert [e.seq for e in filter_ledger_entries(entries, LedgerQueryFilter())] == [0, 1, 2]
    assert [
        e.seq for e in filter_ledger_entries(entries, LedgerQueryFilter(vehicle_id="AVP-01"))
    ] == [0, 1]
    assert [
        e.seq
        for e in filter_ledger_entries(
            entries, LedgerQueryFilter(event_types=(LedgerEventType.REVOKED_REJECTED,))
        )
    ] == [2]
    assert [e.seq for e in filter_ledger_entries(entries, LedgerQueryFilter(key_id="k2"))] == [1]
    assert [e.seq for e in filter_ledger_entries(entries, LedgerQueryFilter(camera="FV"))] == [0, 1]
    assert filter_ledger_entries(entries, LedgerQueryFilter(vehicle_id="AVP-01", key_id="k9")) == []


def test_filter_ledger_entries_time_window_and_summary() -> None:
    entries = _sample_ledger().entries
    window = LedgerQueryFilter(
        since_utc="2027-01-01T12:30:00+02:00",  # 10:30Z
        until_utc="2027-01-01T12:00:00Z",
    )
    matched = filter_ledger_entries(entries, window)
    assert [e.seq for e in matched] == [1, 2]

    summary = summarize_ledger_entries(matched, total_scanned=len(entries))
    assert summary.total_scanned == 3
    assert summary.matched_count == 2
    assert summary.event_counts == {"EXPORTED": 1, "REVOKED_REJECTED": 1}
    assert summary.vehicle_ids == ["AVP-01", "AVP-02"]
    assert summary.cameras == ["FV", "MVL", "RV"]
    assert summary.first_timestamp_utc == "2027-01-01T11:00:00Z"
    assert summary.last_timestamp_utc == "2027-01-01T12:00:00Z"

    empty_summary = summarize_ledger_entries([], total_scanned=3)
    assert empty_summary.first_timestamp_utc is None
    assert empty_summary.last_timestamp_utc is None

    with pytest.raises(ValueError, match="since_utc must not be later than until_utc"):
        LedgerQueryFilter(
            since_utc="2027-01-01T13:00:00Z",
            until_utc="2027-01-01T12:00:00Z",
        )
    with pytest.raises(ValueError, match="total_scanned"):
        summarize_ledger_entries(matched, total_scanned=1)


def test_forensic_bundle_roundtrip_single_key(tmp_path: Path) -> None:
    ledger = _sample_ledger()
    checkpoint = create_ledger_checkpoint(ledger, secret_key=_BUNDLE_KEY)
    crl = sign_revocation_list(
        [
            RevocationEntry(
                target_type=RevocationTargetType.KEY_ID,
                target_value="k0",
                reason="retired",
                revoked_utc="2027-01-01T09:00:00Z",
            )
        ],
        secret_key=_BUNDLE_KEY,
    )
    bundle = build_forensic_bundle(
        ledger,
        checkpoint,
        revocation_list=crl,
        secret_key=_BUNDLE_KEY,
        exported_utc="2027-01-01T13:00:00Z",
    )
    assert bundle.ledger_entry_count == 3
    assert bundle.ledger_tip_hash == ledger.tip_hash
    assert verify_forensic_bundle(bundle, secret_key=_BUNDLE_KEY) == (True, None)

    bundle_path = tmp_path / "bundle.json"
    save_forensic_bundle(bundle_path, bundle)
    loaded = load_forensic_bundle(bundle_path, secret_key=_BUNDLE_KEY)
    assert loaded == bundle


def test_forensic_bundle_keyring_rotation_and_unknown_key() -> None:
    ring_v1 = OverrideKeyring(active_key_id="k1", keys={"k1": _BUNDLE_KEY})
    ring_v2 = OverrideKeyring(active_key_id="k2", keys={"k1": _BUNDLE_KEY, "k2": _BUNDLE_KEY_V2})
    ring_dropped = OverrideKeyring(active_key_id="k2", keys={"k2": _BUNDLE_KEY_V2})

    ledger = _sample_ledger()
    checkpoint = create_ledger_checkpoint(ledger, keyring=ring_v1)
    bundle = build_forensic_bundle(ledger, checkpoint, keyring=ring_v1)
    assert bundle.key_id == "k1"
    assert verify_forensic_bundle(bundle, keyring=ring_v2) == (True, None)

    ok_dropped, reason_dropped = verify_forensic_bundle(bundle, keyring=ring_dropped)
    assert ok_dropped is False
    assert reason_dropped is not None and "unknown forensic bundle key_id" in reason_dropped


def test_forensic_bundle_detects_tampering_across_components(tmp_path: Path) -> None:
    ledger = _sample_ledger()
    checkpoint = create_ledger_checkpoint(ledger, secret_key=_BUNDLE_KEY)
    crl = sign_revocation_list([], secret_key=_BUNDLE_KEY)
    bundle = build_forensic_bundle(
        ledger, checkpoint, revocation_list=crl, secret_key=_BUNDLE_KEY
    )

    tampered_meta = bundle.model_copy(update={"issuer": "EVIL-ISSUER"})
    assert verify_forensic_bundle(tampered_meta, secret_key=_BUNDLE_KEY)[0] is False

    tampered_entry = bundle.ledger_entries[0].model_copy(update={"detail": "tampered"})
    tampered_ledger = bundle.model_copy(
        update={"ledger_entries": [tampered_entry, *bundle.ledger_entries[1:]]}
    )
    assert verify_forensic_bundle(tampered_ledger, secret_key=_BUNDLE_KEY)[0] is False

    tampered_cp = bundle.model_copy(
        update={"checkpoint": checkpoint.model_copy(update={"entry_count": 99})}
    )
    assert verify_forensic_bundle(tampered_cp, secret_key=_BUNDLE_KEY)[0] is False

    tampered_crl = bundle.model_copy(
        update={"revocation_list": crl.model_copy(update={"issuer": "EVIL"})}
    )
    assert verify_forensic_bundle(tampered_crl, secret_key=_BUNDLE_KEY)[0] is False

    # Re-signed bundle with mismatched CRL still fails cross-component verification
    bad_path = tmp_path / "tampered_bundle.json"
    save_forensic_bundle(bad_path, tampered_meta)
    with pytest.raises(ValueError, match="invalid forensic bundle"):
        load_forensic_bundle(bad_path, secret_key=_BUNDLE_KEY)


def test_forensic_bundle_validation_errors() -> None:
    ledger = _sample_ledger()
    checkpoint = create_ledger_checkpoint(ledger, secret_key=_BUNDLE_KEY)
    bad_crl = sign_revocation_list([], secret_key=_BUNDLE_KEY_V2)

    with pytest.raises(ValueError, match="issuer must be a non-empty"):
        build_forensic_bundle(ledger, checkpoint, issuer="   ", secret_key=_BUNDLE_KEY)
    with pytest.raises(ValueError, match="secret_key must be non-empty"):
        build_forensic_bundle(ledger, checkpoint, secret_key="")
    with pytest.raises(ValueError, match="cannot build forensic bundle"):
        build_forensic_bundle(ledger, checkpoint, secret_key=_BUNDLE_KEY_V2)
    with pytest.raises(ValueError, match="invalid revocation list signature"):
        build_forensic_bundle(
            ledger, checkpoint, revocation_list=bad_crl, secret_key=_BUNDLE_KEY
        )

    bundle = build_forensic_bundle(ledger, checkpoint, secret_key=_BUNDLE_KEY)
    ok_missing, reason_missing = verify_forensic_bundle(bundle, secret_key="")
    assert ok_missing is False
    assert reason_missing is not None and "missing signing secret" in reason_missing
