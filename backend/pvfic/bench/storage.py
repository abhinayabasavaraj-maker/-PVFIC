"""DuckDB snapshot creation, loading, and data-integrity validation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import duckdb
import pandas as pd

from pvfic.bench.schemas import CaseBundle


DDL_STATEMENTS = """
CREATE TABLE IF NOT EXISTS cases (
    case_id VARCHAR PRIMARY KEY,
    split VARCHAR NOT NULL,
    generator_seed BIGINT NOT NULL,
    case_date VARCHAR NOT NULL,
    subject_account_id VARCHAR NOT NULL,
    schema_version VARCHAR NOT NULL
);

CREATE TABLE IF NOT EXISTS case_gold_labels (
    case_id VARCHAR PRIMARY KEY,
    gold_is_fraud BOOLEAN NOT NULL,
    gold_typology VARCHAR NOT NULL,
    gold_evidence_txn_ids_json VARCHAR NOT NULL,
    gold_evidence_device_ids_json VARCHAR NOT NULL,
    planted_traps_json VARCHAR NOT NULL
);

CREATE TABLE IF NOT EXISTS accounts (
    account_id VARCHAR PRIMARY KEY,
    case_id VARCHAR NOT NULL,
    holder_name VARCHAR NOT NULL,
    account_type VARCHAR NOT NULL,
    opened_at TIMESTAMP NOT NULL,
    country VARCHAR NOT NULL,
    risk_tier VARCHAR NOT NULL,
    declared_income_cents BIGINT NOT NULL,
    is_subject BOOLEAN NOT NULL,
    kyc_id VARCHAR NOT NULL
);

CREATE TABLE IF NOT EXISTS devices (
    device_id VARCHAR PRIMARY KEY,
    case_id VARCHAR NOT NULL,
    device_type VARCHAR NOT NULL,
    fingerprint_hash VARCHAR NOT NULL,
    os_version VARCHAR NOT NULL,
    first_seen_at TIMESTAMP NOT NULL
);

CREATE TABLE IF NOT EXISTS sessions (
    session_id VARCHAR PRIMARY KEY,
    case_id VARCHAR NOT NULL,
    account_id VARCHAR NOT NULL,
    device_id VARCHAR NOT NULL,
    ip_prefix VARCHAR NOT NULL,
    started_at TIMESTAMP NOT NULL,
    ended_at TIMESTAMP NOT NULL,
    geo_region VARCHAR NOT NULL
);

CREATE TABLE IF NOT EXISTS kyc (
    kyc_id VARCHAR PRIMARY KEY,
    case_id VARCHAR NOT NULL,
    account_id VARCHAR NOT NULL,
    verification_status VARCHAR NOT NULL,
    id_document_type VARCHAR NOT NULL,
    address_region VARCHAR NOT NULL,
    occupation_category VARCHAR NOT NULL,
    verified_at TIMESTAMP NOT NULL,
    risk_flags_json VARCHAR NOT NULL
);

CREATE TABLE IF NOT EXISTS transactions (
    txn_id VARCHAR PRIMARY KEY,
    case_id VARCHAR NOT NULL,
    src_account_id VARCHAR NOT NULL,
    dst_account_id VARCHAR NOT NULL,
    amount_cents BIGINT NOT NULL,
    currency VARCHAR NOT NULL,
    timestamp TIMESTAMP NOT NULL,
    channel VARCHAR NOT NULL,
    device_id VARCHAR,
    memo VARCHAR NOT NULL,
    is_suspicious BOOLEAN NOT NULL
);

CREATE TABLE IF NOT EXISTS complaints (
    complaint_id VARCHAR PRIMARY KEY,
    case_id VARCHAR NOT NULL,
    account_id VARCHAR NOT NULL,
    filed_at TIMESTAMP NOT NULL,
    claimant_type VARCHAR NOT NULL,
    reported_txn_id VARCHAR,
    reported_amount_cents BIGINT,
    reported_date TIMESTAMP,
    reported_counterparty_id VARCHAR,
    reported_device_id VARCHAR,
    narrative VARCHAR NOT NULL,
    source_reliability VARCHAR NOT NULL
);
"""


def _naive_utc(dt: Any) -> Any:
    """Convert timezone-aware datetime to naive UTC for DuckDB TIMESTAMP storage."""
    if dt is None:
        return None
    if hasattr(dt, "tzinfo") and dt.tzinfo is not None:
        return dt.replace(tzinfo=None)
    return dt


def build_duckdb_snapshot(
    bundles: list[CaseBundle],
    snapshot_path: Path,
    overwrite: bool = True,
) -> Path:
    """Persist a list of CaseBundle objects into a clean DuckDB snapshot file."""
    snapshot_path.parent.mkdir(parents=True, exist_ok=True)
    if overwrite and snapshot_path.exists():
        snapshot_path.unlink()

    conn = duckdb.connect(str(snapshot_path))
    try:
        conn.execute(DDL_STATEMENTS)

        cases_df = pd.DataFrame(
            [
                {
                    "case_id": b.case_id,
                    "split": b.split.value,
                    "generator_seed": b.generator_seed,
                    "case_date": b.case_date,
                    "subject_account_id": b.subject_account_id,
                    "schema_version": b.schema_version,
                }
                for b in bundles
            ]
        )

        gold_df = pd.DataFrame(
            [
                {
                    "case_id": b.case_id,
                    "gold_is_fraud": b.gold_is_fraud,
                    "gold_typology": b.gold_typology.value,
                    "gold_evidence_txn_ids_json": json.dumps(b.gold_evidence_txn_ids),
                    "gold_evidence_device_ids_json": json.dumps(b.gold_evidence_device_ids),
                    "planted_traps_json": json.dumps(
                        [t.model_dump(mode="json") for t in b.planted_traps]
                    ),
                }
                for b in bundles
            ]
        )

        accounts_df = pd.DataFrame(
            [
                {
                    "account_id": a.account_id,
                    "case_id": a.case_id,
                    "holder_name": a.holder_name,
                    "account_type": a.account_type,
                    "opened_at": _naive_utc(a.opened_at),
                    "country": a.country,
                    "risk_tier": a.risk_tier,
                    "declared_income_cents": a.declared_income_cents,
                    "is_subject": a.is_subject,
                    "kyc_id": a.kyc_id,
                }
                for b in bundles
                for a in b.accounts
            ]
        )

        devices_df = pd.DataFrame(
            [
                {
                    "device_id": d.device_id,
                    "case_id": d.case_id,
                    "device_type": d.device_type,
                    "fingerprint_hash": d.fingerprint_hash,
                    "os_version": d.os_version,
                    "first_seen_at": _naive_utc(d.first_seen_at),
                }
                for b in bundles
                for d in b.devices
            ]
        )

        sessions_df = pd.DataFrame(
            [
                {
                    "session_id": s.session_id,
                    "case_id": s.case_id,
                    "account_id": s.account_id,
                    "device_id": s.device_id,
                    "ip_prefix": s.ip_prefix,
                    "started_at": _naive_utc(s.started_at),
                    "ended_at": _naive_utc(s.ended_at),
                    "geo_region": s.geo_region,
                }
                for b in bundles
                for s in b.sessions
            ]
        )

        kyc_df = pd.DataFrame(
            [
                {
                    "kyc_id": k.kyc_id,
                    "case_id": k.case_id,
                    "account_id": k.account_id,
                    "verification_status": k.verification_status,
                    "id_document_type": k.id_document_type,
                    "address_region": k.address_region,
                    "occupation_category": k.occupation_category,
                    "verified_at": _naive_utc(k.verified_at),
                    "risk_flags_json": json.dumps(k.risk_flags),
                }
                for b in bundles
                for k in b.kyc_records
            ]
        )

        txns_df = pd.DataFrame(
            [
                {
                    "txn_id": t.txn_id,
                    "case_id": t.case_id,
                    "src_account_id": t.src_account_id,
                    "dst_account_id": t.dst_account_id,
                    "amount_cents": t.amount_cents,
                    "currency": t.currency,
                    "timestamp": _naive_utc(t.timestamp),
                    "channel": t.channel,
                    "device_id": t.device_id,
                    "memo": t.memo,
                    "is_suspicious": t.is_suspicious,
                }
                for b in bundles
                for t in b.transactions
            ]
        )

        complaints_df = pd.DataFrame(
            [
                {
                    "complaint_id": c.complaint_id,
                    "case_id": c.case_id,
                    "account_id": c.account_id,
                    "filed_at": _naive_utc(c.filed_at),
                    "claimant_type": c.claimant_type,
                    "reported_txn_id": c.reported_txn_id,
                    "reported_amount_cents": c.reported_amount_cents,
                    "reported_date": _naive_utc(c.reported_date),
                    "reported_counterparty_id": c.reported_counterparty_id,
                    "reported_device_id": c.reported_device_id,
                    "narrative": c.narrative,
                    "source_reliability": c.source_reliability,
                }
                for b in bundles
                for c in b.complaints
            ]
        )

        for table_name, df in (
            ("cases", cases_df),
            ("case_gold_labels", gold_df),
            ("accounts", accounts_df),
            ("devices", devices_df),
            ("sessions", sessions_df),
            ("kyc", kyc_df),
            ("transactions", txns_df),
            ("complaints", complaints_df),
        ):
            if not df.empty:
                conn.register(f"_tmp_{table_name}", df)
                conn.execute(f"INSERT INTO {table_name} SELECT * FROM _tmp_{table_name}")
                conn.unregister(f"_tmp_{table_name}")

    finally:
        conn.close()

    return snapshot_path


def validate_duckdb_snapshot(snapshot_path: Path) -> dict[str, Any]:
    """Run deterministic integrity and split-leakage checks on a DuckDB snapshot."""
    conn = duckdb.connect(str(snapshot_path), read_only=True)
    try:
        counts = {
            tbl: conn.execute(f"SELECT COUNT(*) FROM {tbl}").fetchone()[0]
            for tbl in (
                "cases",
                "case_gold_labels",
                "accounts",
                "devices",
                "sessions",
                "kyc",
                "transactions",
                "complaints",
            )
        }

        orphan_src = conn.execute(
            """
            SELECT COUNT(*) FROM transactions t
            LEFT JOIN accounts a ON t.src_account_id = a.account_id
            WHERE a.account_id IS NULL
            """
        ).fetchone()[0]

        orphan_dst = conn.execute(
            """
            SELECT COUNT(*) FROM transactions t
            LEFT JOIN accounts a ON t.dst_account_id = a.account_id
            WHERE a.account_id IS NULL
            """
        ).fetchone()[0]

        orphan_sess_acct = conn.execute(
            """
            SELECT COUNT(*) FROM sessions s
            LEFT JOIN accounts a ON s.account_id = a.account_id
            WHERE a.account_id IS NULL
            """
        ).fetchone()[0]

        orphan_sess_dev = conn.execute(
            """
            SELECT COUNT(*) FROM sessions s
            LEFT JOIN devices d ON s.device_id = d.device_id
            WHERE d.device_id IS NULL
            """
        ).fetchone()[0]

        cross_split_txns = conn.execute(
            """
            SELECT COUNT(*) FROM transactions t
            JOIN accounts a1 ON t.src_account_id = a1.account_id
            JOIN accounts a2 ON t.dst_account_id = a2.account_id
            JOIN cases c1 ON a1.case_id = c1.case_id
            JOIN cases c2 ON a2.case_id = c2.case_id
            WHERE c1.split <> c2.split
            """
        ).fetchone()[0]

        negative_amounts = conn.execute(
            "SELECT COUNT(*) FROM transactions WHERE amount_cents <= 0"
        ).fetchone()[0]

        split_rows = conn.execute(
            "SELECT split, COUNT(*) FROM cases GROUP BY split ORDER BY split"
        ).fetchall()
        split_counts = {row[0]: int(row[1]) for row in split_rows}

        return {
            "valid": (
                orphan_src == 0
                and orphan_dst == 0
                and orphan_sess_acct == 0
                and orphan_sess_dev == 0
                and cross_split_txns == 0
                and negative_amounts == 0
            ),
            "counts": counts,
            "split_counts": split_counts,
            "integrity_errors": {
                "orphan_src_accounts": int(orphan_src),
                "orphan_dst_accounts": int(orphan_dst),
                "orphan_session_accounts": int(orphan_sess_acct),
                "orphan_session_devices": int(orphan_sess_dev),
                "cross_split_transactions": int(cross_split_txns),
                "non_positive_amounts": int(negative_amounts),
            },
        }
    finally:
        conn.close()
