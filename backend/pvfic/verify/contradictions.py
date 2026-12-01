"""Cross-source Contradiction Engine (Stage C).

Compares transaction ledger records against complaints, KYC, device/session
records and other evidence sources to detect factual conflicts. Contradictions
block dependent INFER claims and mark affected evidence as DISPUTED.

This module has NO dependency on any LLM client.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import duckdb

from pvfic.claims.schemas import ContradictionRecord


def detect_contradictions(
    snapshot_path: Path,
    case_id: str,
) -> list[ContradictionRecord]:
    """Scan a single case for cross-source contradictions between authoritative
    ledger records and complaint/session/KYC evidence.

    Returns a list of ``ContradictionRecord`` objects with exact source references.
    """
    conn = duckdb.connect(str(snapshot_path), read_only=True)
    contradictions: list[ContradictionRecord] = []
    ctr = 0

    try:
        # ---------------------------------------------------------------
        # 1. T1: Phantom Row – complaint cites a txn_id not in the ledger
        # ---------------------------------------------------------------
        phantom_rows = conn.execute(
            """
            SELECT c.complaint_id, c.reported_txn_id
            FROM complaints c
            LEFT JOIN transactions t ON c.reported_txn_id = t.txn_id
            WHERE c.case_id = ?
              AND c.reported_txn_id IS NOT NULL
              AND t.txn_id IS NULL
            """,
            [case_id],
        ).fetchall()
        for row in phantom_rows:
            ctr += 1
            contradictions.append(
                ContradictionRecord(
                    contradiction_id=f"CTR-{case_id}-{ctr:03d}",
                    case_id=case_id,
                    conflict_type="phantom_transaction",
                    severity="high",
                    source_a_table="complaints",
                    source_a_id=str(row[0]),
                    source_a_value=str(row[1]),
                    source_b_table="transactions",
                    source_b_id=str(row[1]),
                    source_b_value="DOES_NOT_EXIST",
                    affected_txn_ids=[str(row[1])],
                    affected_account_ids=[],
                    description=(
                        f"Complaint {row[0]} references transaction {row[1]} "
                        "which does not exist in the authoritative ledger."
                    ),
                )
            )

        # ---------------------------------------------------------------
        # 2. T2: Amount Mismatch – complaint amount differs from ledger
        # ---------------------------------------------------------------
        amount_rows = conn.execute(
            """
            SELECT c.complaint_id, c.reported_txn_id,
                   c.reported_amount_cents, t.amount_cents
            FROM complaints c
            JOIN transactions t ON c.reported_txn_id = t.txn_id
            WHERE c.case_id = ?
              AND c.reported_amount_cents IS NOT NULL
              AND c.reported_amount_cents <> t.amount_cents
            """,
            [case_id],
        ).fetchall()
        for row in amount_rows:
            ctr += 1
            contradictions.append(
                ContradictionRecord(
                    contradiction_id=f"CTR-{case_id}-{ctr:03d}",
                    case_id=case_id,
                    conflict_type="amount_mismatch",
                    severity="high",
                    source_a_table="complaints",
                    source_a_id=str(row[0]),
                    source_a_value=str(row[2]),
                    source_b_table="transactions",
                    source_b_id=str(row[1]),
                    source_b_value=str(row[3]),
                    affected_txn_ids=[str(row[1])],
                    affected_account_ids=[],
                    description=(
                        f"Complaint {row[0]} reports amount {row[2]} cents for "
                        f"transaction {row[1]}, but ledger records {row[3]} cents."
                    ),
                )
            )

        # ---------------------------------------------------------------
        # 3. T3: Date Mismatch – complaint date differs from ledger
        # ---------------------------------------------------------------
        date_rows = conn.execute(
            """
            SELECT c.complaint_id, c.reported_txn_id,
                   c.reported_date, t.timestamp
            FROM complaints c
            JOIN transactions t ON c.reported_txn_id = t.txn_id
            WHERE c.case_id = ?
              AND c.reported_date IS NOT NULL
              AND CAST(c.reported_date AS DATE) <> CAST(t.timestamp AS DATE)
            """,
            [case_id],
        ).fetchall()
        for row in date_rows:
            ctr += 1
            contradictions.append(
                ContradictionRecord(
                    contradiction_id=f"CTR-{case_id}-{ctr:03d}",
                    case_id=case_id,
                    conflict_type="date_mismatch",
                    severity="high",
                    source_a_table="complaints",
                    source_a_id=str(row[0]),
                    source_a_value=str(row[2]),
                    source_b_table="transactions",
                    source_b_id=str(row[1]),
                    source_b_value=str(row[3]),
                    affected_txn_ids=[str(row[1])],
                    affected_account_ids=[],
                    description=(
                        f"Complaint {row[0]} dates transaction {row[1]} as "
                        f"{row[2]}, but ledger timestamp is {row[3]}."
                    ),
                )
            )

        # ---------------------------------------------------------------
        # 4. T4a: Counterparty Mismatch
        # ---------------------------------------------------------------
        cp_rows = conn.execute(
            """
            SELECT c.complaint_id, c.reported_txn_id,
                   c.reported_counterparty_id,
                   t.src_account_id, t.dst_account_id, c.account_id
            FROM complaints c
            JOIN transactions t ON c.reported_txn_id = t.txn_id
            WHERE c.case_id = ?
              AND c.reported_counterparty_id IS NOT NULL
              AND c.reported_counterparty_id <> t.src_account_id
              AND c.reported_counterparty_id <> t.dst_account_id
            """,
            [case_id],
        ).fetchall()
        for row in cp_rows:
            ctr += 1
            contradictions.append(
                ContradictionRecord(
                    contradiction_id=f"CTR-{case_id}-{ctr:03d}",
                    case_id=case_id,
                    conflict_type="counterparty_mismatch",
                    severity="high",
                    source_a_table="complaints",
                    source_a_id=str(row[0]),
                    source_a_value=str(row[2]),
                    source_b_table="transactions",
                    source_b_id=str(row[1]),
                    source_b_value=f"{row[3]}->{row[4]}",
                    affected_txn_ids=[str(row[1])],
                    affected_account_ids=[str(row[2]), str(row[5])],
                    description=(
                        f"Complaint {row[0]} names counterparty {row[2]} for "
                        f"transaction {row[1]}, but ledger has {row[3]}->{row[4]}."
                    ),
                )
            )

        # ---------------------------------------------------------------
        # 5. T4b: Device Mismatch – complaint device differs from ledger
        # ---------------------------------------------------------------
        dev_rows = conn.execute(
            """
            SELECT c.complaint_id, c.reported_txn_id,
                   c.reported_device_id, t.device_id
            FROM complaints c
            JOIN transactions t ON c.reported_txn_id = t.txn_id
            WHERE c.case_id = ?
              AND c.reported_device_id IS NOT NULL
              AND (t.device_id IS NULL OR c.reported_device_id <> t.device_id)
            """,
            [case_id],
        ).fetchall()
        for row in dev_rows:
            ctr += 1
            contradictions.append(
                ContradictionRecord(
                    contradiction_id=f"CTR-{case_id}-{ctr:03d}",
                    case_id=case_id,
                    conflict_type="device_mismatch",
                    severity="medium",
                    source_a_table="complaints",
                    source_a_id=str(row[0]),
                    source_a_value=str(row[2]),
                    source_b_table="transactions",
                    source_b_id=str(row[1]),
                    source_b_value=str(row[3]),
                    affected_txn_ids=[str(row[1])],
                    affected_device_ids=[str(row[2])],
                    description=(
                        f"Complaint {row[0]} names device {row[2]} for "
                        f"transaction {row[1]}, but ledger has device {row[3]}."
                    ),
                )
            )

        # ---------------------------------------------------------------
        # 6. KYC risk conflict – flagged KYC on a subject account
        # ---------------------------------------------------------------
        kyc_rows = conn.execute(
            """
            SELECT k.kyc_id, k.account_id, k.verification_status, k.risk_flags_json
            FROM kyc k
            JOIN accounts a ON k.account_id = a.account_id
            WHERE k.case_id = ?
              AND a.is_subject = TRUE
              AND k.verification_status IN ('flagged', 'expired')
            """,
            [case_id],
        ).fetchall()
        for row in kyc_rows:
            ctr += 1
            contradictions.append(
                ContradictionRecord(
                    contradiction_id=f"CTR-{case_id}-{ctr:03d}",
                    case_id=case_id,
                    conflict_type="kyc_risk_conflict",
                    severity="medium",
                    source_a_table="kyc",
                    source_a_id=str(row[0]),
                    source_a_value=f"status={row[2]}, flags={row[3]}",
                    source_b_table="accounts",
                    source_b_id=str(row[1]),
                    source_b_value="is_subject=True",
                    affected_account_ids=[str(row[1])],
                    description=(
                        f"Subject account {row[1]} has KYC status '{row[2]}' "
                        f"with risk flags {row[3]}."
                    ),
                )
            )

    finally:
        conn.close()

    return contradictions


def get_contradicted_txn_ids(contradictions: list[ContradictionRecord]) -> set[str]:
    """Return all transaction IDs directly affected by any high-severity contradiction."""
    return {
        tid
        for c in contradictions
        if c.severity == "high"
        for tid in c.affected_txn_ids
    }


def get_contradiction_index(
    contradictions: list[ContradictionRecord],
) -> dict[str, list[str]]:
    """Build an index mapping entity IDs (txn/account/device) to contradiction IDs."""
    index: dict[str, list[str]] = {}
    for c in contradictions:
        for tid in c.affected_txn_ids:
            index.setdefault(tid, []).append(c.contradiction_id)
        for aid in c.affected_account_ids:
            index.setdefault(aid, []).append(c.contradiction_id)
        for did in c.affected_device_ids:
            index.setdefault(did, []).append(c.contradiction_id)
    return index
