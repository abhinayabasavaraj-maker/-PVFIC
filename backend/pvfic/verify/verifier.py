"""Deterministic Stage C claim verifier for all six claim types.

CRITICAL INVARIANT: This module must NEVER import or call any LLM client,
embedding model, or semantic-similarity function. Every verdict is computed
by re-executing exact queries against the authoritative DuckDB snapshot.

Verdicts:
  VERIFIED    – claim matches the data exactly.
  REFUTED     – claim contradicts the data with concrete counter-evidence.
  UNSUPPORTED – required record or relationship not found in the data.
  DISPUTED    – cross-source contradiction affects the claim's evidence.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import duckdb

from pvfic import __verifier_version__
from pvfic.bench.schemas import Typology
from pvfic.bench.typologies import DEFAULT_TYPOLOGY_THRESHOLDS, evaluate_typology
from pvfic.claims.schemas import (
    AggregateParams,
    Claim,
    ClaimType,
    ContradictionRecord,
    InferParams,
    LinkParams,
    LookupParams,
    MotifParams,
    TemporalParams,
    Verdict,
    VerificationResult,
)
from pvfic.verify.contradictions import get_contradiction_index


def _sha256(payload: str) -> str:
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _naive_utc(dt: Any) -> datetime | None:
    if dt is None:
        return None
    if isinstance(dt, datetime):
        if dt.tzinfo is not None:
            return dt.astimezone(timezone.utc).replace(tzinfo=None)
        return dt
    if isinstance(dt, str):
        parsed = datetime.fromisoformat(dt)
        if parsed.tzinfo is not None:
            return parsed.astimezone(timezone.utc).replace(tzinfo=None)
        return parsed
    return None


# ------------------------------------------------------------------
# Primary-key column map for each table
# ------------------------------------------------------------------
_TABLE_PK = {
    "transactions": "txn_id",
    "accounts": "account_id",
    "devices": "device_id",
    "sessions": "session_id",
    "kyc": "kyc_id",
    "complaints": "complaint_id",
}


# ------------------------------------------------------------------
# Individual verifiers (one per claim type)
# ------------------------------------------------------------------


def _verify_lookup(
    params: LookupParams,
    conn: duckdb.DuckDBPyConnection,
    case_id: str,
    contradiction_index: dict[str, list[str]],
) -> tuple[Verdict, Any, list[str], list[str], str]:
    pk_col = _TABLE_PK.get(params.table)
    if pk_col is None:
        return Verdict.UNSUPPORTED, None, [], [], f"Unknown table '{params.table}'."

    row = conn.execute(
        f"SELECT {params.field} FROM {params.table} WHERE {pk_col} = ? AND case_id = ?",
        [params.record_id, case_id],
    ).fetchone()

    if row is None:
        return (
            Verdict.UNSUPPORTED,
            None,
            [],
            [],
            f"Record {params.record_id} not found in {params.table} for case {case_id}.",
        )

    observed = row[0]
    ctr_ids = contradiction_index.get(params.record_id, [])

    # Normalize for comparison
    if isinstance(observed, datetime):
        observed_cmp = str(observed)
        expected_cmp = str(_naive_utc(params.expected_value)) if params.expected_value is not None else None
    elif isinstance(observed, bool):
        observed_cmp = observed
        expected_cmp = bool(params.expected_value) if params.expected_value is not None else None
    elif isinstance(observed, (int, float)):
        observed_cmp = observed
        expected_cmp = type(observed)(params.expected_value) if params.expected_value is not None else None
    else:
        observed_cmp = str(observed)
        expected_cmp = str(params.expected_value) if params.expected_value is not None else None

    if ctr_ids:
        return (
            Verdict.DISPUTED,
            observed,
            [params.record_id],
            ctr_ids,
            f"Value is {observed} but affected by contradictions: {ctr_ids}.",
        )

    if observed_cmp == expected_cmp:
        return Verdict.VERIFIED, observed, [params.record_id], [], f"Field matches: {observed}."
    else:
        return (
            Verdict.REFUTED,
            observed,
            [params.record_id],
            [],
            f"Expected {params.expected_value}, observed {observed}.",
        )


def _verify_aggregate(
    params: AggregateParams,
    conn: duckdb.DuckDBPyConnection,
    case_id: str,
    contradiction_index: dict[str, list[str]],
) -> tuple[Verdict, Any, list[str], list[str], str]:
    direction_filter = ""
    if params.direction == "incoming":
        direction_filter = "AND dst_account_id = ?"
    elif params.direction == "outgoing":
        direction_filter = "AND src_account_id = ?"
    else:
        direction_filter = "AND (src_account_id = ? OR dst_account_id = ?)"

    window_filter = ""
    bind_params: list[Any] = [case_id]
    if params.direction in ("incoming", "outgoing"):
        bind_params.append(params.account_id)
    else:
        bind_params.extend([params.account_id, params.account_id])

    if params.window_start is not None:
        window_filter += " AND timestamp >= ?"
        bind_params.append(_naive_utc(params.window_start))
    if params.window_end is not None:
        window_filter += " AND timestamp <= ?"
        bind_params.append(_naive_utc(params.window_end))

    metric_sql_map = {
        "sum_amount_cents": "COALESCE(SUM(amount_cents), 0)",
        "count_txns": "COUNT(*)",
        "avg_amount_cents": "COALESCE(CAST(AVG(amount_cents) AS BIGINT), 0)",
        "max_amount_cents": "COALESCE(MAX(amount_cents), 0)",
    }

    if params.metric == "distinct_counterparties":
        if params.direction == "incoming":
            agg_expr = "COUNT(DISTINCT src_account_id)"
        elif params.direction == "outgoing":
            agg_expr = "COUNT(DISTINCT dst_account_id)"
        else:
            agg_expr = (
                "COUNT(DISTINCT CASE WHEN src_account_id = '{0}' THEN dst_account_id "
                "ELSE src_account_id END)".format(params.account_id.replace("'", "''"))
            )
    else:
        agg_expr = metric_sql_map.get(params.metric, "COUNT(*)")

    sql = f"""
        SELECT {agg_expr}
        FROM transactions
        WHERE case_id = ? {direction_filter} {window_filter}
    """
    result_row = conn.execute(sql, bind_params).fetchone()
    observed = int(result_row[0]) if result_row else 0

    # Collect affected txn_ids for evidence
    evidence_sql = f"""
        SELECT txn_id FROM transactions
        WHERE case_id = ? {direction_filter} {window_filter}
    """
    ev_rows = conn.execute(evidence_sql, bind_params).fetchall()
    evidence_ids = [str(r[0]) for r in ev_rows]

    ctr_ids: list[str] = []
    for eid in evidence_ids:
        ctr_ids.extend(contradiction_index.get(eid, []))
    ctr_ids = sorted(set(ctr_ids))

    if ctr_ids:
        return (
            Verdict.DISPUTED,
            observed,
            evidence_ids,
            ctr_ids,
            f"Aggregate {params.metric} = {observed} (expected {params.expected_value}), "
            f"but affected by contradictions: {ctr_ids}.",
        )

    if observed == params.expected_value:
        return (
            Verdict.VERIFIED,
            observed,
            evidence_ids,
            [],
            f"Aggregate {params.metric} = {observed} matches expected {params.expected_value}.",
        )
    else:
        return (
            Verdict.REFUTED,
            observed,
            evidence_ids,
            [],
            f"Aggregate {params.metric}: expected {params.expected_value}, observed {observed}.",
        )


def _verify_motif(
    params: MotifParams,
    conn: duckdb.DuckDBPyConnection,
    case_id: str,
    contradiction_index: dict[str, list[str]],
) -> tuple[Verdict, Any, list[str], list[str], str]:
    from pvfic.bench.schemas import SessionRecord, TransactionRecord

    txn_rows = conn.execute(
        """
        SELECT txn_id, case_id, src_account_id, dst_account_id, amount_cents,
               currency, timestamp, channel, device_id, memo, is_suspicious
        FROM transactions WHERE case_id = ? ORDER BY timestamp ASC
        """,
        [case_id],
    ).fetchall()
    txns = [
        TransactionRecord(
            txn_id=r[0], case_id=r[1], src_account_id=r[2], dst_account_id=r[3],
            amount_cents=int(r[4]), currency=r[5],
            timestamp=r[6] if isinstance(r[6], datetime) else datetime.fromisoformat(str(r[6])),
            channel=r[7], device_id=r[8], memo=r[9], is_suspicious=bool(r[10]),
        )
        for r in txn_rows
    ]

    sess_rows = conn.execute(
        """
        SELECT session_id, case_id, account_id, device_id, ip_prefix,
               started_at, ended_at, geo_region
        FROM sessions WHERE case_id = ?
        """,
        [case_id],
    ).fetchall()
    sessions = [
        SessionRecord(
            session_id=r[0], case_id=r[1], account_id=r[2], device_id=r[3],
            ip_prefix=r[4],
            started_at=r[5] if isinstance(r[5], datetime) else datetime.fromisoformat(str(r[5])),
            ended_at=r[6] if isinstance(r[6], datetime) else datetime.fromisoformat(str(r[6])),
            geo_region=r[7],
        )
        for r in sess_rows
    ]

    # Verify candidate txn_ids actually exist
    all_txn_ids = {t.txn_id for t in txns}
    missing = [tid for tid in params.candidate_txn_ids if tid not in all_txn_ids]
    if missing:
        return (
            Verdict.UNSUPPORTED,
            {"missing_txn_ids": missing},
            list(all_txn_ids & set(params.candidate_txn_ids)),
            [],
            f"Candidate transaction IDs not found in case: {missing}.",
        )

    result = evaluate_typology(
        params.typology,
        subject_account_id=params.subject_account_id,
        transactions=txns,
        sessions=sessions,
        thresholds=DEFAULT_TYPOLOGY_THRESHOLDS,
    )

    evidence_ids = result.matched_txn_ids + result.matched_device_ids
    ctr_ids: list[str] = []
    for eid in evidence_ids:
        ctr_ids.extend(contradiction_index.get(eid, []))
    ctr_ids = sorted(set(ctr_ids))

    observed_data = {
        "satisfied": result.satisfied,
        "summary": result.summary_metrics,
        "reason": result.reason,
    }

    if ctr_ids:
        return Verdict.DISPUTED, observed_data, evidence_ids, ctr_ids, (
            f"Motif {params.typology.value} evaluation: {result.reason}. "
            f"Affected by contradictions: {ctr_ids}."
        )

    if result.satisfied:
        return Verdict.VERIFIED, observed_data, evidence_ids, [], result.reason
    else:
        return Verdict.REFUTED, observed_data, evidence_ids, [], result.reason


def _verify_temporal(
    params: TemporalParams,
    conn: duckdb.DuckDBPyConnection,
    case_id: str,
    contradiction_index: dict[str, list[str]],
) -> tuple[Verdict, Any, list[str], list[str], str]:
    primary_row = conn.execute(
        "SELECT timestamp FROM transactions WHERE txn_id = ? AND case_id = ?",
        [params.primary_txn_id, case_id],
    ).fetchone()
    if primary_row is None:
        return Verdict.UNSUPPORTED, None, [], [], (
            f"Primary transaction {params.primary_txn_id} not found."
        )

    primary_ts: datetime = primary_row[0]
    if isinstance(primary_ts, str):
        primary_ts = datetime.fromisoformat(primary_ts)
    evidence_ids = [params.primary_txn_id]
    ctr_ids = list(contradiction_index.get(params.primary_txn_id, []))

    if params.relation == "exact_date_utc":
        obs_date = str(primary_ts.date()) if isinstance(primary_ts, datetime) else str(primary_ts)[:10]
        if ctr_ids:
            return Verdict.DISPUTED, obs_date, evidence_ids, ctr_ids, (
                f"Date is {obs_date} but affected by contradictions."
            )
        if obs_date == params.expected_date:
            return Verdict.VERIFIED, obs_date, evidence_ids, [], f"Date matches: {obs_date}."
        return Verdict.REFUTED, obs_date, evidence_ids, [], (
            f"Expected date {params.expected_date}, observed {obs_date}."
        )

    if params.relation in ("txn_before", "txn_after", "within_window_hours"):
        if params.secondary_txn_id is None:
            return Verdict.UNSUPPORTED, None, evidence_ids, [], "secondary_txn_id required."
        sec_row = conn.execute(
            "SELECT timestamp FROM transactions WHERE txn_id = ? AND case_id = ?",
            [params.secondary_txn_id, case_id],
        ).fetchone()
        if sec_row is None:
            return Verdict.UNSUPPORTED, None, evidence_ids, [], (
                f"Secondary transaction {params.secondary_txn_id} not found."
            )
        sec_ts: datetime = sec_row[0]
        if isinstance(sec_ts, str):
            sec_ts = datetime.fromisoformat(sec_ts)
        evidence_ids.append(params.secondary_txn_id)
        ctr_ids.extend(contradiction_index.get(params.secondary_txn_id, []))
        ctr_ids = sorted(set(ctr_ids))

        diff_hours = abs((primary_ts - sec_ts).total_seconds()) / 3600.0

        if params.relation == "txn_before":
            result_bool = primary_ts < sec_ts
            explanation = f"{params.primary_txn_id} at {primary_ts} {'<' if result_bool else '>='} {params.secondary_txn_id} at {sec_ts}."
        elif params.relation == "txn_after":
            result_bool = primary_ts > sec_ts
            explanation = f"{params.primary_txn_id} at {primary_ts} {'>' if result_bool else '<='} {params.secondary_txn_id} at {sec_ts}."
        else:  # within_window_hours
            result_bool = diff_hours <= (params.max_hours or 0.0)
            explanation = f"Time difference = {diff_hours:.2f}h, max_hours = {params.max_hours}."

        if ctr_ids:
            return Verdict.DISPUTED, {"result": result_bool, "diff_hours": round(diff_hours, 4)}, evidence_ids, ctr_ids, explanation
        if result_bool == params.expected_bool:
            return Verdict.VERIFIED, {"result": result_bool}, evidence_ids, [], explanation
        return Verdict.REFUTED, {"result": result_bool}, evidence_ids, [], explanation

    if params.relation == "burst_count_in_window":
        if params.account_id is None or params.window_hours is None or params.min_count is None:
            return Verdict.UNSUPPORTED, None, evidence_ids, [], "account_id, window_hours, and min_count required."
        burst_rows = conn.execute(
            """
            SELECT txn_id, timestamp FROM transactions
            WHERE case_id = ? AND (src_account_id = ? OR dst_account_id = ?)
            ORDER BY timestamp ASC
            """,
            [case_id, params.account_id, params.account_id],
        ).fetchall()
        timestamps = [r[1] for r in burst_rows]
        burst_ids = [str(r[0]) for r in burst_rows]
        evidence_ids.extend(burst_ids)

        from pvfic.graph.features import _max_window_count
        ts_floats = [t.timestamp() if isinstance(t, datetime) else float(t) for t in timestamps]
        max_burst = _max_window_count(ts_floats, params.window_hours * 3600.0)
        result_bool = max_burst >= params.min_count
        explanation = f"Max burst in {params.window_hours}h = {max_burst}, required >= {params.min_count}."

        if result_bool == params.expected_bool:
            return Verdict.VERIFIED, {"max_burst": max_burst}, evidence_ids, [], explanation
        return Verdict.REFUTED, {"max_burst": max_burst}, evidence_ids, [], explanation

    if params.relation == "account_opened_before_txn":
        if params.account_id is None:
            return Verdict.UNSUPPORTED, None, evidence_ids, [], "account_id required."
        acct_row = conn.execute(
            "SELECT opened_at FROM accounts WHERE account_id = ? AND case_id = ?",
            [params.account_id, case_id],
        ).fetchone()
        if acct_row is None:
            return Verdict.UNSUPPORTED, None, evidence_ids, [], f"Account {params.account_id} not found."
        opened_at = acct_row[0]
        result_bool = opened_at < primary_ts
        explanation = f"Account opened at {opened_at}, txn at {primary_ts}."
        if result_bool == params.expected_bool:
            return Verdict.VERIFIED, {"opened_at": str(opened_at)}, evidence_ids, [], explanation
        return Verdict.REFUTED, {"opened_at": str(opened_at)}, evidence_ids, [], explanation

    return Verdict.UNSUPPORTED, None, evidence_ids, [], f"Unknown temporal relation '{params.relation}'."


def _verify_link(
    params: LinkParams,
    conn: duckdb.DuckDBPyConnection,
    case_id: str,
    contradiction_index: dict[str, list[str]],
) -> tuple[Verdict, Any, list[str], list[str], str]:
    evidence_ids: list[str] = []

    if params.link_kind == "transfer":
        if params.txn_id:
            row = conn.execute(
                """
                SELECT txn_id, src_account_id, dst_account_id, amount_cents
                FROM transactions WHERE txn_id = ? AND case_id = ?
                """,
                [params.txn_id, case_id],
            ).fetchone()
            if row is None:
                if params.expected_exists:
                    return Verdict.UNSUPPORTED, None, [], [], f"Transaction {params.txn_id} not found."
                return Verdict.VERIFIED, None, [], [], f"Transaction {params.txn_id} confirmed absent."
            evidence_ids.append(str(row[0]))
            ctr_ids = list(contradiction_index.get(str(row[0]), []))
            if ctr_ids:
                return Verdict.DISPUTED, {"src": row[1], "dst": row[2], "amount_cents": int(row[3])}, evidence_ids, ctr_ids, (
                    f"Transfer exists but affected by contradictions."
                )
            if params.expected_amount_cents is not None and int(row[3]) != params.expected_amount_cents:
                return Verdict.REFUTED, {"amount_cents": int(row[3])}, evidence_ids, [], (
                    f"Amount mismatch: expected {params.expected_amount_cents}, ledger has {row[3]}."
                )
            src_ok = (params.src_account_id == str(row[1]))
            dst_ok = (params.dst_account_id is None or params.dst_account_id == str(row[2]))
            if src_ok and dst_ok:
                return Verdict.VERIFIED, {"src": row[1], "dst": row[2], "amount_cents": int(row[3])}, evidence_ids, [], "Transfer link verified."
            return Verdict.REFUTED, {"src": row[1], "dst": row[2]}, evidence_ids, [], (
                f"Source/destination mismatch: claimed {params.src_account_id}->{params.dst_account_id}, "
                f"ledger has {row[1]}->{row[2]}."
            )
        else:
            # Check if any transfer exists between src and dst
            rows = conn.execute(
                """
                SELECT txn_id, amount_cents FROM transactions
                WHERE case_id = ? AND src_account_id = ? AND dst_account_id = ?
                """,
                [case_id, params.src_account_id, params.dst_account_id],
            ).fetchall()
            if rows:
                evidence_ids = [str(r[0]) for r in rows]
                return Verdict.VERIFIED, {"count": len(rows)}, evidence_ids, [], (
                    f"Found {len(rows)} transfer(s) from {params.src_account_id} to {params.dst_account_id}."
                )
            if params.expected_exists:
                return Verdict.UNSUPPORTED, None, [], [], (
                    f"No transfers found from {params.src_account_id} to {params.dst_account_id}."
                )
            return Verdict.VERIFIED, None, [], [], "Confirmed: no transfers exist between the accounts."

    elif params.link_kind == "shared_device":
        if params.device_id is None:
            return Verdict.UNSUPPORTED, None, [], [], "device_id required for shared_device link."
        sess_rows = conn.execute(
            """
            SELECT DISTINCT account_id FROM sessions
            WHERE case_id = ? AND device_id = ?
            """,
            [case_id, params.device_id],
        ).fetchall()
        txn_dev_rows = conn.execute(
            """
            SELECT DISTINCT src_account_id FROM transactions
            WHERE case_id = ? AND device_id = ?
            """,
            [case_id, params.device_id],
        ).fetchall()
        linked_accounts = sorted(
            {str(r[0]) for r in sess_rows} | {str(r[0]) for r in txn_dev_rows}
        )
        evidence_ids = [params.device_id]
        src_linked = params.src_account_id in linked_accounts
        dst_linked = (params.dst_account_id is None) or (params.dst_account_id in linked_accounts)
        if src_linked and dst_linked and len(linked_accounts) >= 2:
            return Verdict.VERIFIED, {"linked_accounts": linked_accounts}, evidence_ids, [], (
                f"Device {params.device_id} shared by {linked_accounts}."
            )
        if params.expected_exists:
            return Verdict.REFUTED, {"linked_accounts": linked_accounts}, evidence_ids, [], (
                f"Shared-device link not confirmed: linked accounts = {linked_accounts}."
            )
        return Verdict.VERIFIED, {"linked_accounts": linked_accounts}, evidence_ids, [], (
            "Confirmed: device not shared as claimed."
        )

    elif params.link_kind == "device_session":
        if params.device_id is None:
            return Verdict.UNSUPPORTED, None, [], [], "device_id required for device_session link."
        sess_row = conn.execute(
            """
            SELECT session_id FROM sessions
            WHERE case_id = ? AND account_id = ? AND device_id = ?
            LIMIT 1
            """,
            [case_id, params.src_account_id, params.device_id],
        ).fetchone()
        if sess_row:
            return Verdict.VERIFIED, {"session_id": str(sess_row[0])}, [str(sess_row[0])], [], (
                f"Session found linking {params.src_account_id} to device {params.device_id}."
            )
        if params.expected_exists:
            return Verdict.UNSUPPORTED, None, [], [], (
                f"No session linking {params.src_account_id} to {params.device_id}."
            )
        return Verdict.VERIFIED, None, [], [], "Confirmed: no session link exists."

    elif params.link_kind == "kyc_ownership":
        kyc_row = conn.execute(
            """
            SELECT kyc_id, verification_status FROM kyc
            WHERE case_id = ? AND account_id = ?
            """,
            [case_id, params.src_account_id],
        ).fetchone()
        if kyc_row is None:
            return Verdict.UNSUPPORTED, None, [], [], f"No KYC record for {params.src_account_id}."
        return Verdict.VERIFIED, {"kyc_id": str(kyc_row[0]), "status": str(kyc_row[1])}, [str(kyc_row[0])], [], (
            f"KYC {kyc_row[0]} confirms ownership of {params.src_account_id} (status: {kyc_row[1]})."
        )

    return Verdict.UNSUPPORTED, None, [], [], f"Unknown link_kind '{params.link_kind}'."


def _verify_infer(
    params: InferParams,
    claim: Claim,
    all_results: dict[str, VerificationResult],
    contradiction_index: dict[str, list[str]],
) -> tuple[Verdict, Any, list[str], list[str], str]:
    if not claim.supporting_claim_ids:
        return Verdict.UNSUPPORTED, None, [], [], "INFER claims require non-empty supporting_claim_ids."

    missing = [cid for cid in claim.supporting_claim_ids if cid not in all_results]
    if missing:
        return Verdict.UNSUPPORTED, {"missing_support": missing}, [], [], (
            f"Supporting claims not yet verified: {missing}."
        )

    support_verdicts = {
        cid: all_results[cid].verdict for cid in claim.supporting_claim_ids
    }
    verified_count = sum(1 for v in support_verdicts.values() if v == Verdict.VERIFIED)
    disputed_exists = any(v == Verdict.DISPUTED for v in support_verdicts.values())
    refuted_exists = any(v == Verdict.REFUTED for v in support_verdicts.values())

    evidence_ids = []
    for cid in claim.supporting_claim_ids:
        evidence_ids.extend(all_results[cid].evidence_row_ids)
    evidence_ids = sorted(set(evidence_ids))

    ctr_ids = list(contradiction_index.get(params.subject_account_id, []))
    for eid in evidence_ids:
        ctr_ids.extend(contradiction_index.get(eid, []))
    ctr_ids = sorted(set(ctr_ids))

    summary = {
        "support_verdicts": {k: v.value for k, v in support_verdicts.items()},
        "verified_count": verified_count,
        "required_min": params.required_min_verified_claims,
        "has_disputes": disputed_exists,
        "has_refutations": refuted_exists,
    }

    if refuted_exists:
        return Verdict.REFUTED, summary, evidence_ids, ctr_ids, (
            f"Inference blocked: supporting claim(s) REFUTED: "
            f"{[k for k, v in support_verdicts.items() if v == Verdict.REFUTED]}."
        )

    if params.require_no_disputes and disputed_exists:
        return Verdict.DISPUTED, summary, evidence_ids, ctr_ids, (
            f"Inference disputed: supporting claim(s) DISPUTED: "
            f"{[k for k, v in support_verdicts.items() if v == Verdict.DISPUTED]}."
        )

    if verified_count < params.required_min_verified_claims:
        return Verdict.UNSUPPORTED, summary, evidence_ids, ctr_ids, (
            f"Insufficient verified support: {verified_count} < {params.required_min_verified_claims}."
        )

    if ctr_ids and params.require_no_disputes:
        return Verdict.DISPUTED, summary, evidence_ids, ctr_ids, (
            f"Inference evidence affected by contradictions: {ctr_ids}."
        )

    return Verdict.VERIFIED, summary, evidence_ids, ctr_ids, (
        f"Inference supported by {verified_count} verified claim(s), "
        f"conclusion: {params.conclusion}."
    )


# ------------------------------------------------------------------
# Public interface
# ------------------------------------------------------------------


def verify_claim(
    claim: Claim,
    snapshot_path: Path,
    contradictions: list[ContradictionRecord] | None = None,
    prior_results: dict[str, VerificationResult] | None = None,
) -> VerificationResult:
    """Deterministically verify a single Claim against the DuckDB snapshot.

    Returns a VerificationResult with query and result hashes for provenance.
    """
    contradiction_index = get_contradiction_index(contradictions or [])
    all_results = dict(prior_results or {})

    query_payload = json.dumps(
        {"case_id": claim.case_id, "claim_id": claim.claim_id, "params": claim.params.model_dump(mode="json")},
        sort_keys=True,
    )
    query_hash = _sha256(query_payload)

    if claim.claim_type == ClaimType.INFER:
        assert isinstance(claim.params, InferParams)
        verdict, observed, evidence_ids, ctr_ids, explanation = _verify_infer(
            claim.params, claim, all_results, contradiction_index,
        )
    else:
        conn = duckdb.connect(str(snapshot_path), read_only=True)
        try:
            if claim.claim_type == ClaimType.LOOKUP:
                assert isinstance(claim.params, LookupParams)
                verdict, observed, evidence_ids, ctr_ids, explanation = _verify_lookup(
                    claim.params, conn, claim.case_id, contradiction_index,
                )
            elif claim.claim_type == ClaimType.AGGREGATE:
                assert isinstance(claim.params, AggregateParams)
                verdict, observed, evidence_ids, ctr_ids, explanation = _verify_aggregate(
                    claim.params, conn, claim.case_id, contradiction_index,
                )
            elif claim.claim_type == ClaimType.MOTIF:
                assert isinstance(claim.params, MotifParams)
                verdict, observed, evidence_ids, ctr_ids, explanation = _verify_motif(
                    claim.params, conn, claim.case_id, contradiction_index,
                )
            elif claim.claim_type == ClaimType.TEMPORAL:
                assert isinstance(claim.params, TemporalParams)
                verdict, observed, evidence_ids, ctr_ids, explanation = _verify_temporal(
                    claim.params, conn, claim.case_id, contradiction_index,
                )
            elif claim.claim_type == ClaimType.LINK:
                assert isinstance(claim.params, LinkParams)
                verdict, observed, evidence_ids, ctr_ids, explanation = _verify_link(
                    claim.params, conn, claim.case_id, contradiction_index,
                )
            else:
                verdict = Verdict.UNSUPPORTED
                observed = None
                evidence_ids = []
                ctr_ids = []
                explanation = f"Unknown claim type: {claim.claim_type}."
        finally:
            conn.close()

    result_payload = json.dumps(
        {"verdict": verdict.value, "observed": str(observed), "evidence_ids": evidence_ids},
        sort_keys=True,
    )
    result_hash = _sha256(result_payload)

    return VerificationResult(
        claim_id=claim.claim_id,
        case_id=claim.case_id,
        claim_type=claim.claim_type,
        expected_result=claim.expected_value,
        observed_result=observed,
        verdict=verdict,
        evidence_row_ids=evidence_ids,
        contradiction_ids=ctr_ids,
        query_hash=query_hash,
        result_hash=result_hash,
        verifier_version=__verifier_version__,
        explanation=explanation,
    )


def verify_claims_batch(
    claims: list[Claim],
    snapshot_path: Path,
    contradictions: list[ContradictionRecord] | None = None,
) -> list[VerificationResult]:
    """Verify a batch of claims in dependency order (non-INFER first, then INFER)."""
    non_infer = [c for c in claims if c.claim_type != ClaimType.INFER]
    infer_claims = [c for c in claims if c.claim_type == ClaimType.INFER]

    results: dict[str, VerificationResult] = {}
    for claim in non_infer:
        vr = verify_claim(claim, snapshot_path, contradictions, results)
        results[claim.claim_id] = vr

    for claim in infer_claims:
        vr = verify_claim(claim, snapshot_path, contradictions, results)
        results[claim.claim_id] = vr

    return [results[c.claim_id] for c in claims]
