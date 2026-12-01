"""NetworkX transaction & entity multigraph builder (Stage A)."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import duckdb
import networkx as nx

from pvfic.bench.schemas import CaseBundle


def _iso_utc(val: Any) -> str:
    if isinstance(val, datetime):
        if val.tzinfo is None:
            return val.replace(tzinfo=timezone.utc).isoformat()
        return val.isoformat()
    return str(val)


def build_case_graph(bundle: CaseBundle) -> nx.MultiDiGraph:
    """Build a NetworkX MultiDiGraph from an in-memory CaseBundle."""
    g = nx.MultiDiGraph(case_id=bundle.case_id, subject_account_id=bundle.subject_account_id)

    kyc_by_acct = {k.account_id: k for k in bundle.kyc_records}
    for acct in bundle.accounts:
        kyc = kyc_by_acct.get(acct.account_id)
        g.add_node(
            acct.account_id,
            node_type="account",
            case_id=acct.case_id,
            holder_name=acct.holder_name,
            account_type=acct.account_type,
            risk_tier=acct.risk_tier,
            declared_income_cents=acct.declared_income_cents,
            is_subject=acct.is_subject,
            kyc_status=kyc.verification_status if kyc else "unknown",
            risk_flags=list(kyc.risk_flags) if kyc else [],
        )

    for dev in bundle.devices:
        g.add_node(
            dev.device_id,
            node_type="device",
            case_id=dev.case_id,
            device_type=dev.device_type,
            fingerprint_hash=dev.fingerprint_hash,
            os_version=dev.os_version,
        )

    for txn in bundle.transactions:
        g.add_edge(
            txn.src_account_id,
            txn.dst_account_id,
            key=txn.txn_id,
            edge_type="transfer",
            txn_id=txn.txn_id,
            amount_cents=txn.amount_cents,
            timestamp=_iso_utc(txn.timestamp),
            timestamp_epoch=txn.timestamp.timestamp(),
            channel=txn.channel,
            device_id=txn.device_id,
            is_suspicious=txn.is_suspicious,
        )

    # Deduplicate account-device links while retaining session metadata
    seen_dev_edges: set[tuple[str, str, str]] = set()
    for sess in bundle.sessions:
        edge_key = (sess.account_id, sess.device_id, sess.session_id)
        if edge_key not in seen_dev_edges:
            seen_dev_edges.add(edge_key)
            g.add_edge(
                sess.account_id,
                sess.device_id,
                key=sess.session_id,
                edge_type="uses_device",
                session_id=sess.session_id,
                started_at=_iso_utc(sess.started_at),
                ip_prefix=sess.ip_prefix,
            )

    return g


def build_case_graph_from_duckdb(snapshot_path: Path, case_id: str) -> nx.MultiDiGraph:
    """Build a NetworkX MultiDiGraph for a case directly from DuckDB."""
    conn = duckdb.connect(str(snapshot_path), read_only=True)
    try:
        case_row = conn.execute(
            "SELECT subject_account_id FROM cases WHERE case_id = ?", [case_id]
        ).fetchone()
        if case_row is None:
            raise ValueError(f"Case {case_id!r} not found in snapshot {snapshot_path}")
        subject_account_id = case_row[0]

        g = nx.MultiDiGraph(case_id=case_id, subject_account_id=subject_account_id)

        acct_rows = conn.execute(
            """
            SELECT a.account_id, a.holder_name, a.account_type, a.risk_tier,
                   a.declared_income_cents, a.is_subject, k.verification_status
            FROM accounts a
            LEFT JOIN kyc k ON a.account_id = k.account_id
            WHERE a.case_id = ?
            """,
            [case_id],
        ).fetchall()
        for row in acct_rows:
            g.add_node(
                row[0],
                node_type="account",
                case_id=case_id,
                holder_name=row[1],
                account_type=row[2],
                risk_tier=row[3],
                declared_income_cents=int(row[4]),
                is_subject=bool(row[5]),
                kyc_status=row[6] or "unknown",
            )

        dev_rows = conn.execute(
            """
            SELECT device_id, device_type, fingerprint_hash, os_version
            FROM devices WHERE case_id = ?
            """,
            [case_id],
        ).fetchall()
        for row in dev_rows:
            g.add_node(
                row[0],
                node_type="device",
                case_id=case_id,
                device_type=row[1],
                fingerprint_hash=row[2],
                os_version=row[3],
            )

        txn_rows = conn.execute(
            """
            SELECT txn_id, src_account_id, dst_account_id, amount_cents,
                   timestamp, channel, device_id
            FROM transactions WHERE case_id = ?
            ORDER BY timestamp ASC
            """,
            [case_id],
        ).fetchall()
        for row in txn_rows:
            ts = row[4]
            if isinstance(ts, datetime) and ts.tzinfo is None:
                ts = ts.replace(tzinfo=timezone.utc)
            g.add_edge(
                row[1],
                row[2],
                key=row[0],
                edge_type="transfer",
                txn_id=row[0],
                amount_cents=int(row[3]),
                timestamp=_iso_utc(ts),
                timestamp_epoch=ts.timestamp() if isinstance(ts, datetime) else 0.0,
                channel=row[5],
                device_id=row[6],
            )

        sess_rows = conn.execute(
            """
            SELECT session_id, account_id, device_id, started_at, ip_prefix
            FROM sessions WHERE case_id = ?
            """,
            [case_id],
        ).fetchall()
        for row in sess_rows:
            g.add_edge(
                row[1],
                row[2],
                key=row[0],
                edge_type="uses_device",
                session_id=row[0],
                started_at=_iso_utc(row[3]),
                ip_prefix=row[4],
            )
        return g
    finally:
        conn.close()


def graph_to_cytoscape_json(
    g: nx.MultiDiGraph,
    highlight_txn_ids: set[str] | None = None,
    highlight_device_ids: set[str] | None = None,
) -> dict[str, Any]:
    """Serialize a case MultiDiGraph into Cytoscape.js element format."""
    hl_txns = highlight_txn_ids or set()
    hl_devs = highlight_device_ids or set()

    nodes = []
    for node_id, attrs in g.nodes(data=True):
        nodes.append(
            {
                "data": {
                    "id": node_id,
                    "label": node_id,
                    "node_type": attrs.get("node_type", "account"),
                    "is_subject": bool(attrs.get("is_subject", False)),
                    "risk_tier": attrs.get("risk_tier", "low"),
                    "account_type": attrs.get("account_type", ""),
                    "device_type": attrs.get("device_type", ""),
                    "highlighted": node_id in hl_devs or bool(attrs.get("is_subject", False)),
                }
            }
        )

    edges = []
    for u, v, key, attrs in g.edges(keys=True, data=True):
        edge_type = attrs.get("edge_type", "transfer")
        txn_id = attrs.get("txn_id", key)
        edges.append(
            {
                "data": {
                    "id": f"{u}->{v}:{key}",
                    "source": u,
                    "target": v,
                    "edge_type": edge_type,
                    "txn_id": txn_id if edge_type == "transfer" else None,
                    "amount_cents": attrs.get("amount_cents"),
                    "timestamp": attrs.get("timestamp"),
                    "channel": attrs.get("channel"),
                    "highlighted": txn_id in hl_txns,
                }
            }
        )

    return {
        "case_id": g.graph.get("case_id"),
        "subject_account_id": g.graph.get("subject_account_id"),
        "nodes": nodes,
        "edges": edges,
    }
