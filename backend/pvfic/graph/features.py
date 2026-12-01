"""Graph feature engineering and PyTorch Geometric multigraph conversion.

Implements:
  - Account & device node features (totals, frequencies, unique counterparties,
    average amounts, temporal activity bursts, structuring ratios, shared-device links).
  - Edge features (amount, relative timestamp, pair frequency, channel, structuring band).
  - Multigraph adaptations:
      1. Ego identifiers (``is_subject`` on nodes, ``touches_subject`` on edges)
      2. Port numbering (chronological ``in_port`` / ``out_port`` per node)
      3. Reverse message passing (explicit reverse edges with direction indicator)

Strictly excludes ground-truth labels (``is_suspicious``, ``gold_is_fraud``,
``gold_typology``) and label-correlated account metadata to prevent leakage.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import duckdb
import networkx as nx
import numpy as np
import torch
from torch_geometric.data import Data

from pvfic.bench.schemas import CaseBundle


NODE_FEATURE_NAMES: tuple[str, ...] = (
    "is_account",
    "is_device",
    "is_subject",  # Ego identifier
    "in_degree_log",
    "out_degree_log",
    "total_in_log",
    "total_out_log",
    "avg_in_log",
    "avg_out_log",
    "unique_in_counterparties_log",
    "unique_out_counterparties_log",
    "active_span_hours_log",
    "max_24h_burst_log",
    "max_72h_in_sources_log",
    "max_72h_out_targets_log",
    "rapid_4h_pass_through_ratio",
    "structuring_band_ratio",
    "linked_device_count_log",
    "max_shared_accounts_on_device_log",
    "declared_income_log",
    "in_out_to_income_ratio_log",
)

EDGE_FEATURE_NAMES: tuple[str, ...] = (
    "is_transfer",
    "is_device_edge",
    "is_reverse",  # Reverse message passing indicator
    "touches_subject",  # Ego edge indicator
    "amount_log",
    "relative_time_days",
    "pair_txn_freq_log",
    "in_structuring_band",
    "in_port_norm",   # Chronological incoming port numbering
    "out_port_norm",  # Chronological outgoing port numbering
    "chan_ach",
    "chan_wire",
    "chan_p2p",
    "chan_card",
    "chan_internal",
)

CHANNEL_INDEX = {
    "ach": 0,
    "wire": 1,
    "p2p": 2,
    "card": 3,
    "internal": 4,
}


@dataclass(frozen=True)
class EdgeRef:
    """Traceable metadata for a single PyG edge index."""

    edge_idx: int
    forward_edge_idx: int
    is_reverse: bool
    edge_type: str  # "transfer" | "uses_device"
    src_id: str
    dst_id: str
    txn_id: str | None
    session_id: str | None
    amount_cents: int
    timestamp_iso: str


@dataclass
class CaseGraphSample:
    """Packaged graph sample linking PyG tensors back to exact DB identifiers."""

    case_id: str
    split: str
    subject_account_id: str
    subject_node_idx: int
    node_ids: list[str]
    node_types: list[str]
    edge_refs: list[EdgeRef]
    data: Data
    gold_is_fraud: int | None = None
    gold_typology: str | None = None
    gold_evidence_txn_ids: tuple[str, ...] = ()
    gold_evidence_device_ids: tuple[str, ...] = ()
    trap_types: tuple[str, ...] = ()


def _parse_ts(val: Any) -> float:
    if isinstance(val, (int, float)):
        return float(val)
    if isinstance(val, datetime):
        dt = val if val.tzinfo is not None else val.replace(tzinfo=timezone.utc)
        return dt.timestamp()
    dt = datetime.fromisoformat(str(val))
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.timestamp()


def _max_window_count(timestamps: list[float], window_sec: float) -> int:
    if not timestamps:
        return 0
    ts = sorted(timestamps)
    best = 1
    left = 0
    for right in range(len(ts)):
        while ts[right] - ts[left] > window_sec:
            left += 1
        best = max(best, right - left + 1)
    return best


def _max_window_distinct(events: list[tuple[float, str]], window_sec: float) -> int:
    if not events:
        return 0
    ev = sorted(events, key=lambda x: x[0])
    best = 0
    for i, (t0, _) in enumerate(ev):
        distinct = {key for t, key in ev[i:] if t <= t0 + window_sec}
        best = max(best, len(distinct))
    return best


def _max_4h_pass_through(
    in_events: list[tuple[float, int]],
    out_events: list[tuple[float, int]],
) -> float:
    """Compute continuous 4-hour pass-through ratio for rapid movement patterns."""
    if not in_events or not out_events:
        return 0.0
    in_sorted = sorted(in_events, key=lambda x: x[0])
    out_sorted = sorted(out_events, key=lambda x: x[0])
    window = 4.0 * 3600.0
    best_ratio = 0.0
    for i, (t_start, _) in enumerate(in_sorted):
        in_grp = [(t, amt) for t, amt in in_sorted[i:] if t <= t_start + window]
        in_total = sum(amt for _, amt in in_grp)
        if in_total <= 0:
            continue
        t_end = in_grp[-1][0] + window
        out_total = sum(amt for t, amt in out_sorted if t_start <= t <= t_end)
        ratio = min(2.0, float(out_total) / float(in_total))
        if ratio > best_ratio:
            best_ratio = ratio
    return best_ratio


def extract_node_features_matrix(
    g: nx.MultiDiGraph,
) -> tuple[list[str], list[str], np.ndarray]:
    """Compute deterministic node feature matrix (N x F_node) from a MultiDiGraph.

    Never reads ground-truth edge/node fraud flags.
    """
    node_ids = sorted(g.nodes())
    node_types = [str(g.nodes[nid].get("node_type", "account")) for nid in node_ids]

    # Precompute device <-> account associations from uses_device & transfer edges
    account_to_devices: dict[str, set[str]] = {}
    device_to_accounts: dict[str, set[str]] = {}

    for u, v, _, attrs in g.edges(keys=True, data=True):
        etype = attrs.get("edge_type", "transfer")
        if etype == "uses_device":
            account_to_devices.setdefault(u, set()).add(v)
            device_to_accounts.setdefault(v, set()).add(u)
        elif etype == "transfer" and attrs.get("device_id"):
            dev_id = str(attrs["device_id"])
            account_to_devices.setdefault(u, set()).add(dev_id)
            device_to_accounts.setdefault(dev_id, set()).add(u)

    features = np.zeros((len(node_ids), len(NODE_FEATURE_NAMES)), dtype=np.float32)

    for idx, nid in enumerate(node_ids):
        n_attrs = g.nodes[nid]
        ntype = n_attrs.get("node_type", "account")
        is_account = 1.0 if ntype == "account" else 0.0
        is_device = 1.0 if ntype == "device" else 0.0
        is_subject = 1.0 if bool(n_attrs.get("is_subject", False)) else 0.0

        in_txns: list[tuple[float, int, str]] = []
        for u, _, _, e_attrs in g.in_edges(nid, keys=True, data=True):
            if e_attrs.get("edge_type") == "transfer":
                ts = _parse_ts(e_attrs.get("timestamp_epoch") or e_attrs.get("timestamp"))
                amt = int(e_attrs.get("amount_cents", 0))
                in_txns.append((ts, amt, u))

        out_txns: list[tuple[float, int, str]] = []
        for _, v, _, e_attrs in g.out_edges(nid, keys=True, data=True):
            if e_attrs.get("edge_type") == "transfer":
                ts = _parse_ts(e_attrs.get("timestamp_epoch") or e_attrs.get("timestamp"))
                amt = int(e_attrs.get("amount_cents", 0))
                out_txns.append((ts, amt, v))

        in_deg = len(in_txns)
        out_deg = len(out_txns)
        total_in_dollars = sum(a for _, a, _ in in_txns) / 100.0
        total_out_dollars = sum(a for _, a, _ in out_txns) / 100.0
        avg_in_dollars = (total_in_dollars / in_deg) if in_deg > 0 else 0.0
        avg_out_dollars = (total_out_dollars / out_deg) if out_deg > 0 else 0.0

        uniq_in = len({src for _, _, src in in_txns})
        uniq_out = len({dst for _, _, dst in out_txns})

        all_ts = [t for t, _, _ in in_txns] + [t for t, _, _ in out_txns]
        span_hours = ((max(all_ts) - min(all_ts)) / 3600.0) if len(all_ts) >= 2 else 0.0
        burst_24h = _max_window_count(all_ts, 24.0 * 3600.0)
        in_72h_sources = _max_window_distinct([(t, src) for t, _, src in in_txns], 72.0 * 3600.0)
        out_72h_targets = _max_window_distinct([(t, dst) for t, _, dst in out_txns], 72.0 * 3600.0)

        pass_through_4h = _max_4h_pass_through(
            [(t, a) for t, a, _ in in_txns],
            [(t, a) for t, a, _ in out_txns],
        )

        all_amts = [a for _, a, _ in in_txns] + [a for _, a, _ in out_txns]
        struct_count = sum(1 for a in all_amts if 800_000 <= a <= 999_999)
        struct_ratio = (struct_count / len(all_amts)) if all_amts else 0.0

        if ntype == "account":
            devs = account_to_devices.get(nid, set())
            linked_dev_count = len(devs)
            max_shared_accts = max((len(device_to_accounts.get(d, set())) for d in devs), default=0)
            income_dollars = max(0.0, float(n_attrs.get("declared_income_cents", 0)) / 100.0)
        else:
            accts = device_to_accounts.get(nid, set())
            linked_dev_count = 1 if accts else 0
            max_shared_accts = len(accts)
            income_dollars = 0.0

        in_out_income_ratio = (
            (total_in_dollars + total_out_dollars) / max(1.0, income_dollars)
            if income_dollars > 0
            else 0.0
        )

        features[idx] = np.array(
            [
                is_account,
                is_device,
                is_subject,
                math.log1p(in_deg),
                math.log1p(out_deg),
                math.log1p(total_in_dollars),
                math.log1p(total_out_dollars),
                math.log1p(avg_in_dollars),
                math.log1p(avg_out_dollars),
                math.log1p(uniq_in),
                math.log1p(uniq_out),
                math.log1p(span_hours),
                math.log1p(burst_24h),
                math.log1p(in_72h_sources),
                math.log1p(out_72h_targets),
                pass_through_4h,
                struct_ratio,
                math.log1p(linked_dev_count),
                math.log1p(max_shared_accts),
                math.log1p(income_dollars),
                math.log1p(in_out_income_ratio),
            ],
            dtype=np.float32,
        )

    return node_ids, node_types, features


def graph_to_pyg_data(
    g: nx.MultiDiGraph,
    case_id: str,
    split: str,
    gold_is_fraud: int | None = None,
    gold_typology: str | None = None,
    gold_evidence_txn_ids: tuple[str, ...] = (),
    gold_evidence_device_ids: tuple[str, ...] = (),
    trap_types: tuple[str, ...] = (),
) -> CaseGraphSample:
    """Convert a NetworkX MultiDiGraph into a PyG Data graph with multigraph adaptations."""
    node_ids, node_types, x_np = extract_node_features_matrix(g)
    node_to_idx = {nid: i for i, nid in enumerate(node_ids)}
    subject_id = str(g.graph.get("subject_account_id", ""))
    subject_idx = node_to_idx[subject_id]

    # Gather raw edges and sort chronologically for deterministic port numbering
    raw_edges: list[tuple[float, str, str, str, dict[str, Any]]] = []
    pair_counts: dict[tuple[str, str], int] = {}
    all_ts: list[float] = []

    for u, v, key, attrs in g.edges(keys=True, data=True):
        ts = _parse_ts(
            attrs.get("timestamp_epoch") or attrs.get("timestamp") or attrs.get("started_at") or 0.0
        )
        all_ts.append(ts)
        pair_counts[(u, v)] = pair_counts.get((u, v), 0) + 1
        raw_edges.append((ts, u, v, str(key), dict(attrs)))

    raw_edges.sort(key=lambda item: (item[0], item[1], item[2], item[3]))
    min_ts = min(all_ts) if all_ts else 0.0

    # Chronological port numbers per node
    out_port_counter: dict[str, int] = {}
    in_port_counter: dict[str, int] = {}
    node_out_deg = {nid: max(1, g.out_degree(nid)) for nid in node_ids}
    node_in_deg = {nid: max(1, g.in_degree(nid)) for nid in node_ids}

    edge_src: list[int] = []
    edge_dst: list[int] = []
    edge_attrs: list[list[float]] = []
    edge_refs: list[EdgeRef] = []

    for ts, u, v, key, attrs in raw_edges:
        out_port = out_port_counter.get(u, 0)
        out_port_counter[u] = out_port + 1
        in_port = in_port_counter.get(v, 0)
        in_port_counter[v] = in_port + 1

        etype = str(attrs.get("edge_type", "transfer"))
        is_transfer = 1.0 if etype == "transfer" else 0.0
        is_device_edge = 1.0 if etype == "uses_device" else 0.0
        touches_subject = 1.0 if (u == subject_id or v == subject_id) else 0.0

        amt_cents = int(attrs.get("amount_cents", 0) or 0)
        amt_log = math.log1p(amt_cents / 100.0) if amt_cents > 0 else 0.0
        rel_days = max(0.0, (ts - min_ts) / 86400.0)
        freq_log = math.log1p(pair_counts[(u, v)])
        in_struct = 1.0 if (is_transfer > 0 and 800_000 <= amt_cents <= 999_999) else 0.0
        in_port_norm = float(in_port + 1) / float(node_in_deg[v])
        out_port_norm = float(out_port + 1) / float(node_out_deg[u])

        chan_vec = [0.0] * 5
        chan = str(attrs.get("channel", ""))
        if chan in CHANNEL_INDEX:
            chan_vec[CHANNEL_INDEX[chan]] = 1.0

        fwd_idx = len(edge_src)
        fwd_vec = [
            is_transfer,
            is_device_edge,
            0.0,  # is_reverse = False
            touches_subject,
            amt_log,
            rel_days,
            freq_log,
            in_struct,
            in_port_norm,
            out_port_norm,
            *chan_vec,
        ]
        edge_src.append(node_to_idx[u])
        edge_dst.append(node_to_idx[v])
        edge_attrs.append(fwd_vec)
        edge_refs.append(
            EdgeRef(
                edge_idx=fwd_idx,
                forward_edge_idx=fwd_idx,
                is_reverse=False,
                edge_type=etype,
                src_id=u,
                dst_id=v,
                txn_id=attrs.get("txn_id"),
                session_id=attrs.get("session_id"),
                amount_cents=amt_cents,
                timestamp_iso=str(attrs.get("timestamp") or attrs.get("started_at") or ""),
            )
        )

        # Reverse message passing edge (dst -> src)
        rev_idx = len(edge_src)
        rev_vec = [
            is_transfer,
            is_device_edge,
            1.0,  # is_reverse = True
            touches_subject,
            amt_log,
            rel_days,
            freq_log,
            in_struct,
            in_port_norm,
            out_port_norm,
            *chan_vec,
        ]
        edge_src.append(node_to_idx[v])
        edge_dst.append(node_to_idx[u])
        edge_attrs.append(rev_vec)
        edge_refs.append(
            EdgeRef(
                edge_idx=rev_idx,
                forward_edge_idx=fwd_idx,
                is_reverse=True,
                edge_type=etype,
                src_id=v,
                dst_id=u,
                txn_id=attrs.get("txn_id"),
                session_id=attrs.get("session_id"),
                amount_cents=amt_cents,
                timestamp_iso=str(attrs.get("timestamp") or attrs.get("started_at") or ""),
            )
        )

    edge_index = (
        torch.tensor([edge_src, edge_dst], dtype=torch.long)
        if edge_src
        else torch.zeros((2, 0), dtype=torch.long)
    )
    edge_attr = (
        torch.tensor(edge_attrs, dtype=torch.float32)
        if edge_attrs
        else torch.zeros((0, len(EDGE_FEATURE_NAMES)), dtype=torch.float32)
    )

    data = Data(
        x=torch.from_numpy(x_np),
        edge_index=edge_index,
        edge_attr=edge_attr,
        subject_idx=torch.tensor([subject_idx], dtype=torch.long),
        y_fraud=torch.tensor([gold_is_fraud if gold_is_fraud is not None else -1], dtype=torch.long),
    )

    return CaseGraphSample(
        case_id=case_id,
        split=split,
        subject_account_id=subject_id,
        subject_node_idx=subject_idx,
        node_ids=node_ids,
        node_types=node_types,
        edge_refs=edge_refs,
        data=data,
        gold_is_fraud=gold_is_fraud,
        gold_typology=gold_typology,
        gold_evidence_txn_ids=gold_evidence_txn_ids,
        gold_evidence_device_ids=gold_evidence_device_ids,
        trap_types=trap_types,
    )


def load_case_graph_samples_from_duckdb(
    snapshot_path: Path,
    include_labels: bool = True,
) -> list[CaseGraphSample]:
    """Load all case graphs from a DuckDB snapshot without regenerating data."""
    import json
    from pvfic.graph.builder import build_case_graph_from_duckdb

    conn = duckdb.connect(str(snapshot_path), read_only=True)
    try:
        rows = conn.execute(
            """
            SELECT c.case_id, c.split, g.gold_is_fraud, g.gold_typology,
                   g.gold_evidence_txn_ids_json, g.gold_evidence_device_ids_json,
                   g.planted_traps_json
            FROM cases c
            JOIN case_gold_labels g ON c.case_id = g.case_id
            ORDER BY c.case_id ASC
            """
        ).fetchall()
    finally:
        conn.close()

    samples: list[CaseGraphSample] = []
    for row in rows:
        case_id, split, gold_fraud, gold_typ, ev_txns_json, ev_devs_json, traps_json = row
        nx_g = build_case_graph_from_duckdb(snapshot_path, case_id)
        traps = json.loads(traps_json)
        sample = graph_to_pyg_data(
            nx_g,
            case_id=case_id,
            split=split,
            gold_is_fraud=int(bool(gold_fraud)) if include_labels else None,
            gold_typology=str(gold_typ) if include_labels else None,
            gold_evidence_txn_ids=tuple(json.loads(ev_txns_json)) if include_labels else (),
            gold_evidence_device_ids=tuple(json.loads(ev_devs_json)) if include_labels else (),
            trap_types=tuple(t["trap_type"] for t in traps) if include_labels else (),
        )
        samples.append(sample)
    return samples


def sample_from_bundle(bundle: CaseBundle, include_labels: bool = True) -> CaseGraphSample:
    """Build a CaseGraphSample directly from an in-memory CaseBundle."""
    from pvfic.graph.builder import build_case_graph

    nx_g = build_case_graph(bundle)
    return graph_to_pyg_data(
        nx_g,
        case_id=bundle.case_id,
        split=bundle.split.value,
        gold_is_fraud=int(bundle.gold_is_fraud) if include_labels else None,
        gold_typology=bundle.gold_typology.value if include_labels else None,
        gold_evidence_txn_ids=tuple(bundle.gold_evidence_txn_ids) if include_labels else (),
        gold_evidence_device_ids=tuple(bundle.gold_evidence_device_ids) if include_labels else (),
        trap_types=tuple(t.trap_type.value for t in bundle.planted_traps) if include_labels else (),
    )
