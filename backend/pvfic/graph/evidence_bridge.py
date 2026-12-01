"""Graph Evidence Bridge: extracts important subgraphs/paths and emits MOTIF/LINK candidates.

Crucial invariant (PVFIC Section 4):
The GNN never declares its own predictions or extracted subgraphs as verified
evidence. Every emitted object is an ``UNVERIFIED_CANDIDATE`` referencing exact
database identifiers (``txn_id``, ``account_id``, ``device_id``) for deterministic
Stage C verification.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Literal

import numpy as np
import torch
from pydantic import BaseModel, ConfigDict, Field

from pvfic.bench.schemas import format_cents
from pvfic.graph.features import CaseGraphSample, EdgeRef
from pvfic.graph.models import GraphFeatureScaler, MultigraphFraudGNN, TYPOLOGY_CLASSES


class EdgeAttribution(BaseModel):
    """Attribution score for a single forward graph edge."""

    model_config = ConfigDict(frozen=True)

    edge_type: str
    src_id: str
    dst_id: str
    txn_id: str | None = None
    session_id: str | None = None
    amount_cents: int = 0
    timestamp_iso: str = ""
    importance_score: float
    gate_score: float
    grad_score: float


class GraphClaimCandidate(BaseModel):
    """Structured MOTIF or LINK claim candidate proposed by the GNN Evidence Bridge."""

    model_config = ConfigDict(frozen=True)

    candidate_id: str
    case_id: str
    claim_type: Literal["MOTIF", "LINK"]
    subject: str
    predicate: str
    expected_value: str
    source_agent: str = "graph_evidence_bridge"
    verdict: Literal["UNVERIFIED_CANDIDATE"] = "UNVERIFIED_CANDIDATE"
    evidence_txn_ids: list[str] = Field(default_factory=list)
    evidence_account_ids: list[str] = Field(default_factory=list)
    evidence_device_ids: list[str] = Field(default_factory=list)
    message_paths: list[str] = Field(default_factory=list)
    importance_score: float
    predicted_typology: str
    gnn_risk_score: float


class GraphEvidenceResult(BaseModel):
    """Complete Graph Evidence Bridge output for a single case."""

    model_config = ConfigDict(frozen=True)

    case_id: str
    subject_account_id: str
    gnn_risk_score: float
    predicted_typology: str
    typology_probabilities: dict[str, float]
    important_edge_scores: list[EdgeAttribution]
    important_subgraph_txn_ids: list[str]
    important_account_ids: list[str]
    important_device_ids: list[str]
    message_paths: list[str]
    claim_candidates: list[GraphClaimCandidate]
    disclaimer: str = (
        "GNN predictions and subgraph attributions are investigative hypotheses only; "
        "every MOTIF and LINK claim candidate must pass deterministic verification."
    )


def _two_hop_neighborhood(sample: CaseGraphSample) -> set[str]:
    """Return node IDs within 2 undirected hops of the subject account."""
    adj: dict[str, set[str]] = defaultdict(set)
    for er in sample.edge_refs:
        if not er.is_reverse:
            adj[er.src_id].add(er.dst_id)
            adj[er.dst_id].add(er.src_id)
    visited = {sample.subject_account_id}
    frontier = {sample.subject_account_id}
    for _ in range(2):
        nxt: set[str] = set()
        for u in frontier:
            nxt.update(adj.get(u, set()))
        visited.update(nxt)
        frontier = nxt
    return visited


def extract_graph_evidence(
    model: MultigraphFraudGNN,
    scaler: GraphFeatureScaler,
    sample: CaseGraphSample,
    decision_threshold: float = 0.5,
    max_transfer_edges: int = 8,
    min_importance_ratio: float = 0.35,
) -> GraphEvidenceResult:
    """Run GNN attribution on a case graph and emit unverified MOTIF/LINK candidates."""
    model.eval()
    std_data = scaler.transform_data(sample.data)
    device = next(model.parameters()).device
    std_data = std_data.to(device)

    has_edges = std_data.edge_attr.size(0) > 0
    if has_edges:
        edge_attr_req = std_data.edge_attr.clone().detach().requires_grad_(True)
        out = model(std_data, edge_attr_override=edge_attr_req)
        fraud_logit = out["fraud_logit"][0]
        typ_logits = out["typology_logits"][0]
        # Attribute wrt fraud score + highest non-benign typology logit
        non_benign_max = typ_logits[:-1].max()
        target_signal = fraud_logit + 0.5 * non_benign_max
        model.zero_grad(set_to_none=True)
        target_signal.backward()

        grad = edge_attr_req.grad.detach()
        raw_grad_scores = (grad * edge_attr_req.detach()).abs().sum(dim=-1).cpu().numpy()
        gate_scores = out["edge_scores"].detach().cpu().numpy()
    else:
        with torch.no_grad():
            out = model(std_data)
        raw_grad_scores = np.zeros((0,), dtype=np.float32)
        gate_scores = np.zeros((0,), dtype=np.float32)

    fraud_prob = float(out["fraud_prob"][0].detach().cpu().item())
    typ_probs_np = torch.softmax(out["typology_logits"][0].detach().cpu(), dim=0).numpy()
    typ_probs = {cls: round(float(typ_probs_np[i]), 6) for i, cls in enumerate(TYPOLOGY_CLASSES)}
    pred_typology = TYPOLOGY_CLASSES[int(np.argmax(typ_probs_np))]

    # Map forward + reverse attributions back to each canonical forward edge
    fwd_gate: dict[int, list[float]] = defaultdict(list)
    fwd_grad: dict[int, list[float]] = defaultdict(list)
    fwd_refs: dict[int, EdgeRef] = {}
    for er in sample.edge_refs:
        if not er.is_reverse:
            fwd_refs[er.forward_edge_idx] = er
        if er.edge_idx < len(gate_scores):
            fwd_gate[er.forward_edge_idx].append(float(gate_scores[er.edge_idx]))
            fwd_grad[er.forward_edge_idx].append(float(raw_grad_scores[er.edge_idx]))

    max_grad = max((max(v) for v in fwd_grad.values() if v), default=1.0)
    if max_grad <= 1e-8:
        max_grad = 1.0

    two_hop_nodes = _two_hop_neighborhood(sample)
    attributions: list[EdgeAttribution] = []

    for f_idx, er in fwd_refs.items():
        g_score = float(np.mean(fwd_gate.get(f_idx, [0.0])))
        gr_score = float(np.mean(fwd_grad.get(f_idx, [0.0]))) / max_grad
        # Boost edges within 2 hops touching the subject or shared devices
        hop_bonus = 1.0 if (er.src_id == sample.subject_account_id or er.dst_id == sample.subject_account_id) else (
            0.85 if (er.src_id in two_hop_nodes and er.dst_id in two_hop_nodes) else 0.5
        )
        combined = hop_bonus * (0.55 * g_score + 0.45 * gr_score)
        attributions.append(
            EdgeAttribution(
                edge_type=er.edge_type,
                src_id=er.src_id,
                dst_id=er.dst_id,
                txn_id=er.txn_id,
                session_id=er.session_id,
                amount_cents=er.amount_cents,
                timestamp_iso=er.timestamp_iso,
                importance_score=round(combined, 6),
                gate_score=round(g_score, 6),
                grad_score=round(gr_score, 6),
            )
        )

    attributions.sort(key=lambda a: a.importance_score, reverse=True)

    # Identify important transfer edges via relative peak cutoff + cap
    transfer_attrs = [a for a in attributions if a.edge_type == "transfer" and a.txn_id]
    selected_transfers: list[EdgeAttribution] = []
    if transfer_attrs:
        top_score = transfer_attrs[0].importance_score
        cutoff = top_score * min_importance_ratio
        for attr in transfer_attrs[:max_transfer_edges]:
            if attr.importance_score >= cutoff or len(selected_transfers) < 2:
                selected_transfers.append(attr)

    # Identify shared-device clusters (devices linked to >=2 accounts)
    dev_to_accounts: dict[str, set[str]] = defaultdict(set)
    for a in attributions:
        if a.edge_type == "uses_device":
            dev_to_accounts[a.dst_id].add(a.src_id)
    shared_devices = sorted(d for d, accts in dev_to_accounts.items() if len(accts) >= 2)
    selected_device_attrs = [
        a for a in attributions if a.edge_type == "uses_device" and a.dst_id in shared_devices
    ]

    important_txn_ids = [a.txn_id for a in selected_transfers if a.txn_id is not None]
    important_accounts = sorted(
        {sample.subject_account_id}
        | {a.src_id for a in selected_transfers}
        | {a.dst_id for a in selected_transfers}
        | {a.src_id for a in selected_device_attrs}
    )
    important_devices = sorted(set(shared_devices))

    message_paths: list[str] = []
    for a in selected_transfers:
        message_paths.append(
            f"{a.src_id} --[{a.txn_id} {format_cents(a.amount_cents)} @ {a.timestamp_iso}]--> {a.dst_id}"
        )
    for dev_id in important_devices:
        linked = sorted(dev_to_accounts[dev_id])
        message_paths.append(f"SHARED_DEVICE {dev_id} <-> [{', '.join(linked)}]")

    # Build unverified claim candidates (LINK + MOTIF)
    candidates: list[GraphClaimCandidate] = []
    for idx, a in enumerate(selected_transfers[:5], start=1):
        candidates.append(
            GraphClaimCandidate(
                candidate_id=f"CAND-{sample.case_id}-LINK-TXN-{idx:02d}",
                case_id=sample.case_id,
                claim_type="LINK",
                subject=a.src_id,
                predicate="transferred_to",
                expected_value=f"{a.dst_id}:{a.amount_cents}",
                evidence_txn_ids=[a.txn_id] if a.txn_id else [],
                evidence_account_ids=[a.src_id, a.dst_id],
                evidence_device_ids=[],
                message_paths=[message_paths[idx - 1]],
                importance_score=a.importance_score,
                predicted_typology=pred_typology,
                gnn_risk_score=round(fraud_prob, 6),
            )
        )

    for idx, dev_id in enumerate(important_devices, start=1):
        linked = sorted(dev_to_accounts[dev_id])
        candidates.append(
            GraphClaimCandidate(
                candidate_id=f"CAND-{sample.case_id}-LINK-DEV-{idx:02d}",
                case_id=sample.case_id,
                claim_type="LINK",
                subject=sample.subject_account_id,
                predicate="shares_device_with",
                expected_value=f"{dev_id}:{','.join(linked)}",
                evidence_txn_ids=[
                    a.txn_id
                    for a in selected_transfers
                    if a.src_id in linked and a.dst_id in linked and a.txn_id
                ],
                evidence_account_ids=linked,
                evidence_device_ids=[dev_id],
                message_paths=[f"SHARED_DEVICE {dev_id} <-> [{', '.join(linked)}]"],
                importance_score=max(
                    (a.importance_score for a in selected_device_attrs if a.dst_id == dev_id),
                    default=0.5,
                ),
                predicted_typology=pred_typology,
                gnn_risk_score=round(fraud_prob, 6),
            )
        )

    if pred_typology != "benign" or fraud_prob >= decision_threshold:
        motif_name = pred_typology if pred_typology != "benign" else "suspicious_cluster"
        candidates.append(
            GraphClaimCandidate(
                candidate_id=f"CAND-{sample.case_id}-MOTIF-01",
                case_id=sample.case_id,
                claim_type="MOTIF",
                subject=sample.subject_account_id,
                predicate="exhibits_typology_motif",
                expected_value=motif_name,
                evidence_txn_ids=important_txn_ids,
                evidence_account_ids=important_accounts,
                evidence_device_ids=important_devices,
                message_paths=message_paths,
                importance_score=round(
                    float(np.mean([a.importance_score for a in selected_transfers]))
                    if selected_transfers
                    else fraud_prob,
                    6,
                ),
                predicted_typology=pred_typology,
                gnn_risk_score=round(fraud_prob, 6),
            )
        )

    return GraphEvidenceResult(
        case_id=sample.case_id,
        subject_account_id=sample.subject_account_id,
        gnn_risk_score=round(fraud_prob, 6),
        predicted_typology=pred_typology,
        typology_probabilities=typ_probs,
        important_edge_scores=attributions,
        important_subgraph_txn_ids=important_txn_ids,
        important_account_ids=important_accounts,
        important_device_ids=important_devices,
        message_paths=message_paths,
        claim_candidates=candidates,
    )


def evaluate_evidence_bridge(
    model: MultigraphFraudGNN,
    scaler: GraphFeatureScaler,
    samples: list[CaseGraphSample],
    decision_threshold: float = 0.5,
) -> dict[str, object]:
    """Evaluate Graph Evidence Bridge on cases with non-empty gold evidence sets."""
    precisions: list[float] = []
    recalls: list[float] = []
    f1s: list[float] = []
    total_tp = 0
    total_pred = 0
    total_gold = 0

    per_typology_hits: dict[str, list[tuple[float, float]]] = defaultdict(list)

    for sample in samples:
        gold_set = set(sample.gold_evidence_txn_ids)
        if not gold_set:
            continue
        res = extract_graph_evidence(
            model, scaler, sample, decision_threshold=decision_threshold
        )
        pred_set = set(res.important_subgraph_txn_ids)
        tp = len(pred_set & gold_set)
        prec = tp / len(pred_set) if pred_set else 0.0
        rec = tp / len(gold_set)
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0

        precisions.append(prec)
        recalls.append(rec)
        f1s.append(f1)
        total_tp += tp
        total_pred += len(pred_set)
        total_gold += len(gold_set)
        per_typology_hits[str(sample.gold_typology)].append((prec, rec))

    micro_p = (total_tp / total_pred) if total_pred else 0.0
    micro_r = (total_tp / total_gold) if total_gold else 0.0
    micro_f1 = (2 * micro_p * micro_r / (micro_p + micro_r)) if (micro_p + micro_r) > 0 else 0.0

    per_typology_summary = {
        typ: {
            "count": len(vals),
            "mean_precision": round(float(np.mean([v[0] for v in vals])), 4),
            "mean_recall": round(float(np.mean([v[1] for v in vals])), 4),
        }
        for typ, vals in sorted(per_typology_hits.items())
    }

    return {
        "evaluated_fraud_cases": len(precisions),
        "mean_evidence_precision": round(float(np.mean(precisions)) if precisions else 0.0, 4),
        "mean_evidence_recall": round(float(np.mean(recalls)) if recalls else 0.0, 4),
        "mean_evidence_f1": round(float(np.mean(f1s)) if f1s else 0.0, 4),
        "micro_evidence_precision": round(micro_p, 4),
        "micro_evidence_recall": round(micro_r, 4),
        "micro_evidence_f1": round(micro_f1, 4),
        "per_typology": per_typology_summary,
    }
