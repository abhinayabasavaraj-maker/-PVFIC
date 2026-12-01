"""Inference loader for saved Multigraph GNN checkpoints and Graph Evidence Bridge."""

from __future__ import annotations

from pathlib import Path

import torch

from pvfic.graph.builder import build_case_graph_from_duckdb
from pvfic.graph.evidence_bridge import GraphEvidenceResult, extract_graph_evidence
from pvfic.graph.features import graph_to_pyg_data
from pvfic.graph.models import GraphFeatureScaler, MultigraphFraudGNN


def load_gnn_checkpoint(
    checkpoint_path: Path,
) -> tuple[MultigraphFraudGNN, GraphFeatureScaler, float]:
    """Load trained MultigraphFraudGNN, dev-fit scaler, and calibrated threshold."""
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    cfg = ckpt["model_config"]
    model = MultigraphFraudGNN(
        node_dim=int(cfg["node_dim"]),
        edge_dim=int(cfg["edge_dim"]),
        hidden_dim=int(cfg["hidden_dim"]),
        num_layers=int(cfg["num_layers"]),
        num_typologies=int(cfg["num_typologies"]),
        dropout=float(cfg["dropout"]),
    )
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    scaler = GraphFeatureScaler.from_state_dict(ckpt["scaler_state_dict"])
    threshold = float(ckpt.get("decision_threshold", 0.5))
    return model, scaler, threshold


def analyze_case_graph(
    snapshot_path: Path,
    checkpoint_path: Path,
    case_id: str,
    split: str = "test",
) -> GraphEvidenceResult:
    """Run GNN prediction and Graph Evidence Bridge for a single case in DuckDB."""
    model, scaler, threshold = load_gnn_checkpoint(checkpoint_path)
    nx_g = build_case_graph_from_duckdb(snapshot_path, case_id)
    sample = graph_to_pyg_data(nx_g, case_id=case_id, split=split)
    return extract_graph_evidence(model, scaler, sample, decision_threshold=threshold)
