"""Phase 3 tests: graph features, multigraph adaptations, leakage checks, GNN, and Evidence Bridge."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from pvfic.bench.generator import generate_case
from pvfic.bench.schemas import Typology
from pvfic.graph.builder import build_case_graph
from pvfic.graph.evidence_bridge import extract_graph_evidence
from pvfic.graph.features import (
    CaseGraphSample,
    EDGE_FEATURE_NAMES,
    NODE_FEATURE_NAMES,
    graph_to_pyg_data,
    load_case_graph_samples_from_duckdb,
    sample_from_bundle,
)
from pvfic.graph.inference import analyze_case_graph, load_gnn_checkpoint
from pvfic.graph.models import (
    GraphFeatureScaler,
    LogisticGraphBaseline,
    MultigraphFraudGNN,
    TYPOLOGY_CLASSES,
)
from pvfic.graph.train import partition_and_verify_splits, train_single_seed


def test_graph_features_multigraph_adaptations_and_no_label_leakage() -> None:
    """Verify node/edge feature dimensions, ego IDs, port numbering, reverse edges, and zero label leakage."""
    bundle = generate_case(1, master_seed=42)
    sample_a = sample_from_bundle(bundle, include_labels=True)

    # Flip ground-truth is_suspicious on every transaction to verify features ignore it
    flipped_txns = [t.model_copy(update={"is_suspicious": not t.is_suspicious}) for t in bundle.transactions]
    bundle_flipped = bundle.model_copy(update={"transactions": flipped_txns})
    sample_b = sample_from_bundle(bundle_flipped, include_labels=False)

    assert sample_a.data.x.shape[1] == len(NODE_FEATURE_NAMES)
    assert sample_a.data.edge_attr.shape[1] == len(EDGE_FEATURE_NAMES)
    assert torch.allclose(sample_a.data.x, sample_b.data.x)
    assert torch.allclose(sample_a.data.edge_attr, sample_b.data.edge_attr)

    # Ego identifier: exactly one node has is_subject == 1.0
    is_subj_col = sample_a.data.x[:, 2]
    assert int((is_subj_col == 1.0).sum().item()) == 1
    assert sample_a.node_ids[sample_a.subject_node_idx] == bundle.subject_account_id

    # Reverse message passing: equal count of forward and reverse edges
    is_rev_col = sample_a.data.edge_attr[:, 2]
    assert int((is_rev_col == 0.0).sum().item()) == int((is_rev_col == 1.0).sum().item())
    assert sample_a.data.edge_index.shape[1] == 2 * build_case_graph(bundle).number_of_edges()

    # Chronological port numbering strictly positive in (0, 1]
    in_ports = sample_a.data.edge_attr[:, 8]
    out_ports = sample_a.data.edge_attr[:, 9]
    assert torch.all(in_ports > 0.0) and torch.all(in_ports <= 1.0)
    assert torch.all(out_ports > 0.0) and torch.all(out_ports <= 1.0)


def test_split_leakage_guard_rejects_overlapping_nodes() -> None:
    """partition_and_verify_splits must raise AssertionError if a node leaks across splits."""
    s_dev = sample_from_bundle(generate_case(1, master_seed=42))
    s_val = sample_from_bundle(generate_case(51, master_seed=42))
    s_test = sample_from_bundle(generate_case(101, master_seed=42))

    # Clean disjoint splits pass
    d, v, t = partition_and_verify_splits([s_dev, s_val, s_test])
    assert len(d) == 1 and len(v) == 1 and len(t) == 1

    # Inject shared node ID across dev and test
    leaked_test = CaseGraphSample(
        case_id=s_test.case_id,
        split=s_test.split,
        subject_account_id=s_test.subject_account_id,
        subject_node_idx=s_test.subject_node_idx,
        node_ids=[s_dev.node_ids[0]] + s_test.node_ids[1:],
        node_types=s_test.node_types,
        edge_refs=s_test.edge_refs,
        data=s_test.data,
    )
    with pytest.raises(AssertionError, match="Node leakage"):
        partition_and_verify_splits([s_dev, s_val, leaked_test])


def test_baseline_gnn_training_and_evidence_bridge_on_duckdb(tmp_path: Path) -> None:
    """Train baseline & GNN on a real DuckDB slice, save checkpoint, and verify Evidence Bridge."""
    snapshot_path = Path("d:/PVFIC/data/snapshots/pvfic_snapshot.duckdb")
    if not snapshot_path.exists():
        pytest.skip("pvfic_snapshot.duckdb not generated")

    all_samples = load_case_graph_samples_from_duckdb(snapshot_path, include_labels=True)
    dev, val, test = partition_and_verify_splits(all_samples)
    assert (len(dev), len(val), len(test)) == (50, 50, 150)

    # Quick smoke training (12 epochs) to verify end-to-end training & bridge mechanics
    run = train_single_seed(dev, val, test, seed=42, epochs=12)
    assert 0.0 <= run["baseline_test_metrics"]["auprc"] <= 1.0
    assert 0.0 <= run["gnn_test_metrics"]["auprc"] <= 1.0

    model: MultigraphFraudGNN = run["gnn_model"]
    scaler: GraphFeatureScaler = run["gnn_scaler"]

    # Find a shared_device fraud case and a fan_in fraud case in dev/test
    fan_in_sample = next(s for s in test if s.gold_typology == Typology.FAN_IN.value)
    shared_dev_sample = next(s for s in test if s.gold_typology == Typology.SHARED_DEVICE.value)

    ev_fan = extract_graph_evidence(model, scaler, fan_in_sample, decision_threshold=0.5)
    assert 0.0 <= ev_fan.gnn_risk_score <= 1.0
    assert ev_fan.predicted_typology in TYPOLOGY_CLASSES
    assert len(ev_fan.important_subgraph_txn_ids) > 0
    assert len(ev_fan.message_paths) > 0
    assert all(c.verdict == "UNVERIFIED_CANDIDATE" for c in ev_fan.claim_candidates)
    assert any(c.claim_type == "LINK" for c in ev_fan.claim_candidates)

    # All cited evidence txn IDs must exist in the case graph
    case_txns = {er.txn_id for er in fan_in_sample.edge_refs if er.txn_id}
    assert set(ev_fan.important_subgraph_txn_ids).issubset(case_txns)

    ev_dev = extract_graph_evidence(model, scaler, shared_dev_sample, decision_threshold=0.5)
    assert len(ev_dev.important_device_ids) >= 1
    assert any(c.predicate == "shares_device_with" for c in ev_dev.claim_candidates)

    # Verify checkpoint save & reload roundtrip
    ckpt_path = tmp_path / "gnn_test.pt"
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "model_config": {
                "node_dim": model.node_dim,
                "edge_dim": model.edge_dim,
                "hidden_dim": model.hidden_dim,
                "num_layers": model.num_layers,
                "num_typologies": model.num_typologies,
                "dropout": model.dropout,
            },
            "scaler_state_dict": scaler.to_state_dict(),
            "decision_threshold": run["gnn_threshold"],
        },
        ckpt_path,
    )
    loaded_res = analyze_case_graph(snapshot_path, ckpt_path, fan_in_sample.case_id, split="test")
    assert loaded_res.case_id == fan_in_sample.case_id
    assert abs(loaded_res.gnn_risk_score - ev_fan.gnn_risk_score) < 1e-4
