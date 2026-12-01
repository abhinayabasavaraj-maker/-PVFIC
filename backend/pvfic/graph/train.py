"""Training, leakage-free evaluation, checkpointing, and visualization for Phase 3."""

from __future__ import annotations

import argparse
import json
import pickle
import random
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from torch_geometric.loader import DataLoader

from pvfic.config import get_settings
from pvfic.graph.evidence_bridge import evaluate_evidence_bridge
from pvfic.graph.features import CaseGraphSample, load_case_graph_samples_from_duckdb
from pvfic.graph.models import (
    GraphFeatureScaler,
    LogisticGraphBaseline,
    MultigraphFraudGNN,
    TYPOLOGY_CLASSES,
    TYPOLOGY_TO_IDX,
)


def set_global_seed(seed: int) -> None:
    """Fix all RNG seeds for reproducible CPU/PyTorch runs."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def partition_and_verify_splits(
    samples: list[CaseGraphSample],
) -> tuple[list[CaseGraphSample], list[CaseGraphSample], list[CaseGraphSample]]:
    """Split samples into dev/val/test and enforce zero case/account leakage."""
    dev = [s for s in samples if s.split == "dev"]
    val = [s for s in samples if s.split == "val"]
    test = [s for s in samples if s.split == "test"]

    if not dev or not val or not test:
        raise ValueError(
            f"All splits must be non-empty: dev={len(dev)}, val={len(val)}, test={len(test)}"
        )

    dev_cases = {s.case_id for s in dev}
    val_cases = {s.case_id for s in val}
    test_cases = {s.case_id for s in test}
    assert dev_cases.isdisjoint(val_cases)
    assert dev_cases.isdisjoint(test_cases)
    assert val_cases.isdisjoint(test_cases)

    dev_nodes = {nid for s in dev for nid in s.node_ids}
    val_nodes = {nid for s in val for nid in s.node_ids}
    test_nodes = {nid for s in test for nid in s.node_ids}
    assert dev_nodes.isdisjoint(val_nodes), "Node leakage between dev and val!"
    assert dev_nodes.isdisjoint(test_nodes), "Node leakage between dev and test!"
    assert val_nodes.isdisjoint(test_nodes), "Node leakage between val and test!"

    return dev, val, test


def select_best_threshold(y_true: np.ndarray, probs: np.ndarray) -> float:
    """Select binary classification threshold maximizing F1 strictly on validation split."""
    best_thresh = 0.5
    best_f1 = -1.0
    for thresh in np.linspace(0.20, 0.85, 27):
        preds = (probs >= thresh).astype(np.int64)
        score = float(f1_score(y_true, preds, zero_division=0))
        if score > best_f1:
            best_f1 = score
            best_thresh = float(thresh)
    return round(best_thresh, 4)


def compute_classification_metrics(
    samples: list[CaseGraphSample],
    fraud_probs: np.ndarray,
    typ_probs: np.ndarray,
    threshold: float,
) -> dict[str, Any]:
    """Compute real binary, multiclass, and T5 trap metrics on a given split."""
    y_fraud = np.array([int(s.gold_is_fraud or 0) for s in samples], dtype=np.int64)
    y_typ = np.array([TYPOLOGY_TO_IDX[str(s.gold_typology)] for s in samples], dtype=np.int64)

    fraud_preds = (fraud_probs >= threshold).astype(np.int64)
    typ_preds = np.argmax(typ_probs, axis=1)

    t5_indices = [
        i for i, s in enumerate(samples) if "T5_plausible_wrong_typology" in s.trap_types
    ]
    t5_fp = int(sum(1 for i in t5_indices if fraud_preds[i] == 1))
    t5_fpr = (t5_fp / len(t5_indices)) if t5_indices else 0.0

    cm = confusion_matrix(y_typ, typ_preds, labels=list(range(len(TYPOLOGY_CLASSES))))

    return {
        "count": len(samples),
        "threshold": threshold,
        "binary_precision": round(float(precision_score(y_fraud, fraud_preds, zero_division=0)), 4),
        "binary_recall": round(float(recall_score(y_fraud, fraud_preds, zero_division=0)), 4),
        "binary_f1": round(float(f1_score(y_fraud, fraud_preds, zero_division=0)), 4),
        "auprc": round(float(average_precision_score(y_fraud, fraud_probs)), 4),
        "roc_auc": round(float(roc_auc_score(y_fraud, fraud_probs)), 4),
        "typology_macro_f1": round(float(f1_score(y_typ, typ_preds, average="macro", zero_division=0)), 4),
        "typology_accuracy": round(float((typ_preds == y_typ).mean()), 4),
        "t5_trap_count": len(t5_indices),
        "t5_false_positives": t5_fp,
        "t5_false_positive_rate": round(float(t5_fpr), 4),
        "confusion_matrix": cm.tolist(),
    }


def _predict_gnn(
    model: MultigraphFraudGNN,
    scaler: GraphFeatureScaler,
    samples: list[CaseGraphSample],
) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    loader = DataLoader(
        [scaler.transform_data(s.data) for s in samples],
        batch_size=32,
        shuffle=False,
    )
    fraud_probs_list: list[np.ndarray] = []
    typ_probs_list: list[np.ndarray] = []
    with torch.no_grad():
        for batch in loader:
            out = model(batch)
            fraud_probs_list.append(out["fraud_prob"].cpu().numpy())
            typ_probs_list.append(torch.softmax(out["typology_logits"], dim=-1).cpu().numpy())
    return np.concatenate(fraud_probs_list, axis=0), np.concatenate(typ_probs_list, axis=0)


def train_single_seed(
    dev_samples: list[CaseGraphSample],
    val_samples: list[CaseGraphSample],
    test_samples: list[CaseGraphSample],
    seed: int = 42,
    epochs: int = 80,
    hidden_dim: int = 64,
    lr: float = 2e-3,
) -> dict[str, Any]:
    """Train both LogisticBaseline and MultigraphFraudGNN for one random seed."""
    set_global_seed(seed)

    # 1. Baseline model (fit on dev, tune threshold on val, evaluate on val & test)
    baseline = LogisticGraphBaseline(seed=seed)
    baseline.fit(dev_samples)
    base_val_fp, base_val_tp = baseline.predict(val_samples)
    y_val = np.array([int(s.gold_is_fraud or 0) for s in val_samples], dtype=np.int64)
    base_thresh = select_best_threshold(y_val, base_val_fp)
    base_val_metrics = compute_classification_metrics(val_samples, base_val_fp, base_val_tp, base_thresh)
    base_test_fp, base_test_tp = baseline.predict(test_samples)
    base_test_metrics = compute_classification_metrics(test_samples, base_test_fp, base_test_tp, base_thresh)

    # 2. GNN scaler fit strictly on dev
    scaler = GraphFeatureScaler.fit(dev_samples)
    dev_loader_data = []
    for s in dev_samples:
        d = scaler.transform_data(s.data)
        d.y_typ = torch.tensor([TYPOLOGY_TO_IDX[str(s.gold_typology)]], dtype=torch.long)
        dev_loader_data.append(d)

    train_loader = DataLoader(dev_loader_data, batch_size=16, shuffle=True)

    model = MultigraphFraudGNN(hidden_dim=hidden_dim, num_layers=3, dropout=0.2)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    bce_loss = nn.BCEWithLogitsLoss()
    ce_loss = nn.CrossEntropyLoss()

    best_val_score = -1.0
    best_state: dict[str, torch.Tensor] | None = None
    best_epoch = 0
    history: list[dict[str, float]] = []

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for batch in train_loader:
            optimizer.zero_grad()
            out = model(batch)
            y_b = batch.y_fraud.float()
            y_t = batch.y_typ.view(-1)
            loss_f = bce_loss(out["fraud_logit"], y_b)
            loss_t = ce_loss(out["typology_logits"], y_t)
            loss_sparse = 1e-3 * out["edge_scores"].mean() if out["edge_scores"].numel() > 0 else 0.0
            loss = loss_f + loss_t + loss_sparse
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            optimizer.step()
            total_loss += float(loss.item()) * int(batch.num_graphs)

        val_fp, val_tp = _predict_gnn(model, scaler, val_samples)
        val_m = compute_classification_metrics(val_samples, val_fp, val_tp, 0.5)
        selection_score = 0.5 * val_m["auprc"] + 0.5 * val_m["typology_macro_f1"]
        history.append(
            {
                "epoch": float(epoch),
                "train_loss": round(total_loss / len(dev_samples), 4),
                "val_auprc": val_m["auprc"],
                "val_macro_f1": val_m["typology_macro_f1"],
            }
        )
        if selection_score > best_val_score:
            best_val_score = selection_score
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    assert best_state is not None
    model.load_state_dict(best_state)

    # Calibrate binary decision threshold strictly on validation set
    gnn_val_fp, gnn_val_tp = _predict_gnn(model, scaler, val_samples)
    gnn_thresh = select_best_threshold(y_val, gnn_val_fp)
    gnn_val_metrics = compute_classification_metrics(val_samples, gnn_val_fp, gnn_val_tp, gnn_thresh)

    gnn_test_fp, gnn_test_tp = _predict_gnn(model, scaler, test_samples)
    gnn_test_metrics = compute_classification_metrics(test_samples, gnn_test_fp, gnn_test_tp, gnn_thresh)

    bridge_test_metrics = evaluate_evidence_bridge(
        model, scaler, test_samples, decision_threshold=gnn_thresh
    )

    return {
        "seed": seed,
        "best_epoch": best_epoch,
        "baseline": baseline,
        "baseline_val_metrics": base_val_metrics,
        "baseline_test_metrics": base_test_metrics,
        "baseline_test_probs": base_test_fp,
        "gnn_model": model,
        "gnn_scaler": scaler,
        "gnn_threshold": gnn_thresh,
        "gnn_val_metrics": gnn_val_metrics,
        "gnn_test_metrics": gnn_test_metrics,
        "gnn_test_probs": gnn_test_fp,
        "gnn_test_typ_probs": gnn_test_tp,
        "evidence_bridge_test": bridge_test_metrics,
        "history": history,
    }


def save_phase3_plots(
    test_samples: list[CaseGraphSample],
    run_result: dict[str, Any],
    output_path: Path,
) -> Path:
    """Generate publication-quality 4-panel Phase 3 evaluation figure."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    y_test = np.array([int(s.gold_is_fraud or 0) for s in test_samples], dtype=np.int64)
    base_probs = run_result["baseline_test_probs"]
    gnn_probs = run_result["gnn_test_probs"]
    base_m = run_result["baseline_test_metrics"]
    gnn_m = run_result["gnn_test_metrics"]

    fig, axes = plt.subplots(2, 2, figsize=(12, 9.5), dpi=160)
    fig.patch.set_facecolor("#F7F6F2")

    # Panel 1: Precision-Recall Curve
    ax = axes[0, 0]
    p_b, r_b, _ = precision_recall_curve(y_test, base_probs)
    p_g, r_g, _ = precision_recall_curve(y_test, gnn_probs)
    ax.plot(r_b, p_b, label=f"Logistic Baseline (AUPRC={base_m['auprc']:.3f})", color="#B4690E", lw=2)
    ax.plot(r_g, p_g, label=f"Multigraph GNN (AUPRC={gnn_m['auprc']:.3f})", color="#3B6E57", lw=2.3)
    ax.set_title("Held-Out Test Precision-Recall Curve", fontweight="bold")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.grid(alpha=0.25)
    ax.legend(loc="lower left", fontsize=8.5)

    # Panel 2: ROC Curve
    ax = axes[0, 1]
    fpr_b, tpr_b, _ = roc_curve(y_test, base_probs)
    fpr_g, tpr_g, _ = roc_curve(y_test, gnn_probs)
    ax.plot(fpr_b, tpr_b, label=f"Logistic Baseline (AUC={base_m['roc_auc']:.3f})", color="#B4690E", lw=2)
    ax.plot(fpr_g, tpr_g, label=f"Multigraph GNN (AUC={gnn_m['roc_auc']:.3f})", color="#3B6E57", lw=2.3)
    ax.plot([0, 1], [0, 1], "--", color="#999999", lw=1)
    ax.set_title("Held-Out Test ROC Curve", fontweight="bold")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.grid(alpha=0.25)
    ax.legend(loc="lower right", fontsize=8.5)

    # Panel 3: Baseline vs GNN Metric Comparison
    ax = axes[1, 0]
    metric_keys = ["binary_f1", "auprc", "typology_macro_f1", "typology_accuracy"]
    metric_labels = ["Binary F1", "AUPRC", "Typology\nMacro-F1", "Typology\nAccuracy"]
    x_pos = np.arange(len(metric_keys))
    w = 0.34
    ax.bar(x_pos - w / 2, [base_m[k] for k in metric_keys], w, label="Logistic Baseline", color="#D69E2E")
    ax.bar(x_pos + w / 2, [gnn_m[k] for k in metric_keys], w, label="Multigraph GNN", color="#3B6E57")
    ax.set_xticks(x_pos)
    ax.set_xticklabels(metric_labels, fontsize=9)
    ax.set_ylim(0, 1.22)
    ax.set_title("Baseline vs. Multigraph GNN (Test Split, n=150)", fontweight="bold")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="upper right", ncol=2, fontsize=8.5, frameon=True)

    # Panel 4: Typology Confusion Matrix (GNN)
    ax = axes[1, 1]
    cm = np.array(gnn_m["confusion_matrix"], dtype=np.int64)
    im = ax.imshow(cm, cmap="Greens")
    ax.set_xticks(range(len(TYPOLOGY_CLASSES)))
    ax.set_yticks(range(len(TYPOLOGY_CLASSES)))
    short_labels = ["fan_in", "fan_out", "smurf", "rapid", "dev", "benign"]
    ax.set_xticklabels(short_labels, rotation=30, ha="right", fontsize=8.5)
    ax.set_yticklabels(short_labels, fontsize=8.5)
    ax.set_xlabel("Predicted Typology")
    ax.set_ylabel("Gold Typology")
    ax.set_title("GNN Typology Confusion Matrix (Test Split)", fontweight="bold")
    for r in range(cm.shape[0]):
        for c in range(cm.shape[1]):
            val = cm[r, c]
            ax.text(
                c,
                r,
                str(val),
                ha="center",
                va="center",
                color="white" if val > cm.max() * 0.5 else "#1A2420",
                fontsize=8.5,
            )
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    plt.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    return output_path


def run_phase3_pipeline(
    snapshot_path: Path,
    models_dir: Path,
    reports_dir: Path,
    seeds: list[int] | None = None,
    epochs: int = 80,
) -> dict[str, Any]:
    """Run full Phase 3 training, multi-seed evaluation, checkpoint saving, and plotting."""
    seed_list = seeds or [42, 1337, 2025]
    samples = load_case_graph_samples_from_duckdb(snapshot_path, include_labels=True)
    dev, val, test = partition_and_verify_splits(samples)

    per_seed_summaries: list[dict[str, Any]] = []
    primary_run: dict[str, Any] | None = None

    for idx, s in enumerate(seed_list):
        res = train_single_seed(dev, val, test, seed=s, epochs=epochs)
        if idx == 0:
            primary_run = res
        per_seed_summaries.append(
            {
                "seed": s,
                "best_epoch": res["best_epoch"],
                "gnn_threshold": res["gnn_threshold"],
                "baseline_test": res["baseline_test_metrics"],
                "gnn_val": res["gnn_val_metrics"],
                "gnn_test": res["gnn_test_metrics"],
                "evidence_bridge_test": res["evidence_bridge_test"],
            }
        )

    assert primary_run is not None
    checkpoints_dir = models_dir / "checkpoints"
    checkpoints_dir.mkdir(parents=True, exist_ok=True)

    # Save primary GNN checkpoint + scaler + config
    gnn_ckpt_path = checkpoints_dir / "gnn_multigraph.pt"
    torch.save(
        {
            "model_state_dict": primary_run["gnn_model"].state_dict(),
            "model_config": {
                "node_dim": primary_run["gnn_model"].node_dim,
                "edge_dim": primary_run["gnn_model"].edge_dim,
                "hidden_dim": primary_run["gnn_model"].hidden_dim,
                "num_layers": primary_run["gnn_model"].num_layers,
                "num_typologies": primary_run["gnn_model"].num_typologies,
                "dropout": primary_run["gnn_model"].dropout,
            },
            "scaler_state_dict": primary_run["gnn_scaler"].to_state_dict(),
            "decision_threshold": primary_run["gnn_threshold"],
            "seed": primary_run["seed"],
            "best_epoch": primary_run["best_epoch"],
            "dev_case_ids": [s.case_id for s in dev],
            "val_case_ids": [s.case_id for s in val],
            "test_case_ids": [s.case_id for s in test],
        },
        gnn_ckpt_path,
    )

    # Save baseline checkpoint
    baseline_ckpt_path = checkpoints_dir / "baseline_logreg.pkl"
    with baseline_ckpt_path.open("wb") as f:
        pickle.dump(
            {
                "model": primary_run["baseline"],
                "threshold": primary_run["baseline_val_metrics"]["threshold"],
                "seed": primary_run["seed"],
            },
            f,
        )

    eval_dir = reports_dir / "evaluation"
    eval_dir.mkdir(parents=True, exist_ok=True)
    plot_path = save_phase3_plots(test, primary_run, eval_dir / "phase3_gnn_curves.png")

    def _agg(key: str, group: str) -> dict[str, float]:
        vals = [float(r[group][key]) for r in per_seed_summaries]
        return {"mean": round(float(np.mean(vals)), 4), "std": round(float(np.std(vals)), 4)}

    report_payload = {
        "snapshot_path": str(snapshot_path),
        "split_sizes": {"dev": len(dev), "val": len(val), "test": len(test)},
        "seeds": seed_list,
        "training_config": {
            "epochs": epochs,
            "hidden_dim": 64,
            "num_layers": 3,
            "lr": 2e-3,
            "multigraph_adaptations": [
                "ego_identifiers",
                "chronological_port_numbering",
                "reverse_message_passing",
            ],
        },
        "artifacts": {
            "gnn_checkpoint": str(gnn_ckpt_path),
            "baseline_checkpoint": str(baseline_ckpt_path),
            "plot_path": str(plot_path),
        },
        "aggregate_test_summary": {
            "baseline": {
                "auprc": _agg("auprc", "baseline_test"),
                "binary_f1": _agg("binary_f1", "baseline_test"),
                "typology_macro_f1": _agg("typology_macro_f1", "baseline_test"),
                "t5_false_positive_rate": _agg("t5_false_positive_rate", "baseline_test"),
            },
            "multigraph_gnn": {
                "auprc": _agg("auprc", "gnn_test"),
                "roc_auc": _agg("roc_auc", "gnn_test"),
                "binary_f1": _agg("binary_f1", "gnn_test"),
                "typology_macro_f1": _agg("typology_macro_f1", "gnn_test"),
                "typology_accuracy": _agg("typology_accuracy", "gnn_test"),
                "t5_false_positive_rate": _agg("t5_false_positive_rate", "gnn_test"),
            },
            "graph_evidence_bridge": {
                "mean_evidence_precision": _agg("mean_evidence_precision", "evidence_bridge_test"),
                "mean_evidence_recall": _agg("mean_evidence_recall", "evidence_bridge_test"),
                "mean_evidence_f1": _agg("mean_evidence_f1", "evidence_bridge_test"),
            },
        },
        "per_seed_runs": per_seed_summaries,
    }

    metrics_path = eval_dir / "phase3_gnn_metrics.json"
    metrics_path.write_text(json.dumps(report_payload, indent=2), encoding="utf-8")
    return report_payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Train & evaluate PVFIC Baseline & Multigraph GNN.")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 1337, 2025])
    parser.add_argument("--epochs", type=int, default=80)
    args = parser.parse_args()

    settings = get_settings()
    snapshot_path = settings.resolved_data_dir / "snapshots" / "pvfic_snapshot.duckdb"
    summary = run_phase3_pipeline(
        snapshot_path=snapshot_path,
        models_dir=settings.resolved_models_dir,
        reports_dir=settings.resolved_reports_dir,
        seeds=args.seeds,
        epochs=args.epochs,
    )
    print(json.dumps(summary["aggregate_test_summary"], indent=2))


if __name__ == "__main__":
    main()
