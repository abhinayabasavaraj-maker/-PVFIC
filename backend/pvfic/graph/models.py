"""Baseline tabular-graph model and PyTorch Geometric Multigraph GNN."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from torch_geometric.data import Batch, Data
from torch_geometric.nn import GINEConv

from pvfic.bench.schemas import Typology
from pvfic.graph.features import CaseGraphSample, EDGE_FEATURE_NAMES, NODE_FEATURE_NAMES


TYPOLOGY_CLASSES: tuple[str, ...] = tuple(t.value for t in Typology)
TYPOLOGY_TO_IDX: dict[str, int] = {name: i for i, name in enumerate(TYPOLOGY_CLASSES)}


@dataclass
class GraphFeatureScaler:
    """Z-score scaler fit strictly on the development split (no val/test leakage)."""

    node_mean: np.ndarray
    node_std: np.ndarray
    edge_mean: np.ndarray
    edge_std: np.ndarray

    @classmethod
    def fit(cls, dev_samples: list[CaseGraphSample]) -> "GraphFeatureScaler":
        if not dev_samples:
            raise ValueError("Cannot fit GraphFeatureScaler on empty dev_samples.")
        node_stack = np.concatenate([s.data.x.numpy() for s in dev_samples], axis=0)
        edge_list = [s.data.edge_attr.numpy() for s in dev_samples if s.data.edge_attr.shape[0] > 0]
        edge_stack = (
            np.concatenate(edge_list, axis=0)
            if edge_list
            else np.zeros((1, len(EDGE_FEATURE_NAMES)), dtype=np.float32)
        )
        node_mean = node_stack.mean(axis=0).astype(np.float32)
        node_std = np.where(node_stack.std(axis=0) > 1e-6, node_stack.std(axis=0), 1.0).astype(np.float32)
        edge_mean = edge_stack.mean(axis=0).astype(np.float32)
        edge_std = np.where(edge_stack.std(axis=0) > 1e-6, edge_stack.std(axis=0), 1.0).astype(np.float32)
        return cls(node_mean=node_mean, node_std=node_std, edge_mean=edge_mean, edge_std=edge_std)

    def transform_data(self, data: Data) -> Data:
        """Return a cloned PyG Data with standardized node & edge features."""
        nm = torch.from_numpy(self.node_mean).to(data.x.device)
        ns = torch.from_numpy(self.node_std).to(data.x.device)
        em = torch.from_numpy(self.edge_mean).to(data.edge_attr.device)
        es = torch.from_numpy(self.edge_std).to(data.edge_attr.device)
        cloned = data.clone()
        cloned.x = (data.x - nm) / ns
        if data.edge_attr.shape[0] > 0:
            cloned.edge_attr = (data.edge_attr - em) / es
        return cloned

    def to_state_dict(self) -> dict[str, list[float]]:
        return {
            "node_mean": self.node_mean.tolist(),
            "node_std": self.node_std.tolist(),
            "edge_mean": self.edge_mean.tolist(),
            "edge_std": self.edge_std.tolist(),
        }

    @classmethod
    def from_state_dict(cls, state: dict[str, list[float]]) -> "GraphFeatureScaler":
        return cls(
            node_mean=np.asarray(state["node_mean"], dtype=np.float32),
            node_std=np.asarray(state["node_std"], dtype=np.float32),
            edge_mean=np.asarray(state["edge_mean"], dtype=np.float32),
            edge_std=np.asarray(state["edge_std"], dtype=np.float32),
        )


def case_summary_vector(sample: CaseGraphSample) -> np.ndarray:
    """Build fixed-size tabular graph summary vector for the baseline classifier."""
    x = sample.data.x.numpy()
    subj_vec = x[sample.subject_node_idx]
    other_mask = np.ones(x.shape[0], dtype=bool)
    other_mask[sample.subject_node_idx] = False
    other_x = x[other_mask] if other_mask.any() else x

    e = sample.data.edge_attr.numpy()
    if e.shape[0] > 0:
        # Use forward edges only to avoid double-counting reverse edges
        fwd_mask = e[:, 2] < 0.5
        e_fwd = e[fwd_mask] if fwd_mask.any() else e
        e_mean = e_fwd.mean(axis=0)
        e_max = e_fwd.max(axis=0)
        e_count = np.array([float(e_fwd.shape[0])], dtype=np.float32)
    else:
        e_mean = np.zeros(len(EDGE_FEATURE_NAMES), dtype=np.float32)
        e_max = np.zeros(len(EDGE_FEATURE_NAMES), dtype=np.float32)
        e_count = np.array([0.0], dtype=np.float32)

    return np.concatenate(
        [
            subj_vec,
            other_x.mean(axis=0),
            other_x.max(axis=0),
            e_mean,
            e_max,
            e_count,
        ],
        axis=0,
    ).astype(np.float32)


class LogisticGraphBaseline:
    """Interpretable baseline using LogisticRegression over engineered graph features."""

    def __init__(self, seed: int = 42, c_reg: float = 0.5) -> None:
        self.seed = seed
        self.c_reg = c_reg
        self.scaler = StandardScaler()
        self.fraud_clf = LogisticRegression(
            C=c_reg,
            class_weight="balanced",
            max_iter=2000,
            random_state=seed,
        )
        self.typology_clf = LogisticRegression(
            C=c_reg,
            class_weight="balanced",
            max_iter=2000,
            random_state=seed,
        )
        self.fitted = False

    def fit(self, dev_samples: list[CaseGraphSample]) -> "LogisticGraphBaseline":
        X = np.stack([case_summary_vector(s) for s in dev_samples], axis=0)
        y_fraud = np.array([int(s.gold_is_fraud or 0) for s in dev_samples], dtype=np.int64)
        y_typ = np.array([TYPOLOGY_TO_IDX[str(s.gold_typology)] for s in dev_samples], dtype=np.int64)

        X_scaled = self.scaler.fit_transform(X)
        self.fraud_clf.fit(X_scaled, y_fraud)
        self.typology_clf.fit(X_scaled, y_typ)
        self.fitted = True
        return self

    def predict(self, samples: list[CaseGraphSample]) -> tuple[np.ndarray, np.ndarray]:
        """Return (fraud_probs [N], typology_probs [N, C])."""
        if not self.fitted:
            raise RuntimeError("LogisticGraphBaseline must be fit before calling predict().")
        X = np.stack([case_summary_vector(s) for s in samples], axis=0)
        X_scaled = self.scaler.transform(X)
        fraud_probs = self.fraud_clf.predict_proba(X_scaled)[:, 1]
        typ_probs_raw = self.typology_clf.predict_proba(X_scaled)
        # Align columns to TYPOLOGY_CLASSES even if a rare class was absent
        typ_probs = np.zeros((len(samples), len(TYPOLOGY_CLASSES)), dtype=np.float32)
        for col_idx, cls_idx in enumerate(self.typology_clf.classes_):
            typ_probs[:, int(cls_idx)] = typ_probs_raw[:, col_idx]
        return fraud_probs.astype(np.float32), typ_probs


class MultigraphFraudGNN(nn.Module):
    """Edge-conditioned Multigraph GNN (GINEConv + Edge Attention + Ego Readout)."""

    def __init__(
        self,
        node_dim: int = len(NODE_FEATURE_NAMES),
        edge_dim: int = len(EDGE_FEATURE_NAMES),
        hidden_dim: int = 64,
        num_layers: int = 3,
        num_typologies: int = len(TYPOLOGY_CLASSES),
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.node_dim = node_dim
        self.edge_dim = edge_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.num_typologies = num_typologies
        self.dropout = dropout

        self.node_enc = nn.Sequential(
            nn.Linear(node_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )
        self.edge_enc = nn.Sequential(
            nn.Linear(edge_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )

        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()
        for _ in range(num_layers):
            mlp = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.GELU(),
                nn.Linear(hidden_dim, hidden_dim),
            )
            self.convs.append(GINEConv(nn=mlp, edge_dim=hidden_dim, train_eps=True))
            self.norms.append(nn.LayerNorm(hidden_dim))

        # Learned edge importance gate for Graph Evidence Bridge
        self.edge_gate = nn.Sequential(
            nn.Linear(hidden_dim * 3, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )
        self.node_attn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, 1),
        )

        # Ego embedding + attention-pooled node + max-pooled node + gated edge context = 4 * hidden_dim
        self.fraud_head = nn.Sequential(
            nn.Linear(hidden_dim * 4, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )
        self.typology_head = nn.Sequential(
            nn.Linear(hidden_dim * 4, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_typologies),
        )

    def forward(
        self,
        batch_data: Data | Batch,
        edge_attr_override: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Run forward pass on single graph or PyG Batch."""
        x = batch_data.x
        edge_index = batch_data.edge_index
        edge_attr = edge_attr_override if edge_attr_override is not None else batch_data.edge_attr

        if hasattr(batch_data, "batch") and batch_data.batch is not None:
            batch_vec = batch_data.batch
            num_graphs = int(batch_data.num_graphs)
        else:
            batch_vec = torch.zeros(x.size(0), dtype=torch.long, device=x.device)
            num_graphs = 1

        h = self.node_enc(x)
        e_emb = self.edge_enc(edge_attr) if edge_attr.size(0) > 0 else edge_attr.new_zeros((0, self.hidden_dim))

        for conv, norm in zip(self.convs, self.norms):
            if edge_index.size(1) > 0:
                h_next = conv(h, edge_index, edge_attr=e_emb)
            else:
                h_next = h
            h_next = norm(h_next)
            h_next = F.gelu(h_next)
            h_next = F.dropout(h_next, p=self.dropout, training=self.training)
            h = h + h_next  # Residual skip connection

        # Compute edge importance weights and gated edge context per graph
        if edge_index.size(1) > 0:
            src_h = h[edge_index[0]]
            dst_h = h[edge_index[1]]
            edge_pair_repr = torch.cat([src_h, dst_h, e_emb], dim=-1)
            edge_scores = torch.sigmoid(self.edge_gate(edge_pair_repr)).squeeze(-1)
            edge_batch = batch_vec[edge_index[0]]
            edge_ctx_list = []
            for g_idx in range(num_graphs):
                e_mask = edge_batch == g_idx
                if e_mask.any():
                    w_e = edge_scores[e_mask]
                    w_norm = w_e / (w_e.sum() + 1e-6)
                    edge_ctx_list.append((w_norm.unsqueeze(-1) * e_emb[e_mask]).sum(dim=0))
                else:
                    edge_ctx_list.append(x.new_zeros((self.hidden_dim,)))
            h_edge_ctx = torch.stack(edge_ctx_list, dim=0)
        else:
            edge_scores = x.new_zeros((0,))
            h_edge_ctx = x.new_zeros((num_graphs, self.hidden_dim))

        # Ego subject node readout per graph in batch
        subj_offsets = batch_data.subject_idx.view(-1)
        if hasattr(batch_data, "ptr") and batch_data.ptr is not None:
            global_subj_idx = batch_data.ptr[:-1] + subj_offsets
        else:
            global_subj_idx = subj_offsets
        h_subject = h[global_subj_idx]

        # Node attention pooling + max pooling per graph
        raw_node_attn = self.node_attn(h).squeeze(-1)
        attn_pooled_list = []
        max_pooled_list = []
        node_attn_weights = torch.zeros_like(raw_node_attn)

        for g_idx in range(num_graphs):
            mask = batch_vec == g_idx
            h_g = h[mask]
            w_g = torch.softmax(raw_node_attn[mask], dim=0)
            node_attn_weights[mask] = w_g
            attn_pooled_list.append((w_g.unsqueeze(-1) * h_g).sum(dim=0))
            max_pooled_list.append(h_g.max(dim=0).values)

        h_attn = torch.stack(attn_pooled_list, dim=0)
        h_max = torch.stack(max_pooled_list, dim=0)
        graph_repr = torch.cat([h_subject, h_attn, h_max, h_edge_ctx], dim=-1)

        fraud_logit = self.fraud_head(graph_repr).squeeze(-1)
        typology_logits = self.typology_head(graph_repr)

        return {
            "fraud_logit": fraud_logit,
            "fraud_prob": torch.sigmoid(fraud_logit),
            "typology_logits": typology_logits,
            "edge_scores": edge_scores,
            "node_attn": node_attn_weights,
        }
