# Provenance-Verified Fraud Investigation Copilot (PVFIC)

An academic research-oriented financial fraud investigation assistant demonstrating **verification-first report compilation**:

```text
INVESTIGATE -> GENERATE STRUCTURED CLAIMS -> VERIFY CLAIMS -> GATE -> COMPILE REPORT
```

Only claims that are deterministically **VERIFIED** against the original DuckDB transaction snapshot are permitted to enter the factual narrative of an investigation report. The language model never verifies its own factual claims.

> **Research Disclaimer:** PVFIC is an academic investigation-support prototype operating strictly on synthetic financial data. It does not process real banking records and never claims to determine real-world criminal guilt.

## Architecture Overview

- **Stage A — ACQUIRE (`pvfic.evidence`, `pvfic.bench`)**: Synthetic case bundles loaded into DuckDB (`transactions`, `accounts`, `devices`, `kyc`, `complaints`, `sessions`) and accessed exclusively through the typed, logged, replayable Evidence API (`get_txn`, `agg`, `neighbors`, `motif_match`, `device_link`, `complaint_search`, `kyc`).
- **Stage B — CLAIM (`pvfic.claims`)**: Frozen Pydantic v2 schemas for six claim types (`LOOKUP`, `AGGREGATE`, `MOTIF`, `TEMPORAL`, `LINK`, `INFER`).
- **Stage C — VERIFY (`pvfic.verify`, `pvfic.ledger`)**: Pure deterministic Python verifier (no LLM imports) producing `VERIFIED`, `REFUTED`, `UNSUPPORTED`, or `DISPUTED` verdicts, a cross-source Contradiction Engine, and a SHA-256 hash-chained provenance ledger.
- **Stage D — COMPILE (`pvfic.compile`)**: Verification-gated report compiler binding factual tokens to verified claim IDs with bounded regeneration and deterministic template fallback.
- **Graph & GNN (`pvfic.graph`)**: NetworkX + PyTorch Geometric multigraph representation with ego-IDs, port numbering, reverse message passing, and a Graph Evidence Bridge converting important subgraphs into verifiable `MOTIF` / `LINK` claims.
- **AI Agents (`pvfic.agents`)**: Step-budgeted LangGraph investigation workflow with Graph Risk, Typology, Timeline, and Cross-Source agents plus a deterministic mock LLM mode for offline reproducibility.

## Quick Start (Local Development)

### Backend
```powershell
.\.venv\Scripts\python.exe -m pip install -e ./backend[dev]
.\.venv\Scripts\pytest.exe backend/tests
.\.venv\Scripts\python.exe -m uvicorn pvfic.api.app:app --reload --host 127.0.0.1 --port 8000
```

### Synthetic Dataset & GNN Training (Phases 2–3)
```powershell
# Regenerate 250-case synthetic dataset and DuckDB snapshot
.\.venv\Scripts\python.exe scripts/generate_dataset.py --cases 250 --seed 42

# Train Logistic Baseline + Multigraph PyG GNN (3 seeds) and evaluate Graph Evidence Bridge
.\.venv\Scripts\python.exe -m pvfic.graph.train --seeds 42 1337 2025 --epochs 80
```

### Frontend
```powershell
cd frontend
npm install
npm run dev
```

## Phase Status

See [DEVELOPMENT_PROGRESS.md](DEVELOPMENT_PROGRESS.md) for current module status, test results, and known environment notes.
