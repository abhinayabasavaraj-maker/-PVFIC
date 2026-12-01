# PVFIC Development Progress

## Current Phase: Phase 3 — Complete (Ready for Phase 4: Claim Schema, Verifier & Provenance Ledger)

### Environment Notes
- OS: Windows
- Local Python: `3.10.11` (used in `.venv/`; target compatibility `>=3.10`, Docker uses `python:3.11-slim`).
- Node.js: `v26.10.0`, npm: `11.19.1`
- Note: `docker` and `make` are not installed on the local Windows PATH; `Makefile` and `docker-compose.yml` are still provided for Unix/container reproducibility, and direct Python/npm commands are documented alongside them.
- Note: FastAPI `TestClient` creates an `anyio` blocking portal using `socket.socketpair()`, which blocks inside restricted sandboxes on Windows; `pytest` passes in `0.79s` in normal local terminal execution.

### Module Checklist
- [x] Phase 1: Repository structure, Git init, Python `.venv`, FastAPI health endpoint (`2/2` tests passed locally in `0.79s`, `health_check()` & imports verified), Vite React TypeScript shell (`tsc && vite build` passed in `657ms`), documentation
- [x] Phase 2: Synthetic dataset generator (`250` cases: `50 dev`, `50 val`, `150 test`; traps `T1-T5`; 5 formal typologies + benign), frozen case-bundle schema, DuckDB snapshot loader (`pvfic_snapshot.duckdb` validated with `0` integrity errors), NetworkX graph builder + Cytoscape serializer (`5/5` tests in `backend/tests/test_phase2_data.py` passed in `4.23s`)
- [x] Phase 3: Graph feature engineering (`21` node features, `15` edge features with ego IDs, chronological port numbering, reverse message passing), `LogisticGraphBaseline`, PyG `MultigraphFraudGNN` (`GINEConv` + gated edge readout), Graph Evidence Bridge (`MOTIF`/`LINK` unverified candidates), 3-seed evaluation (`models/checkpoints/gnn_multigraph.pt`, `baseline_logreg.pkl`, `reports/evaluation/phase3_gnn_metrics.json`, `phase3_gnn_curves.png`)
- [ ] Phase 4: Claim schema freeze, 6 deterministic verifiers, contradiction engine, provenance ledger + offline CLI
- [ ] Phase 4: Claim schema freeze, 6 deterministic verifiers, contradiction engine, provenance ledger + offline CLI
- [ ] Phase 5: Typed Evidence API + LangGraph multi-agent workflow
- [ ] Phase 6: Verification-gated report compiler + fallback templates
- [ ] Phase 7: Full React Investigation Dashboard (8 screens) connected to FastAPI
- [ ] Phase 8: 250-case benchmark, baselines B0–B4, 3-seed evaluation, plots, tamper experiment
- [ ] Phase 9: End-to-end verification, hand audit documentation, demo script, final reproducibility check

### Known Issues / Trade-offs
- None blocking in Phase 1; pending dependency install verification and initial test run.
