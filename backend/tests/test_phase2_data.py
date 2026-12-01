"""Phase 2 tests: synthetic dataset generation, traps T1-T5, DuckDB storage, and graph builder."""

from __future__ import annotations

from datetime import timedelta
from pathlib import Path

from hypothesis import given, settings as hyp_settings
from hypothesis import strategies as st

from pvfic.bench.generator import generate_case, generate_dataset
from pvfic.bench.schemas import SplitName, TrapType, Typology, format_cents
from pvfic.bench.storage import build_duckdb_snapshot, validate_duckdb_snapshot
from pvfic.bench.typologies import evaluate_typology
from pvfic.graph.builder import (
    build_case_graph,
    build_case_graph_from_duckdb,
    graph_to_cytoscape_json,
)


def test_case_generation_is_deterministic() -> None:
    """Identical seeds produce identical CaseBundle JSON payloads."""
    c1 = generate_case(17, master_seed=42)
    c2 = generate_case(17, master_seed=42)
    c3 = generate_case(17, master_seed=99)

    assert c1.model_dump_json() == c2.model_dump_json()
    assert c1.generator_seed != c3.generator_seed
    assert c1.transactions != c3.transactions


def test_full_250_case_splits_typologies_traps_and_zero_leakage(tmp_path: Path) -> None:
    """Generate 250 cases and verify splits, traps T1-T5, typology coverage, and zero leakage."""
    cases_dir = tmp_path / "cases"
    processed_dir = tmp_path / "processed"
    bundles, manifest = generate_dataset(
        total_cases=250,
        master_seed=42,
        cases_dir=cases_dir,
        processed_dir=processed_dir,
    )

    assert manifest.total_cases == 250
    assert manifest.split_counts == {"dev": 50, "val": 50, "test": 150}
    assert (processed_dir / "manifest.json").exists()
    assert (processed_dir / "transactions.parquet").exists()

    # Every typology must be represented
    for typ in Typology:
        assert manifest.typology_counts.get(typ.value, 0) >= 15

    # Every trap family T1-T5 must be represented
    for trap in TrapType:
        assert manifest.trap_counts.get(trap.value, 0) >= 10

    # Zero ID overlap across splits
    seen_accounts_by_split: dict[SplitName, set[str]] = {s: set() for s in SplitName}
    seen_txns_by_split: dict[SplitName, set[str]] = {s: set() for s in SplitName}

    for b in bundles:
        seen_accounts_by_split[b.split].update(a.account_id for a in b.accounts)
        seen_txns_by_split[b.split].update(t.txn_id for t in b.transactions)

        # Verify formal typology check holds for gold label
        ev = evaluate_typology(
            b.gold_typology,
            subject_account_id=b.subject_account_id,
            transactions=b.transactions,
            sessions=b.sessions,
        )
        assert ev.satisfied, f"{b.case_id} failed {b.gold_typology}: {ev.reason}"

        # Verify planted traps correspond to real anomalies in complaints / patterns
        txn_map = {t.txn_id: t for t in b.transactions}
        for trap in b.planted_traps:
            if trap.trap_type == TrapType.T1_PHANTOM_ROW:
                assert trap.planted_value not in txn_map
            elif trap.trap_type == TrapType.T2_OFF_BY_AMOUNT:
                ledger_txn = txn_map[trap.target_record_id]
                assert str(ledger_txn.amount_cents) != trap.planted_value
            elif trap.trap_type == TrapType.T3_DATE_SHIFT:
                ledger_txn = txn_map[trap.target_record_id]
                assert ledger_txn.timestamp.isoformat() != trap.planted_value
            elif trap.trap_type == TrapType.T4_CONTRADICTING_COMPLAINT:
                assert b.complaints[0].reported_counterparty_id is not None
            elif trap.trap_type == TrapType.T5_PLAUSIBLE_WRONG_TYPOLOGY:
                assert not b.gold_is_fraud
                assert b.gold_typology == Typology.BENIGN

    assert seen_accounts_by_split[SplitName.DEV].isdisjoint(seen_accounts_by_split[SplitName.VAL])
    assert seen_accounts_by_split[SplitName.DEV].isdisjoint(seen_accounts_by_split[SplitName.TEST])
    assert seen_accounts_by_split[SplitName.VAL].isdisjoint(seen_accounts_by_split[SplitName.TEST])
    assert seen_txns_by_split[SplitName.DEV].isdisjoint(seen_txns_by_split[SplitName.TEST])


def test_duckdb_snapshot_and_graph_builder_roundtrip(tmp_path: Path) -> None:
    """Build DuckDB snapshot for subset, validate integrity, and compare NetworkX graphs."""
    bundles, _ = generate_dataset(total_cases=15, master_seed=42)
    snapshot = tmp_path / "test_snapshot.duckdb"
    build_duckdb_snapshot(bundles, snapshot)

    validation = validate_duckdb_snapshot(snapshot)
    assert validation["valid"] is True
    assert validation["counts"]["cases"] == 15
    assert all(v == 0 for v in validation["integrity_errors"].values())

    sample = bundles[0]
    g_mem = build_case_graph(sample)
    g_db = build_case_graph_from_duckdb(snapshot, sample.case_id)

    assert g_mem.number_of_nodes() == g_db.number_of_nodes()
    assert g_mem.number_of_edges() == g_db.number_of_edges()

    cyto = graph_to_cytoscape_json(
        g_db,
        highlight_txn_ids=set(sample.gold_evidence_txn_ids),
        highlight_device_ids=set(sample.gold_evidence_device_ids),
    )
    assert len(cyto["nodes"]) == g_db.number_of_nodes()
    assert len(cyto["edges"]) == g_db.number_of_edges()


@given(cents=st.integers(min_value=-10_000_000, max_value=10_000_000))
@hyp_settings(max_examples=50)
def test_format_cents_exact_decimal_places(cents: int) -> None:
    """Money formatting preserves exact two decimal digits and sign."""
    formatted = format_cents(cents)
    assert "." in formatted
    frac = formatted.split(".")[1]
    assert len(frac) == 2
    assert f"{abs(cents) % 100:02d}" == frac


def test_typology_boundary_sensitivity() -> None:
    """Shifting a single fan-in transaction outside 72h drops fan-in if <5 remain in window."""
    # Case index 1 is always FAN_IN (local_idx=0 -> FRAUD_TYPOLOGIES[0])
    bundle = generate_case(1, master_seed=42)
    assert bundle.gold_typology == Typology.FAN_IN
    ev_orig = evaluate_typology(
        Typology.FAN_IN, bundle.subject_account_id, bundle.transactions, bundle.sessions
    )
    assert ev_orig.satisfied

    # Keep only 4 evidence transactions by shifting the rest by +10 days
    keep = set(bundle.gold_evidence_txn_ids[:4])
    mutated = [
        t.model_copy(update={"timestamp": t.timestamp + timedelta(days=10)})
        if (t.txn_id in bundle.gold_evidence_txn_ids and t.txn_id not in keep)
        else t
        for t in bundle.transactions
    ]
    ev_mutated = evaluate_typology(
        Typology.FAN_IN, bundle.subject_account_id, mutated, bundle.sessions
    )
    assert not ev_mutated.satisfied
