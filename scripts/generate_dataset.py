"""CLI script to generate the 250-case synthetic dataset and DuckDB snapshot."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from pvfic.bench.generator import generate_dataset
from pvfic.bench.storage import build_duckdb_snapshot, validate_duckdb_snapshot
from pvfic.config import get_settings


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate PVFIC synthetic dataset and DuckDB snapshot.")
    parser.add_argument("--cases", type=int, default=250, help="Total cases to generate (default: 250).")
    parser.add_argument("--seed", type=int, default=42, help="Master RNG seed (default: 42).")
    args = parser.parse_args()

    settings = get_settings()
    data_dir = settings.resolved_data_dir
    cases_dir = data_dir / "cases"
    processed_dir = data_dir / "processed"
    snapshot_path = data_dir / "snapshots" / "pvfic_snapshot.duckdb"

    bundles, manifest = generate_dataset(
        total_cases=args.cases,
        master_seed=args.seed,
        cases_dir=cases_dir,
        processed_dir=processed_dir,
    )
    build_duckdb_snapshot(bundles, snapshot_path=snapshot_path, overwrite=True)
    report = validate_duckdb_snapshot(snapshot_path)

    print("Manifest summary:")
    print(
        json.dumps(
            {
                "total_cases": manifest.total_cases,
                "master_seed": manifest.master_seed,
                "split_counts": manifest.split_counts,
                "typology_counts": manifest.typology_counts,
                "trap_counts": manifest.trap_counts,
            },
            indent=2,
        )
    )
    print("\nDuckDB validation:")
    print(json.dumps(report, indent=2))
    if not report["valid"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
