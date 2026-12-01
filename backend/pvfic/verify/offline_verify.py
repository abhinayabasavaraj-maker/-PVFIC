"""Offline re‑verification utility for PVFIC Phase 4.

The tool loads a case bundle JSON, the DuckDB snapshot used during the
original run, recomputes all deterministic claim verifications, optionally
writes a new provenance ledger and validates any existing ledger.

Usage (as a module)::

    python -m pvfic.verify.offline_verify case_001.json \
        --snapshot data/snapshots/pvfic_snapshot.duckdb \
        [--ledger provenance.jsonl]

The script is deliberately self‑contained and does not import any LLM client
or perform network I/O, satisfying the strict verification‑only requirement.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from pvfic.claims.schemas import Claim
from pvfic.verify.verifier import verify_claims_batch
from pvfic.verify.contradictions import detect_contradictions
from pvfic.ledger.ledger import ProvenanceLedger, build_case_ledger, validate_chain

def load_claims_from_case(case_path: Path) -> list[Claim]:
    """Extract a list of ``Claim`` objects from a case JSON file.

    The JSON is expected to contain a top‑level ``"claims"`` array where each
    element conforms to the frozen ``Claim`` schema.  If the field is missing,
    an empty list is returned – the caller can decide whether that is an
    error.
    """
    data = json.loads(case_path.read_text(encoding="utf-8"))
    raw_claims = data.get("claims", [])
    return [Claim.model_validate(rc) for rc in raw_claims]

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Offline re‑verify a PVFIC case and optionally rebuild its provenance ledger."
    )
    parser.add_argument("case_json", type=Path, help="Path to the case bundle JSON (must contain a 'claims' list).")
    parser.add_argument("--snapshot", required=True, type=Path, help="Path to the DuckDB snapshot containing all cases.")
    parser.add_argument("--ledger", type=Path, help="Path to an existing ledger file to validate or extend.")
    parser.add_argument("--output-ledger", type=Path, help="Write a freshly built ledger for this case to the given file.")
    args = parser.parse_args()

    # Load claims
    claims = load_claims_from_case(args.case_json)
    if not claims:
        print("No claims found in the case JSON. Nothing to verify.", file=sys.stderr)
        sys.exit(1)

    # Detect contradictions for the case ID (assumed present in the case JSON)
    case_data = json.loads(args.case_json.read_text(encoding="utf-8"))
    case_id = case_data.get("case_id")
    if not case_id:
        print("Case JSON missing 'case_id' field.", file=sys.stderr)
        sys.exit(1)

    contradictions = detect_contradictions(args.snapshot, case_id)

    # Verify all claims (batch handles INFER dependencies)
    results = verify_claims_batch(claims, args.snapshot, contradictions)
    print(f"Verified {len(results)} claims for case {case_id}.")

    # Build a ledger for this case from the verification results
    case_ledger = build_case_ledger(case_id, results)

    # If the user supplied an existing ledger, validate it and optionally compare
    if args.ledger:
        validation = validate_chain(args.ledger)
        if not validation.valid:
            print(f"Existing ledger validation FAILED: {validation.message}", file=sys.stderr)
            sys.exit(1)
        else:
            print(f"Existing ledger is valid: {validation.message}")

    # Write out a new ledger if requested
    if args.output_ledger:
        case_ledger.save(args.output_ledger)
        print(f"Wrote case ledger with {case_ledger.length} entries to {args.output_ledger}")

if __name__ == "__main__":
    main()
