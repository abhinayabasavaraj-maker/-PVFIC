import json
from pathlib import Path

import pytest
import duckdb

from pvfic.claims.schemas import Claim
from pvfic.verify.verifier import verify_claims_batch
from pvfic.verify.contradictions import detect_contradictions
from pvfic.ledger.ledger import ProvenanceLedger, build_case_ledger, validate_chain

# Helper to load a case bundle and its claims
def load_case_and_claims(case_filename: str):
    case_path = Path("d:/PVFIC/data/cases") / case_filename
    data = json.loads(case_path.read_text(encoding="utf-8"))
    claims = [Claim.model_validate(c) for c in data.get("claims", [])]
    return data, claims

@pytest.fixture(scope="module")
def snapshot_path():
    return Path("d:/PVFIC/data/snapshots/pvfic_snapshot.duckdb")

def test_verification_and_ledger(snapshot_path: Path, tmp_path: Path):
    # Load a sample case with claims – pick the first case file alphabetically
    case_files = sorted(Path("d:/PVFIC/data/cases").glob("case_*.json"))
    assert case_files, "No case JSON files found"
    case_path = case_files[0]
    case_data = json.loads(case_path.read_text(encoding="utf-8"))
    claims = [Claim.model_validate(c) for c in case_data.get("claims", [])]
    assert claims, "Case does not contain any claims"

    # Detect contradictions for the case
    contradictions = detect_contradictions(snapshot_path, case_data["case_id"])
    # Run verification batch
    results = verify_claims_batch(claims, snapshot_path, contradictions)
    assert len(results) == len(claims)

    # Build a ledger for this case and write to a temporary file
    ledger = build_case_ledger(case_data["case_id"], results)
    ledger_path = tmp_path / "ledger.jsonl"
    ledger.save(ledger_path)

    # Validate the written ledger – should be valid
    validation = validate_chain(ledger_path)
    assert validation.valid, validation.message

    # Tamper with the ledger: modify the previous_hash of the second entry
    # Load raw lines
    lines = ledger_path.read_text(encoding="utf-8").splitlines()
    if len(lines) > 2:
        entry2 = json.loads(lines[2])
        entry2["previous_hash"] = "0" * 64  # corrupt link
        lines[2] = json.dumps(entry2)
        corrupted_path = tmp_path / "corrupted_ledger.jsonl"
        corrupted_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        corrupted_validation = validate_chain(corrupted_path)
        assert not corrupted_validation.valid
        assert "previous_hash mismatch" in corrupted_validation.message

def test_verifier_has_no_llm_imports():
    verifier_src = Path("d:/PVFIC/backend/pvfic/verify/verifier.py").read_text(encoding="utf-8")
    forbidden_keywords = ["openai", "anthropic", "cohere", "langchain", "llm", "gpt"]
    for kw in forbidden_keywords:
        assert kw not in verifier_src.lower(), f"Forbidden import '{kw}' found in verifier"
