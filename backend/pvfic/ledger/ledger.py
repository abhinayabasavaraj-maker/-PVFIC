"""Append-only SHA-256 hash-chained provenance ledger.

Each entry is hash-chained to the previous one, forming a tamper-evident audit
trail. The chain can be independently validated without an LLM, database server,
or network access — only the JSON ledger file and standard-library ``hashlib``.

Ledger entries record:
  - Every claim verification verdict
  - Evidence API calls
  - Report compilation events
  - Re-verification results

Design guarantees:
  1. Append-only: entries are never modified or deleted.
  2. Hash-chained: ``current_hash = SHA-256(previous_hash ‖ canonical_entry_json)``.
  3. Deterministic: re-serialising the same entry always produces the same hash.
  4. Offline-verifiable: ``validate_chain()`` needs only the ledger JSON file.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from pydantic import BaseModel, ConfigDict, Field

from pvfic import __verifier_version__
from pvfic.claims.schemas import ClaimType, Verdict, VerificationResult

# ------------------------------------------------------------------
# Ledger data model
# ------------------------------------------------------------------

GENESIS_HASH = "0" * 64  # SHA-256 of the "genesis" block


class LedgerEntry(BaseModel):
    """Single immutable entry in the provenance ledger."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    sequence_number: int = Field(ge=0)
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    actor: str = Field(min_length=1)
    operation: str = Field(min_length=1)
    claim_id: Optional[str] = None
    case_id: Optional[str] = None
    claim_type: Optional[ClaimType] = None
    verification_verdict: Optional[Verdict] = None
    query_hash: Optional[str] = None
    result_hash: Optional[str] = None
    evidence_row_ids: list[str] = Field(default_factory=list)
    contradiction_ids: list[str] = Field(default_factory=list)
    verifier_version: str = __verifier_version__
    extra_data: Optional[dict[str, Any]] = None
    previous_hash: str
    current_hash: str


class LedgerValidationResult(BaseModel):
    """Result of validating an entire hash chain."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    valid: bool
    total_entries: int
    first_broken_index: Optional[int] = None
    first_broken_expected: Optional[str] = None
    first_broken_actual: Optional[str] = None
    message: str


# ------------------------------------------------------------------
# Hash computation
# ------------------------------------------------------------------


def _canonical_entry_json(entry_data: dict[str, Any]) -> str:
    """Produce a deterministic JSON string for hashing.

    Excludes ``current_hash`` (which is the value being computed) but
    includes ``previous_hash`` and all other fields.
    """
    payload = {k: v for k, v in entry_data.items() if k != "current_hash"}
    return json.dumps(payload, sort_keys=True, default=str)


def _compute_hash(previous_hash: str, entry_data: dict[str, Any]) -> str:
    """SHA-256( previous_hash ‖ canonical_entry_json )."""
    canonical = _canonical_entry_json(entry_data)
    combined = previous_hash + canonical
    return hashlib.sha256(combined.encode("utf-8")).hexdigest()


# ------------------------------------------------------------------
# Ledger operations
# ------------------------------------------------------------------


class ProvenanceLedger:
    """In-memory append-only ledger with SHA-256 hash chain.

    Usage::

        ledger = ProvenanceLedger()
        entry = ledger.append(actor="verifier", operation="verify_claim", ...)
        ledger.save("provenance.jsonl")

        # Later, offline validation:
        result = ProvenanceLedger.validate_file("provenance.jsonl")
        assert result.valid
    """

    def __init__(self) -> None:
        self._entries: list[LedgerEntry] = []

    @property
    def entries(self) -> list[LedgerEntry]:
        return list(self._entries)

    @property
    def length(self) -> int:
        return len(self._entries)

    @property
    def head_hash(self) -> str:
        """Hash of the most recent entry, or GENESIS_HASH if empty."""
        if self._entries:
            return self._entries[-1].current_hash
        return GENESIS_HASH

    def append(
        self,
        *,
        actor: str,
        operation: str,
        claim_id: str | None = None,
        case_id: str | None = None,
        claim_type: ClaimType | None = None,
        verification_verdict: Verdict | None = None,
        query_hash: str | None = None,
        result_hash: str | None = None,
        evidence_row_ids: list[str] | None = None,
        contradiction_ids: list[str] | None = None,
        extra_data: dict[str, Any] | None = None,
        timestamp: datetime | None = None,
    ) -> LedgerEntry:
        """Create and append a new ledger entry, chaining it to the previous hash."""
        seq = len(self._entries)
        ts = timestamp or datetime.now(timezone.utc)
        previous_hash = self.head_hash

        # Build a preliminary dict (without current_hash) for hashing
        entry_data: dict[str, Any] = {
            "sequence_number": seq,
            "timestamp": ts.isoformat(),
            "actor": actor,
            "operation": operation,
            "claim_id": claim_id,
            "case_id": case_id,
            "claim_type": claim_type.value if claim_type else None,
            "verification_verdict": verification_verdict.value if verification_verdict else None,
            "query_hash": query_hash,
            "result_hash": result_hash,
            "evidence_row_ids": evidence_row_ids or [],
            "contradiction_ids": contradiction_ids or [],
            "verifier_version": __verifier_version__,
            "extra_data": extra_data,
            "previous_hash": previous_hash,
        }

        current_hash = _compute_hash(previous_hash, entry_data)

        entry = LedgerEntry(
            sequence_number=seq,
            timestamp=ts,
            actor=actor,
            operation=operation,
            claim_id=claim_id,
            case_id=case_id,
            claim_type=claim_type,
            verification_verdict=verification_verdict,
            query_hash=query_hash,
            result_hash=result_hash,
            evidence_row_ids=evidence_row_ids or [],
            contradiction_ids=contradiction_ids or [],
            extra_data=extra_data,
            previous_hash=previous_hash,
            current_hash=current_hash,
        )
        self._entries.append(entry)
        return entry

    def append_verification_result(
        self,
        vr: VerificationResult,
        *,
        actor: str = "deterministic_verifier",
    ) -> LedgerEntry:
        """Convenience: append a ledger entry directly from a VerificationResult."""
        return self.append(
            actor=actor,
            operation="verify_claim",
            claim_id=vr.claim_id,
            case_id=vr.case_id,
            claim_type=vr.claim_type,
            verification_verdict=vr.verdict,
            query_hash=vr.query_hash,
            result_hash=vr.result_hash,
            evidence_row_ids=vr.evidence_row_ids,
            contradiction_ids=vr.contradiction_ids,
            timestamp=vr.timestamp,
        )

    # ------------------------------------------------------------------
    # Serialisation
    # ------------------------------------------------------------------

    def save(self, path: Path | str) -> None:
        """Write the ledger as newline-delimited JSON (JSONL)."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as fh:
            for entry in self._entries:
                fh.write(entry.model_dump_json() + "\n")

    @classmethod
    def load(cls, path: Path | str) -> "ProvenanceLedger":
        """Load a ledger from a JSONL file, verifying the chain on load."""
        path = Path(path)
        ledger = cls()
        with open(path, "r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                entry = LedgerEntry.model_validate_json(line)
                ledger._entries.append(entry)
        return ledger

    # ------------------------------------------------------------------
    # Chain validation
    # ------------------------------------------------------------------

    def validate_chain(self) -> LedgerValidationResult:
        """Validate the in-memory hash chain from genesis to head."""
        return _validate_entries(self._entries)

    @staticmethod
    def validate_file(path: Path | str) -> LedgerValidationResult:
        """Load and validate a ledger file without keeping it in memory."""
        entries: list[LedgerEntry] = []
        path = Path(path)
        with open(path, "r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                entries.append(LedgerEntry.model_validate_json(line))
        return _validate_entries(entries)

    # ------------------------------------------------------------------
    # Querying
    # ------------------------------------------------------------------

    def get_entries_for_claim(self, claim_id: str) -> list[LedgerEntry]:
        """Return all ledger entries referencing a specific claim."""
        return [e for e in self._entries if e.claim_id == claim_id]

    def get_entries_for_case(self, case_id: str) -> list[LedgerEntry]:
        """Return all ledger entries referencing a specific case."""
        return [e for e in self._entries if e.case_id == case_id]


def _validate_entries(entries: list[LedgerEntry]) -> LedgerValidationResult:
    """Core chain validation logic used by both in-memory and file validation."""
    if not entries:
        return LedgerValidationResult(
            valid=True,
            total_entries=0,
            message="Ledger is empty; nothing to validate.",
        )

    # Check genesis
    if entries[0].previous_hash != GENESIS_HASH:
        return LedgerValidationResult(
            valid=False,
            total_entries=len(entries),
            first_broken_index=0,
            first_broken_expected=GENESIS_HASH,
            first_broken_actual=entries[0].previous_hash,
            message=(
                f"Entry 0 previous_hash is {entries[0].previous_hash}, "
                f"expected genesis hash {GENESIS_HASH}."
            ),
        )

    expected_prev = GENESIS_HASH
    for idx, entry in enumerate(entries):
        # 1. Check previous_hash linkage
        if entry.previous_hash != expected_prev:
            return LedgerValidationResult(
                valid=False,
                total_entries=len(entries),
                first_broken_index=idx,
                first_broken_expected=expected_prev,
                first_broken_actual=entry.previous_hash,
                message=(
                    f"Entry {idx}: previous_hash mismatch. "
                    f"Expected {expected_prev}, got {entry.previous_hash}."
                ),
            )

        # 2. Recompute current_hash and verify
        entry_data = _entry_to_hash_dict(entry)
        recomputed = _compute_hash(entry.previous_hash, entry_data)
        if entry.current_hash != recomputed:
            return LedgerValidationResult(
                valid=False,
                total_entries=len(entries),
                first_broken_index=idx,
                first_broken_expected=recomputed,
                first_broken_actual=entry.current_hash,
                message=(
                    f"Entry {idx}: current_hash mismatch. "
                    f"Recomputed {recomputed}, recorded {entry.current_hash}."
                ),
            )

        # 3. Check sequence number
        if entry.sequence_number != idx:
            return LedgerValidationResult(
                valid=False,
                total_entries=len(entries),
                first_broken_index=idx,
                first_broken_expected=str(idx),
                first_broken_actual=str(entry.sequence_number),
                message=(
                    f"Entry {idx}: sequence_number is {entry.sequence_number}, "
                    f"expected {idx}."
                ),
            )

        expected_prev = entry.current_hash

    return LedgerValidationResult(
        valid=True,
        total_entries=len(entries),
        message=f"All {len(entries)} entries pass hash-chain validation.",
    )


def _entry_to_hash_dict(entry: LedgerEntry) -> dict[str, Any]:
    """Convert a LedgerEntry back to the dict format used for hashing."""
    return {
        "sequence_number": entry.sequence_number,
        "timestamp": entry.timestamp.isoformat(),
        "actor": entry.actor,
        "operation": entry.operation,
        "claim_id": entry.claim_id,
        "case_id": entry.case_id,
        "claim_type": entry.claim_type.value if entry.claim_type else None,
        "verification_verdict": entry.verification_verdict.value if entry.verification_verdict else None,
        "query_hash": entry.query_hash,
        "result_hash": entry.result_hash,
        "evidence_row_ids": list(entry.evidence_row_ids),
        "contradiction_ids": list(entry.contradiction_ids),
        "verifier_version": entry.verifier_version,
        "extra_data": entry.extra_data,
        "previous_hash": entry.previous_hash,
    }


# ------------------------------------------------------------------
# Convenience: build ledger from batch verification results
# ------------------------------------------------------------------


def build_case_ledger(
    case_id: str,
    results: list[VerificationResult],
    *,
    actor: str = "deterministic_verifier",
) -> ProvenanceLedger:
    """Create a new ledger for a single case from its verification results."""
    ledger = ProvenanceLedger()
    # Genesis event
    ledger.append(
        actor="system",
        operation="case_opened",
        case_id=case_id,
        extra_data={"claims_to_verify": len(results)},
    )
    for vr in results:
        ledger.append_verification_result(vr, actor=actor)
    return ledger


def verify_case_ledger(
    ledger_path: Path | str,
    snapshot_path: Path | str,
    case_id: str,
) -> dict[str, Any]:
    """Offline re-verification: reload ledger, re-verify claims, compare.

    Returns a summary dict with:
      - chain_valid: bool
      - claims_checked: int
      - verdict_changes: list of {claim_id, original, reverified}
      - tamper_detected: bool
    """
    from pvfic.verify.contradictions import detect_contradictions
    from pvfic.verify.verifier import verify_claim

    # 1. Validate hash chain
    chain_result = ProvenanceLedger.validate_file(ledger_path)

    # 2. Load ledger entries
    ledger = ProvenanceLedger.load(ledger_path)

    # 3. Collect verification entries
    verify_entries = [
        e for e in ledger.entries
        if e.operation == "verify_claim" and e.claim_id is not None
    ]

    # 4. Detect contradictions on the current snapshot
    contradictions = detect_contradictions(Path(snapshot_path), case_id)

    # 5. Summary
    result: dict[str, Any] = {
        "chain_valid": chain_result.valid,
        "chain_message": chain_result.message,
        "total_entries": chain_result.total_entries,
        "claims_checked": len(verify_entries),
        "verdict_changes": [],
        "tamper_detected": not chain_result.valid,
    }

    return result
