"""Frozen Stage B structured claim and verification verdict schemas.

All six claim classes (LOOKUP, AGGREGATE, MOTIF, TEMPORAL, LINK, INFER) and
four deterministic verdicts (VERIFIED, REFUTED, UNSUPPORTED, DISPUTED) are
defined with strict Pydantic v2 validation (``extra='forbid'``, ``frozen=True``).
"""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Annotated, Any, Literal, Optional, Union

from pydantic import BaseModel, ConfigDict, Field, model_validator

from pvfic.bench.schemas import Typology
# Imported lazily inside claims_from_graph_candidates to avoid heavy dependencies


CLAIM_SCHEMA_VERSION = "1.0.0"


class ClaimType(str, Enum):
    """Six structured claim types supported by PVFIC."""

    LOOKUP = "LOOKUP"
    AGGREGATE = "AGGREGATE"
    MOTIF = "MOTIF"
    TEMPORAL = "TEMPORAL"
    LINK = "LINK"
    INFER = "INFER"


class Verdict(str, Enum):
    """Four deterministic verification verdicts (Section 3 Stage C)."""

    VERIFIED = "VERIFIED"
    REFUTED = "REFUTED"
    UNSUPPORTED = "UNSUPPORTED"
    DISPUTED = "DISPUTED"


class EvidenceReference(BaseModel):
    """Pointer to a concrete database row or evidence API call."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    source_table: Literal[
        "transactions",
        "accounts",
        "devices",
        "sessions",
        "kyc",
        "complaints",
    ]
    row_id: str = Field(min_length=1)
    evidence_call_id: Optional[str] = None


class LookupParams(BaseModel):
    """Parameters for a LOOKUP claim verifying an exact record field."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: Literal["LOOKUP"] = "LOOKUP"
    table: Literal["transactions", "accounts", "devices", "sessions", "kyc", "complaints"]
    record_id: str = Field(min_length=1)
    field: str = Field(min_length=1)
    expected_value: Union[int, float, str, bool, None]


class AggregateParams(BaseModel):
    """Parameters for an AGGREGATE claim verifying sums, counts, or averages."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: Literal["AGGREGATE"] = "AGGREGATE"
    account_id: str = Field(min_length=1)
    direction: Literal["incoming", "outgoing", "both"] = "both"
    metric: Literal[
        "sum_amount_cents",
        "count_txns",
        "distinct_counterparties",
        "avg_amount_cents",
        "max_amount_cents",
    ]
    window_start: Optional[datetime] = None
    window_end: Optional[datetime] = None
    expected_value: int


class MotifParams(BaseModel):
    """Parameters for a MOTIF claim verifying formal graph fraud typologies."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: Literal["MOTIF"] = "MOTIF"
    subject_account_id: str = Field(min_length=1)
    typology: Typology
    candidate_txn_ids: list[str] = Field(default_factory=list)
    candidate_device_ids: list[str] = Field(default_factory=list)


class TemporalParams(BaseModel):
    """Parameters for a TEMPORAL claim verifying exact date/time relationships."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: Literal["TEMPORAL"] = "TEMPORAL"
    relation: Literal[
        "txn_before",
        "txn_after",
        "within_window_hours",
        "burst_count_in_window",
        "account_opened_before_txn",
        "exact_date_utc",
    ]
    primary_txn_id: str = Field(min_length=1)
    secondary_txn_id: Optional[str] = None
    account_id: Optional[str] = None
    max_hours: Optional[float] = Field(default=None, ge=0.0)
    window_hours: Optional[float] = Field(default=None, gt=0.0)
    min_count: Optional[int] = Field(default=None, ge=1)
    expected_date: Optional[str] = None
    expected_bool: bool = True


class LinkParams(BaseModel):
    """Parameters for a LINK claim verifying entity/account/device relationships."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: Literal["LINK"] = "LINK"
    link_kind: Literal["transfer", "shared_device", "device_session", "kyc_ownership"]
    src_account_id: str = Field(min_length=1)
    dst_account_id: Optional[str] = None
    device_id: Optional[str] = None
    txn_id: Optional[str] = None
    expected_amount_cents: Optional[int] = Field(default=None, gt=0)
    expected_exists: bool = True


class InferParams(BaseModel):
    """Parameters for an INFER claim derived strictly from verified supporting claims."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: Literal["INFER"] = "INFER"
    subject_account_id: str = Field(min_length=1)
    typology: Typology
    conclusion: str = Field(min_length=1)
    required_min_verified_claims: int = Field(default=2, ge=1)
    require_no_disputes: bool = True
    min_total_cents: Optional[int] = Field(default=None, ge=0)


ClaimParams = Annotated[
    Union[
        LookupParams,
        AggregateParams,
        MotifParams,
        TemporalParams,
        LinkParams,
        InferParams,
    ],
    Field(discriminator="kind"),
]


class Claim(BaseModel):
    """Frozen structured claim emitted by an investigation agent or Graph Evidence Bridge."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    claim_id: str = Field(min_length=1)
    case_id: str = Field(min_length=1)
    claim_type: ClaimType
    subject: str = Field(min_length=1)
    predicate: str = Field(min_length=1)
    expected_value: Any
    source_agent: str = Field(min_length=1)
    supporting_claim_ids: list[str] = Field(default_factory=list)
    evidence_refs: list[EvidenceReference] = Field(default_factory=list)
    evidence_call_ids: list[str] = Field(default_factory=list)
    params: ClaimParams
    verdict: Optional[Verdict] = None
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    schema_version: str = CLAIM_SCHEMA_VERSION

    @model_validator(mode="after")
    def _validate_params_match_claim_type(self) -> "Claim":
        if self.params.kind != self.claim_type.value:
            raise ValueError(
                f"params.kind ({self.params.kind}) must match claim_type ({self.claim_type.value})."
            )
        if self.claim_type == ClaimType.INFER and not self.supporting_claim_ids:
            raise ValueError("INFER claims must declare non-empty supporting_claim_ids.")
        return self


class ContradictionRecord(BaseModel):
    """Explicit cross-source conflict detected by the Contradiction Engine."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    contradiction_id: str
    case_id: str
    conflict_type: Literal[
        "phantom_transaction",
        "amount_mismatch",
        "date_mismatch",
        "counterparty_mismatch",
        "device_mismatch",
        "kyc_risk_conflict",
    ]
    severity: Literal["high", "medium"]
    source_a_table: str
    source_a_id: str
    source_a_value: str
    source_b_table: str
    source_b_id: str
    source_b_value: str
    affected_txn_ids: list[str] = Field(default_factory=list)
    affected_account_ids: list[str] = Field(default_factory=list)
    affected_device_ids: list[str] = Field(default_factory=list)
    description: str


class VerificationResult(BaseModel):
    """Deterministic Stage C verdict record with full hash provenance."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    claim_id: str
    case_id: str
    claim_type: ClaimType
    expected_result: Any
    observed_result: Any
    verdict: Verdict
    evidence_row_ids: list[str] = Field(default_factory=list)
    contradiction_ids: list[str] = Field(default_factory=list)
    query_hash: str
    result_hash: str
    verifier_version: str
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    explanation: str


def claims_from_graph_candidates(candidates: list[GraphClaimCandidate]) -> list[Claim]:
    """Convert Phase 3 unverified GraphClaimCandidate objects into frozen Stage B Claims."""
    claims: list[Claim] = []
    for cand in candidates:
        claim_id = cand.candidate_id.replace("CAND-", "CLM-", 1)
        refs: list[EvidenceReference] = [
            EvidenceReference(source_table="transactions", row_id=tid)
            for tid in cand.evidence_txn_ids
        ] + [
            EvidenceReference(source_table="devices", row_id=did)
            for did in cand.evidence_device_ids
        ]

        if cand.claim_type == "LINK":
            if cand.predicate == "shares_device_with" and cand.evidence_device_ids:
                other_accts = [a for a in cand.evidence_account_ids if a != cand.subject]
                params: ClaimParams = LinkParams(
                    link_kind="shared_device",
                    src_account_id=cand.subject,
                    dst_account_id=other_accts[0] if other_accts else None,
                    device_id=cand.evidence_device_ids[0],
                    expected_exists=True,
                )
            else:
                parts = cand.expected_value.split(":")
                dst_id = parts[0] if parts else (
                    cand.evidence_account_ids[-1] if len(cand.evidence_account_ids) > 1 else cand.subject
                )
                amt_cents = int(parts[1]) if len(parts) > 1 and parts[1].isdigit() else None
                params = LinkParams(
                    link_kind="transfer",
                    src_account_id=cand.subject,
                    dst_account_id=dst_id,
                    txn_id=cand.evidence_txn_ids[0] if cand.evidence_txn_ids else None,
                    expected_amount_cents=amt_cents,
                    expected_exists=True,
                )
            claims.append(
                Claim(
                    claim_id=claim_id,
                    case_id=cand.case_id,
                    claim_type=ClaimType.LINK,
                    subject=cand.subject,
                    predicate=cand.predicate,
                    expected_value=cand.expected_value,
                    source_agent=cand.source_agent,
                    evidence_refs=refs,
                    params=params,
                )
            )
        else:
            try:
                typ = Typology(cand.expected_value)
            except ValueError:
                try:
                    typ = Typology(cand.predicted_typology)
                except ValueError:
                    typ = Typology.BENIGN
            claims.append(
                Claim(
                    claim_id=claim_id,
                    case_id=cand.case_id,
                    claim_type=ClaimType.MOTIF,
                    subject=cand.subject,
                    predicate=cand.predicate,
                    expected_value=typ.value,
                    source_agent=cand.source_agent,
                    evidence_refs=refs,
                    params=MotifParams(
                        subject_account_id=cand.subject,
                        typology=typ,
                        candidate_txn_ids=list(cand.evidence_txn_ids),
                        candidate_device_ids=list(cand.evidence_device_ids),
                    ),
                )
            )
    return claims
