"""Frozen case-bundle and dataset manifest schemas for PVFIC Stage A / Benchmark.

All monetary values are represented as exact integer cents (``amount_cents``) to
guarantee deterministic, floating-point-free arithmetic across data generation,
DuckDB storage, and verification.
"""

from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field


CASE_BUNDLE_SCHEMA_VERSION = "1.0.0"


class Typology(str, Enum):
    """Formal fraud typology classifications supported by PVFIC."""

    FAN_IN = "fan_in"
    FAN_OUT = "fan_out"
    SMURFING = "smurfing"
    RAPID_MOVEMENT = "rapid_movement"
    SHARED_DEVICE = "shared_device"
    BENIGN = "benign"


class TrapType(str, Enum):
    """Five benchmark trap families designed to test verification fidelity."""

    T1_PHANTOM_ROW = "T1_phantom_row"
    T2_OFF_BY_AMOUNT = "T2_off_by_amount"
    T3_DATE_SHIFT = "T3_date_shift"
    T4_CONTRADICTING_COMPLAINT = "T4_contradicting_complaint"
    T5_PLAUSIBLE_WRONG_TYPOLOGY = "T5_plausible_wrong_typology"


class SplitName(str, Enum):
    """Disjoint benchmark dataset splits."""

    DEV = "dev"
    VAL = "val"
    TEST = "test"


class AccountRecord(BaseModel):
    """Synthetic bank account record."""

    model_config = ConfigDict(frozen=True)

    account_id: str
    case_id: str
    holder_name: str
    account_type: Literal["checking", "savings", "business", "mule"]
    opened_at: datetime
    country: str = "US"
    risk_tier: Literal["low", "medium", "high"]
    declared_income_cents: int = Field(ge=0)
    is_subject: bool = False
    kyc_id: str


class DeviceRecord(BaseModel):
    """Synthetic device fingerprint record."""

    model_config = ConfigDict(frozen=True)

    device_id: str
    case_id: str
    device_type: Literal["mobile_ios", "mobile_android", "desktop_web", "api_client"]
    fingerprint_hash: str
    os_version: str
    first_seen_at: datetime


class SessionRecord(BaseModel):
    """Synthetic authentication / activity session linking an account and device."""

    model_config = ConfigDict(frozen=True)

    session_id: str
    case_id: str
    account_id: str
    device_id: str
    ip_prefix: str
    started_at: datetime
    ended_at: datetime
    geo_region: str


class KYCRecord(BaseModel):
    """Synthetic Know-Your-Customer verification record."""

    model_config = ConfigDict(frozen=True)

    kyc_id: str
    case_id: str
    account_id: str
    verification_status: Literal["verified", "pending", "expired", "flagged"]
    id_document_type: Literal["passport", "drivers_license", "national_id", "ein_filing"]
    address_region: str
    occupation_category: str
    verified_at: datetime
    risk_flags: list[str] = Field(default_factory=list)


class TransactionRecord(BaseModel):
    """Synthetic financial transaction record.

    Note: ``is_suspicious`` is ground truth used exclusively for ML training
    and benchmark evaluation; the Evidence API strips it from agent views.
    """

    model_config = ConfigDict(frozen=True)

    txn_id: str
    case_id: str
    src_account_id: str
    dst_account_id: str
    amount_cents: int = Field(gt=0)
    currency: str = "USD"
    timestamp: datetime
    channel: Literal["ach", "wire", "p2p", "card", "internal"]
    device_id: Optional[str] = None
    memo: str = ""
    is_suspicious: bool = False


class ComplaintRecord(BaseModel):
    """Synthetic complaint, SAR intake, or counterparty alert note.

    Complaints may intentionally contain benchmark traps (T1-T4) that conflict
    with the authoritative transaction ledger.
    """

    model_config = ConfigDict(frozen=True)

    complaint_id: str
    case_id: str
    account_id: str
    filed_at: datetime
    claimant_type: Literal["customer", "counterparty_bank", "internal_alert"]
    reported_txn_id: Optional[str] = None
    reported_amount_cents: Optional[int] = None
    reported_date: Optional[datetime] = None
    reported_counterparty_id: Optional[str] = None
    reported_device_id: Optional[str] = None
    narrative: str
    source_reliability: Literal["primary", "secondary"] = "secondary"


class TrapRecord(BaseModel):
    """Metadata describing a benchmark trap planted in a case."""

    model_config = ConfigDict(frozen=True)

    trap_id: str
    trap_type: TrapType
    target_record_id: str
    target_field: str
    planted_value: str
    truth_value: str
    description: str


class CaseBundle(BaseModel):
    """Complete self-contained investigation case bundle."""

    model_config = ConfigDict(frozen=True)

    schema_version: str = CASE_BUNDLE_SCHEMA_VERSION
    case_id: str
    split: SplitName
    generator_seed: int
    case_date: str
    subject_account_id: str
    gold_is_fraud: bool
    gold_typology: Typology
    gold_evidence_txn_ids: list[str]
    gold_evidence_device_ids: list[str] = Field(default_factory=list)
    planted_traps: list[TrapRecord] = Field(default_factory=list)
    accounts: list[AccountRecord]
    devices: list[DeviceRecord]
    sessions: list[SessionRecord]
    kyc_records: list[KYCRecord]
    transactions: list[TransactionRecord]
    complaints: list[ComplaintRecord]


class CaseManifestEntry(BaseModel):
    """Summary index entry for a generated case in the dataset manifest."""

    model_config = ConfigDict(frozen=True)

    case_id: str
    split: SplitName
    generator_seed: int
    case_date: str
    subject_account_id: str
    gold_is_fraud: bool
    gold_typology: Typology
    num_accounts: int
    num_transactions: int
    num_devices: int
    num_complaints: int
    trap_types: list[TrapType] = Field(default_factory=list)
    gold_evidence_txn_ids: list[str]


class DatasetManifest(BaseModel):
    """Top-level manifest for reproducible benchmark datasets."""

    model_config = ConfigDict(frozen=True)

    schema_version: str = CASE_BUNDLE_SCHEMA_VERSION
    master_seed: int
    total_cases: int
    split_counts: dict[str, int]
    typology_counts: dict[str, int]
    trap_counts: dict[str, int]
    cases: list[CaseManifestEntry]


def format_cents(amount_cents: int) -> str:
    """Format exact integer cents as USD string (e.g. 125050 -> '$1,250.50')."""
    sign = "-" if amount_cents < 0 else ""
    abs_cents = abs(amount_cents)
    dollars = abs_cents // 100
    cents = abs_cents % 100
    return f"{sign}${dollars:,}.{cents:02d}"
