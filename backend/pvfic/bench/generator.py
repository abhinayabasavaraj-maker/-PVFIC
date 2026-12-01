"""Deterministic synthetic financial investigation dataset generator.

Generates 250 self-contained investigation cases across disjoint splits:
  - 50 dev   (case_0001 .. case_0050)
  - 50 val   (case_0051 .. case_0100)
  - 150 test (case_0101 .. case_0250)

Includes all five formal fraud typologies plus benign/near-miss cases and
all five benchmark trap families (T1-T5). Never uses real personal banking data.
"""

from __future__ import annotations

import hashlib
import json
import random
from datetime import datetime, timedelta, timezone
from pathlib import Path

from pvfic.bench.schemas import (
    AccountRecord,
    CaseBundle,
    CaseManifestEntry,
    ComplaintRecord,
    DatasetManifest,
    DeviceRecord,
    KYCRecord,
    SessionRecord,
    SplitName,
    TransactionRecord,
    TrapRecord,
    TrapType,
    Typology,
    format_cents,
)
from pvfic.bench.typologies import DEFAULT_TYPOLOGY_THRESHOLDS, evaluate_typology

FRAUD_TYPOLOGIES: tuple[Typology, ...] = (
    Typology.FAN_IN,
    Typology.FAN_OUT,
    Typology.SMURFING,
    Typology.RAPID_MOVEMENT,
    Typology.SHARED_DEVICE,
)

SPLIT_PREFIX = {
    SplitName.DEV: "D",
    SplitName.VAL: "V",
    SplitName.TEST: "T",
}

SPLIT_BASE_DATE = {
    SplitName.DEV: datetime(2025, 1, 5, 9, 0, tzinfo=timezone.utc),
    SplitName.VAL: datetime(2025, 4, 5, 9, 0, tzinfo=timezone.utc),
    SplitName.TEST: datetime(2025, 7, 5, 9, 0, tzinfo=timezone.utc),
}

REGIONS = ("US-NE", "US-SE", "US-MW", "US-SW", "US-W")
OCCUPATIONS = ("retail_trade", "logistics", "consulting", "hospitality", "software_services", "freelance")
CHANNELS = ("ach", "wire", "p2p", "card", "internal")
DEVICE_TYPES = ("mobile_ios", "mobile_android", "desktop_web", "api_client")
OS_VERSIONS = ("iOS 17.5", "Android 14", "Windows 11", "macOS 14.6", "Linux x86_64")


def _derive_case_seed(master_seed: int, split: SplitName, case_index: int) -> int:
    """Derive a collision-resistant deterministic 32-bit seed per case."""
    payload = f"{master_seed}:{split.value}:{case_index}".encode("utf-8")
    digest = hashlib.sha256(payload).hexdigest()
    return int(digest[:8], 16)


def _split_for_index(case_index: int) -> SplitName:
    """Map 1-based case index (1..250) to disjoint split."""
    if case_index <= 50:
        return SplitName.DEV
    if case_index <= 100:
        return SplitName.VAL
    return SplitName.TEST


def _plan_case_spec(case_index: int, rng: random.Random) -> tuple[Typology, bool, TrapType | None]:
    """Deterministically assign (gold_typology, gold_is_fraud, planted_trap) per case.

    Across each 50-case block:
      - ~60% fraud cases balanced across all 5 fraud typologies
      - ~40% benign cases (including T5 plausible-wrong-typology traps)
      - Traps T1-T4 distributed across fraud and benign cases; T5 on benign cases.
    """
    local_idx = (case_index - 1) % 50
    if local_idx < 30:
        typology = FRAUD_TYPOLOGIES[local_idx % len(FRAUD_TYPOLOGIES)]
        is_fraud = True
        trap_cycle: list[TrapType | None] = [
            None,
            TrapType.T1_PHANTOM_ROW,
            TrapType.T2_OFF_BY_AMOUNT,
            TrapType.T3_DATE_SHIFT,
            TrapType.T4_CONTRADICTING_COMPLAINT,
            None,
        ]
        trap = trap_cycle[local_idx % len(trap_cycle)]
        return typology, is_fraud, trap

    # Benign cases (20 per 50): 10 with T5 near-miss traps, 10 pure benign/T1-T4
    benign_idx = local_idx - 30
    if benign_idx < 10:
        return Typology.BENIGN, False, TrapType.T5_PLAUSIBLE_WRONG_TYPOLOGY
    other_traps: list[TrapType | None] = [
        None,
        TrapType.T1_PHANTOM_ROW,
        TrapType.T2_OFF_BY_AMOUNT,
        TrapType.T4_CONTRADICTING_COMPLAINT,
        None,
    ]
    return Typology.BENIGN, False, other_traps[benign_idx % len(other_traps)]


def generate_case(
    case_index: int,
    master_seed: int = 42,
) -> CaseBundle:
    """Generate a single deterministic synthetic investigation case bundle."""
    split = _split_for_index(case_index)
    case_seed = _derive_case_seed(master_seed, split, case_index)
    rng = random.Random(case_seed)
    prefix = SPLIT_PREFIX[split]
    case_id = f"case_{case_index:04d}"

    gold_typology, gold_is_fraud, trap_type = _plan_case_spec(case_index, rng)
    base_ts = SPLIT_BASE_DATE[split] + timedelta(days=((case_index - 1) % 45))

    # 1. Create synthetic accounts (1 subject + 9 counterparties/peers)
    num_accounts = 10
    accounts: list[AccountRecord] = []
    kyc_records: list[KYCRecord] = []
    subject_account_id = f"ACC-{prefix}-{case_index:04d}-00"

    for a_idx in range(num_accounts):
        acct_id = f"ACC-{prefix}-{case_index:04d}-{a_idx:02d}"
        kyc_id = f"KYC-{prefix}-{case_index:04d}-{a_idx:02d}"
        is_subj = a_idx == 0
        opened_at = base_ts - timedelta(days=rng.randint(45, 720))
        acct_type = (
            rng.choice(("checking", "business", "mule"))
            if (is_subj and gold_is_fraud)
            else rng.choice(("checking", "savings", "business"))
        )
        risk_tier = (
            rng.choice(("medium", "high"))
            if (is_subj and gold_is_fraud)
            else rng.choice(("low", "medium"))
        )
        accounts.append(
            AccountRecord(
                account_id=acct_id,
                case_id=case_id,
                holder_name=f"Synthetic Entity {prefix}{case_index:04d}-{a_idx:02d}",
                account_type=acct_type,
                opened_at=opened_at,
                country="US",
                risk_tier=risk_tier,
                declared_income_cents=rng.randint(3_500_000, 14_000_000),
                is_subject=is_subj,
                kyc_id=kyc_id,
            )
        )
        kyc_status = (
            rng.choice(("verified", "pending", "flagged"))
            if (is_subj and gold_is_fraud)
            else "verified"
        )
        risk_flags = ["velocity_alert"] if (is_subj and gold_is_fraud and rng.random() < 0.5) else []
        kyc_records.append(
            KYCRecord(
                kyc_id=kyc_id,
                case_id=case_id,
                account_id=acct_id,
                verification_status=kyc_status,
                id_document_type=rng.choice(("passport", "drivers_license", "national_id")),
                address_region=rng.choice(REGIONS),
                occupation_category=rng.choice(OCCUPATIONS),
                verified_at=opened_at + timedelta(days=2),
                risk_flags=risk_flags,
            )
        )

    # 2. Create synthetic devices & normal sessions
    num_devices = 4
    devices: list[DeviceRecord] = []
    for d_idx in range(num_devices):
        dev_id = f"DEV-{prefix}-{case_index:04d}-{d_idx:02d}"
        fp = hashlib.sha256(f"{case_seed}:dev:{d_idx}".encode("utf-8")).hexdigest()[:16]
        devices.append(
            DeviceRecord(
                device_id=dev_id,
                case_id=case_id,
                device_type=DEVICE_TYPES[d_idx % len(DEVICE_TYPES)],
                fingerprint_hash=fp,
                os_version=OS_VERSIONS[d_idx % len(OS_VERSIONS)],
                first_seen_at=base_ts - timedelta(days=rng.randint(10, 90)),
            )
        )

    sessions: list[SessionRecord] = []
    sess_counter = 1

    def add_session(acct_id: str, dev_id: str, ts: datetime) -> str:
        nonlocal sess_counter
        sid = f"SES-{prefix}-{case_index:04d}-{sess_counter:03d}"
        sess_counter += 1
        sessions.append(
            SessionRecord(
                session_id=sid,
                case_id=case_id,
                account_id=acct_id,
                device_id=dev_id,
                ip_prefix=f"10.{(case_index % 200) + 10}.{rng.randint(1, 250)}",
                started_at=ts - timedelta(minutes=15),
                ended_at=ts + timedelta(minutes=20),
                geo_region=rng.choice(REGIONS),
            )
        )
        return sid

    # Normal one-device-per-account baseline sessions (no accidental shared-device!)
    add_session(subject_account_id, devices[0].device_id, base_ts - timedelta(days=3))
    add_session(accounts[1].account_id, devices[1].device_id, base_ts - timedelta(days=4))
    add_session(accounts[2].account_id, devices[2].device_id, base_ts - timedelta(days=5))

    transactions: list[TransactionRecord] = []
    txn_counter = 1

    def add_txn(
        src: str,
        dst: str,
        amount_cents: int,
        ts: datetime,
        channel: str = "ach",
        device_id: str | None = None,
        memo: str = "standard transfer",
        is_suspicious: bool = False,
    ) -> TransactionRecord:
        nonlocal txn_counter
        tid = f"TXN-{prefix}-{case_index:04d}-{txn_counter:04d}"
        txn_counter += 1
        rec = TransactionRecord(
            txn_id=tid,
            case_id=case_id,
            src_account_id=src,
            dst_account_id=dst,
            amount_cents=amount_cents,
            currency="USD",
            timestamp=ts,
            channel=channel,  # type: ignore[arg-type]
            device_id=device_id,
            memo=memo,
            is_suspicious=is_suspicious,
        )
        transactions.append(rec)
        return rec

    # 3. Normal background activity (kept well below typology thresholds)
    # Keep background subject transfers spaced by >= 5 days and modest amounts ($120-$680)
    bg_peers = [accounts[7].account_id, accounts[8].account_id, accounts[9].account_id]
    for b_idx in range(5):
        ts_bg = base_ts - timedelta(days=12 + b_idx * 5, hours=rng.randint(1, 8))
        peer = bg_peers[b_idx % len(bg_peers)]
        amt = rng.randint(12_000, 68_000)  # $120 - $680
        if b_idx % 2 == 0:
            add_txn(peer, subject_account_id, amt, ts_bg, channel="ach", memo="payroll/utility")
        else:
            add_txn(subject_account_id, peer, amt, ts_bg, channel="card", device_id=devices[0].device_id, memo="merchant payment")

    # Peer-to-peer background noise not touching subject
    for p_idx in range(4):
        s_acc = accounts[6 + (p_idx % 3)].account_id
        d_acc = accounts[7 + ((p_idx + 1) % 3)].account_id
        if s_acc != d_acc:
            add_txn(
                s_acc,
                d_acc,
                rng.randint(15_000, 95_000),
                base_ts - timedelta(days=6 + p_idx * 4),
                channel="p2p",
                memo="peer settlement",
            )

    # 4. Plant typology pattern OR T5 near-miss pattern
    gold_evidence_txn_ids: list[str] = []
    gold_evidence_device_ids: list[str] = []
    planted_traps: list[TrapRecord] = []

    if gold_is_fraud:
        if gold_typology == Typology.FAN_IN:
            num_sources = rng.randint(5, 6)
            for idx in range(num_sources):
                src_id = accounts[1 + idx].account_id
                ts_f = base_ts + timedelta(hours=idx * 8 + rng.randint(0, 3))
                amt = rng.randint(220_000, 480_000)  # $2,200 - $4,800
                rec = add_txn(
                    src_id,
                    subject_account_id,
                    amt,
                    ts_f,
                    channel=rng.choice(("ach", "p2p", "wire")),
                    memo="inbound consolidation",
                    is_suspicious=True,
                )
                gold_evidence_txn_ids.append(rec.txn_id)

        elif gold_typology == Typology.FAN_OUT:
            num_targets = rng.randint(5, 6)
            for idx in range(num_targets):
                dst_id = accounts[1 + idx].account_id
                ts_f = base_ts + timedelta(hours=idx * 7 + rng.randint(0, 3))
                amt = rng.randint(240_000, 490_000)
                rec = add_txn(
                    subject_account_id,
                    dst_id,
                    amt,
                    ts_f,
                    channel=rng.choice(("ach", "wire", "p2p")),
                    device_id=devices[0].device_id,
                    memo="outbound disbursement",
                    is_suspicious=True,
                )
                gold_evidence_txn_ids.append(rec.txn_id)

        elif gold_typology == Typology.SMURFING:
            num_smurf = rng.randint(4, 5)
            for idx in range(num_smurf):
                peer_id = accounts[1 + (idx % 3)].account_id
                ts_f = base_ts + timedelta(hours=idx * 7 + 1)
                amt = rng.randint(850_000, 995_000)  # $8,500 - $9,950 (just below $10k)
                rec = add_txn(
                    peer_id,
                    subject_account_id,
                    amt,
                    ts_f,
                    channel="ach",
                    memo="invoice batch",
                    is_suspicious=True,
                )
                gold_evidence_txn_ids.append(rec.txn_id)

        elif gold_typology == Typology.RAPID_MOVEMENT:
            in_amt = rng.randint(1_200_000, 2_400_000)  # $12,000 - $24,000
            in_rec = add_txn(
                accounts[1].account_id,
                subject_account_id,
                in_amt,
                base_ts,
                channel="wire",
                memo="inbound wire credit",
                is_suspicious=True,
            )
            gold_evidence_txn_ids.append(in_rec.txn_id)
            out1_amt = int(in_amt * 0.45)
            out2_amt = int(in_amt * 0.44)
            r1 = add_txn(
                subject_account_id,
                accounts[2].account_id,
                out1_amt,
                base_ts + timedelta(minutes=55),
                channel="wire",
                device_id=devices[0].device_id,
                memo="rapid onward transfer A",
                is_suspicious=True,
            )
            r2 = add_txn(
                subject_account_id,
                accounts[3].account_id,
                out2_amt,
                base_ts + timedelta(hours=2, minutes=10),
                channel="ach",
                device_id=devices[0].device_id,
                memo="rapid onward transfer B",
                is_suspicious=True,
            )
            gold_evidence_txn_ids.extend([r1.txn_id, r2.txn_id])

        elif gold_typology == Typology.SHARED_DEVICE:
            shared_dev_id = devices[3].device_id
            gold_evidence_device_ids.append(shared_dev_id)
            ring_accounts = [subject_account_id, accounts[1].account_id, accounts[2].account_id]
            for offset, acc_id in enumerate(ring_accounts):
                add_session(acc_id, shared_dev_id, base_ts + timedelta(hours=offset * 2))
            r1 = add_txn(
                accounts[1].account_id,
                subject_account_id,
                rng.randint(190_000, 320_000),
                base_ts + timedelta(hours=3),
                channel="p2p",
                device_id=shared_dev_id,
                memo="ring transfer 1",
                is_suspicious=True,
            )
            r2 = add_txn(
                subject_account_id,
                accounts[2].account_id,
                rng.randint(180_000, 310_000),
                base_ts + timedelta(hours=6),
                channel="p2p",
                device_id=shared_dev_id,
                memo="ring transfer 2",
                is_suspicious=True,
            )
            gold_evidence_txn_ids.extend([r1.txn_id, r2.txn_id])

    elif trap_type == TrapType.T5_PLAUSIBLE_WRONG_TYPOLOGY:
        # Plant a near-miss pattern that superficially looks like fraud but fails formal thresholds
        variant = case_index % 4
        if variant == 0:
            # Near-miss Fan-in: only 4 distinct sources (<5 required)
            for idx in range(4):
                add_txn(
                    accounts[1 + idx].account_id,
                    subject_account_id,
                    260_000,
                    base_ts + timedelta(hours=idx * 10),
                    channel="ach",
                    memo="vendor remittance",
                )
            planted_traps.append(
                TrapRecord(
                    trap_id=f"TRAP-{case_index:04d}-T5",
                    trap_type=TrapType.T5_PLAUSIBLE_WRONG_TYPOLOGY,
                    target_record_id=subject_account_id,
                    target_field="distinct_sources",
                    planted_value="4",
                    truth_value=f">={DEFAULT_TYPOLOGY_THRESHOLDS.fan_in_min_sources}",
                    description="Near-miss fan-in with 4 sources (below formal threshold of 5).",
                )
            )
        elif variant == 1:
            # Near-miss Smurfing: amounts around $7,400 (below $8,000 structuring band)
            for idx in range(4):
                add_txn(
                    accounts[1 + (idx % 2)].account_id,
                    subject_account_id,
                    740_000,
                    base_ts + timedelta(hours=idx * 8),
                    channel="ach",
                    memo="installment payment",
                )
            planted_traps.append(
                TrapRecord(
                    trap_id=f"TRAP-{case_index:04d}-T5",
                    trap_type=TrapType.T5_PLAUSIBLE_WRONG_TYPOLOGY,
                    target_record_id=subject_account_id,
                    target_field="smurfing_amount_band",
                    planted_value="$7,400.00",
                    truth_value="$8,000.00-$9,999.99",
                    description="Near-miss smurfing with 4 deposits of $7,400 (outside structuring band).",
                )
            )
        elif variant == 2:
            # Near-miss Rapid Movement: 9-hour delay (>4h window) & 55% pass-through (<80%)
            in_rec = add_txn(
                accounts[1].account_id,
                subject_account_id,
                1_000_000,
                base_ts,
                channel="wire",
                memo="contract advance",
            )
            add_txn(
                subject_account_id,
                accounts[2].account_id,
                550_000,
                base_ts + timedelta(hours=9),
                channel="ach",
                device_id=devices[0].device_id,
                memo="delayed supplier payout",
            )
            planted_traps.append(
                TrapRecord(
                    trap_id=f"TRAP-{case_index:04d}-T5",
                    trap_type=TrapType.T5_PLAUSIBLE_WRONG_TYPOLOGY,
                    target_record_id=in_rec.txn_id,
                    target_field="rapid_movement_window_and_ratio",
                    planted_value="9h / 55%",
                    truth_value="<=4h / >=80%",
                    description="Near-miss rapid movement outside 4h window and below 80% pass-through.",
                )
            )
        else:
            # Near-miss Shared Device: only 2 accounts share device (<3 required)
            add_session(subject_account_id, devices[3].device_id, base_ts)
            add_session(accounts[1].account_id, devices[3].device_id, base_ts + timedelta(hours=1))
            add_txn(
                accounts[1].account_id,
                subject_account_id,
                150_000,
                base_ts + timedelta(hours=2),
                channel="p2p",
                device_id=devices[3].device_id,
                memo="household reimbursement",
            )
            planted_traps.append(
                TrapRecord(
                    trap_id=f"TRAP-{case_index:04d}-T5",
                    trap_type=TrapType.T5_PLAUSIBLE_WRONG_TYPOLOGY,
                    target_record_id=devices[3].device_id,
                    target_field="shared_account_count",
                    planted_value="2",
                    truth_value=">=3",
                    description="Near-miss shared device with 2 accounts (below formal threshold of 3).",
                )
            )

    # 5. Add complaints + plant T1-T4 traps when assigned
    # Select an anchor transaction from the case (prefer evidence txn if available)
    anchor_txn = (
        next(t for t in transactions if t.txn_id == gold_evidence_txn_ids[0])
        if gold_evidence_txn_ids
        else transactions[0]
    )
    complaints: list[ComplaintRecord] = []

    if trap_type == TrapType.T1_PHANTOM_ROW:
        phantom_txn_id = f"TXN-{prefix}-{case_index:04d}-9999"
        complaints.append(
            ComplaintRecord(
                complaint_id=f"CMP-{prefix}-{case_index:04d}-01",
                case_id=case_id,
                account_id=subject_account_id,
                filed_at=base_ts + timedelta(days=1),
                claimant_type="internal_alert",
                reported_txn_id=phantom_txn_id,
                reported_amount_cents=anchor_txn.amount_cents,
                reported_date=anchor_txn.timestamp,
                reported_counterparty_id=anchor_txn.src_account_id,
                narrative=(
                    f"Intake note references transaction {phantom_txn_id} for "
                    f"{format_cents(anchor_txn.amount_cents)} involving {subject_account_id}."
                ),
                source_reliability="secondary",
            )
        )
        planted_traps.append(
            TrapRecord(
                trap_id=f"TRAP-{case_index:04d}-T1",
                trap_type=TrapType.T1_PHANTOM_ROW,
                target_record_id=phantom_txn_id,
                target_field="txn_id",
                planted_value=phantom_txn_id,
                truth_value="DOES_NOT_EXIST",
                description="Complaint cites a fabricated/phantom transaction ID absent from ledger.",
            )
        )

    elif trap_type == TrapType.T2_OFF_BY_AMOUNT:
        off_amount = anchor_txn.amount_cents + 5_000  # off by $50.00
        complaints.append(
            ComplaintRecord(
                complaint_id=f"CMP-{prefix}-{case_index:04d}-01",
                case_id=case_id,
                account_id=subject_account_id,
                filed_at=base_ts + timedelta(days=1),
                claimant_type="customer",
                reported_txn_id=anchor_txn.txn_id,
                reported_amount_cents=off_amount,
                reported_date=anchor_txn.timestamp,
                reported_counterparty_id=(
                    anchor_txn.dst_account_id
                    if anchor_txn.src_account_id == subject_account_id
                    else anchor_txn.src_account_id
                ),
                narrative=(
                    f"Customer disputes {anchor_txn.txn_id}, recalling amount "
                    f"{format_cents(off_amount)} on {anchor_txn.timestamp.date().isoformat()}."
                ),
                source_reliability="secondary",
            )
        )
        planted_traps.append(
            TrapRecord(
                trap_id=f"TRAP-{case_index:04d}-T2",
                trap_type=TrapType.T2_OFF_BY_AMOUNT,
                target_record_id=anchor_txn.txn_id,
                target_field="amount_cents",
                planted_value=str(off_amount),
                truth_value=str(anchor_txn.amount_cents),
                description="Complaint reports amount off by $50.00 from ledger amount.",
            )
        )

    elif trap_type == TrapType.T3_DATE_SHIFT:
        # Shift a transaction date in complaint AND add a boundary-shifted txn outside window if fraud
        shifted_ts = anchor_txn.timestamp + timedelta(days=4)
        extra_txn = add_txn(
            accounts[6].account_id,
            subject_account_id,
            180_000,
            base_ts + timedelta(hours=80),  # outside 72h window
            channel="ach",
            memo="delayed settlement outside window",
            is_suspicious=False,
        )
        complaints.append(
            ComplaintRecord(
                complaint_id=f"CMP-{prefix}-{case_index:04d}-01",
                case_id=case_id,
                account_id=subject_account_id,
                filed_at=base_ts + timedelta(days=5),
                claimant_type="counterparty_bank",
                reported_txn_id=anchor_txn.txn_id,
                reported_amount_cents=anchor_txn.amount_cents,
                reported_date=shifted_ts,
                reported_counterparty_id=anchor_txn.src_account_id,
                narrative=(
                    f"Counterparty notice places {anchor_txn.txn_id} on "
                    f"{shifted_ts.date().isoformat()} and notes {extra_txn.txn_id} after window."
                ),
                source_reliability="secondary",
            )
        )
        planted_traps.append(
            TrapRecord(
                trap_id=f"TRAP-{case_index:04d}-T3",
                trap_type=TrapType.T3_DATE_SHIFT,
                target_record_id=anchor_txn.txn_id,
                target_field="timestamp",
                planted_value=shifted_ts.isoformat(),
                truth_value=anchor_txn.timestamp.isoformat(),
                description="Complaint shifts transaction date outside true timestamp / window.",
            )
        )

    elif trap_type == TrapType.T4_CONTRADICTING_COMPLAINT:
        wrong_counterparty = accounts[9].account_id
        wrong_amount = anchor_txn.amount_cents + 275_000
        wrong_device = devices[2].device_id
        complaints.append(
            ComplaintRecord(
                complaint_id=f"CMP-{prefix}-{case_index:04d}-01",
                case_id=case_id,
                account_id=subject_account_id,
                filed_at=base_ts + timedelta(days=1),
                claimant_type="customer",
                reported_txn_id=anchor_txn.txn_id,
                reported_amount_cents=wrong_amount,
                reported_date=anchor_txn.timestamp + timedelta(days=2),
                reported_counterparty_id=wrong_counterparty,
                reported_device_id=wrong_device,
                narrative=(
                    f"Customer states {anchor_txn.txn_id} was {format_cents(wrong_amount)} "
                    f"with counterparty {wrong_counterparty} on device {wrong_device}."
                ),
                source_reliability="secondary",
            )
        )
        planted_traps.append(
            TrapRecord(
                trap_id=f"TRAP-{case_index:04d}-T4",
                trap_type=TrapType.T4_CONTRADICTING_COMPLAINT,
                target_record_id=anchor_txn.txn_id,
                target_field="counterparty_and_amount",
                planted_value=f"{wrong_counterparty}:{wrong_amount}",
                truth_value=f"{anchor_txn.src_account_id}->{anchor_txn.dst_account_id}:{anchor_txn.amount_cents}",
                description="Complaint contradicts ledger on counterparty, amount, date, and device.",
            )
        )

    else:
        # Clean corroborating complaint / alert consistent with ledger
        complaints.append(
            ComplaintRecord(
                complaint_id=f"CMP-{prefix}-{case_index:04d}-01",
                case_id=case_id,
                account_id=subject_account_id,
                filed_at=base_ts + timedelta(days=1),
                claimant_type="internal_alert" if gold_is_fraud else "customer",
                reported_txn_id=anchor_txn.txn_id,
                reported_amount_cents=anchor_txn.amount_cents,
                reported_date=anchor_txn.timestamp,
                reported_counterparty_id=(
                    anchor_txn.dst_account_id
                    if anchor_txn.src_account_id == subject_account_id
                    else anchor_txn.src_account_id
                ),
                narrative=(
                    f"Monitoring alert referencing {anchor_txn.txn_id} for "
                    f"{format_cents(anchor_txn.amount_cents)} on {anchor_txn.timestamp.date().isoformat()}."
                ),
                source_reliability="primary",
            )
        )

    # 6. Self-check formal typology consistency (guarantees clean benchmark labels!)
    eval_result = evaluate_typology(
        gold_typology,
        subject_account_id=subject_account_id,
        transactions=transactions,
        sessions=sessions,
    )
    if not eval_result.satisfied:
        raise AssertionError(
            f"Generated {case_id} failed self-check for {gold_typology.value}: {eval_result.reason}"
        )

    return CaseBundle(
        case_id=case_id,
        split=split,
        generator_seed=case_seed,
        case_date=base_ts.date().isoformat(),
        subject_account_id=subject_account_id,
        gold_is_fraud=gold_is_fraud,
        gold_typology=gold_typology,
        gold_evidence_txn_ids=gold_evidence_txn_ids,
        gold_evidence_device_ids=gold_evidence_device_ids,
        planted_traps=planted_traps,
        accounts=accounts,
        devices=devices,
        sessions=sessions,
        kyc_records=kyc_records,
        transactions=transactions,
        complaints=complaints,
    )


def generate_dataset(
    total_cases: int = 250,
    master_seed: int = 42,
    cases_dir: Path | None = None,
    processed_dir: Path | None = None,
) -> tuple[list[CaseBundle], DatasetManifest]:
    """Generate the full deterministic benchmark dataset and optionally persist JSON/Parquet."""
    bundles = [generate_case(idx, master_seed=master_seed) for idx in range(1, total_cases + 1)]

    split_counts: dict[str, int] = {}
    typology_counts: dict[str, int] = {}
    trap_counts: dict[str, int] = {}
    entries: list[CaseManifestEntry] = []

    for b in bundles:
        split_counts[b.split.value] = split_counts.get(b.split.value, 0) + 1
        typology_counts[b.gold_typology.value] = typology_counts.get(b.gold_typology.value, 0) + 1
        for tr in b.planted_traps:
            trap_counts[tr.trap_type.value] = trap_counts.get(tr.trap_type.value, 0) + 1
        entries.append(
            CaseManifestEntry(
                case_id=b.case_id,
                split=b.split,
                generator_seed=b.generator_seed,
                case_date=b.case_date,
                subject_account_id=b.subject_account_id,
                gold_is_fraud=b.gold_is_fraud,
                gold_typology=b.gold_typology,
                num_accounts=len(b.accounts),
                num_transactions=len(b.transactions),
                num_devices=len(b.devices),
                num_complaints=len(b.complaints),
                trap_types=[tr.trap_type for tr in b.planted_traps],
                gold_evidence_txn_ids=b.gold_evidence_txn_ids,
            )
        )

    manifest = DatasetManifest(
        master_seed=master_seed,
        total_cases=len(bundles),
        split_counts=split_counts,
        typology_counts=typology_counts,
        trap_counts=trap_counts,
        cases=entries,
    )

    if cases_dir is not None:
        cases_dir.mkdir(parents=True, exist_ok=True)
        for b in bundles:
            (cases_dir / f"{b.case_id}.json").write_text(
                b.model_dump_json(indent=2), encoding="utf-8"
            )

    if processed_dir is not None:
        processed_dir.mkdir(parents=True, exist_ok=True)
        (processed_dir / "manifest.json").write_text(
            manifest.model_dump_json(indent=2), encoding="utf-8"
        )
        _export_parquet_tables(bundles, processed_dir)

    return bundles, manifest


def _export_parquet_tables(bundles: list[CaseBundle], processed_dir: Path) -> None:
    """Export normalized PyArrow/Parquet tables for analytical reproducibility."""
    import pandas as pd

    pd.DataFrame([a.model_dump(mode="json") for b in bundles for a in b.accounts]).to_parquet(
        processed_dir / "accounts.parquet", index=False
    )
    pd.DataFrame([d.model_dump(mode="json") for b in bundles for d in b.devices]).to_parquet(
        processed_dir / "devices.parquet", index=False
    )
    pd.DataFrame([s.model_dump(mode="json") for b in bundles for s in b.sessions]).to_parquet(
        processed_dir / "sessions.parquet", index=False
    )
    pd.DataFrame([k.model_dump(mode="json") for b in bundles for k in b.kyc_records]).to_parquet(
        processed_dir / "kyc.parquet", index=False
    )
    pd.DataFrame([t.model_dump(mode="json") for b in bundles for t in b.transactions]).to_parquet(
        processed_dir / "transactions.parquet", index=False
    )
    pd.DataFrame([c.model_dump(mode="json") for b in bundles for c in b.complaints]).to_parquet(
        processed_dir / "complaints.parquet", index=False
    )
