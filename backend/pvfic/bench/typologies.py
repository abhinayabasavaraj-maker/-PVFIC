"""Formal, configurable fraud typology predicates.

Both the synthetic benchmark generator and the deterministic Stage C verifier
evaluate the exact same mathematical typology conditions over transaction and
session records. No LLM judgment is ever used to declare a typology supported.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta
from typing import Iterable

from pydantic import BaseModel, ConfigDict

from pvfic.bench.schemas import SessionRecord, TransactionRecord, Typology


@dataclass(frozen=True)
class TypologyThresholds:
    """Configurable thresholds for formal typology detection."""

    # Fan-in: >= min_sources distinct incoming counterparties in window, total >= min_total
    fan_in_min_sources: int = 5
    fan_in_window_hours: int = 72
    fan_in_min_total_cents: int = 1_000_000  # $10,000.00

    # Fan-out: >= min_targets distinct outgoing counterparties in window, total >= min_total
    fan_out_min_targets: int = 5
    fan_out_window_hours: int = 72
    fan_out_min_total_cents: int = 1_000_000  # $10,000.00

    # Smurfing: >= min_txns transactions in [min_single, max_single] within window
    smurfing_min_txns: int = 4
    smurfing_min_single_cents: int = 800_000   # $8,000.00
    smurfing_max_single_cents: int = 999_999   # $9,999.99 (just under $10k threshold)
    smurfing_window_hours: int = 48
    smurfing_min_total_cents: int = 3_200_000  # $32,000.00

    # Rapid movement: outgoing >= pass_through_ratio * incoming within window after incoming
    rapid_window_hours: int = 4
    rapid_min_incoming_cents: int = 500_000   # $5,000.00
    rapid_pass_through_numerator: int = 80    # 80% expressed as exact rational 80/100
    rapid_pass_through_denominator: int = 100

    # Shared device: >= min_accounts sharing a device + >= min_cross_txns within window
    shared_device_min_accounts: int = 3
    shared_device_min_txns: int = 2
    shared_device_window_hours: int = 72
    shared_device_min_total_cents: int = 300_000  # $3,000.00


DEFAULT_TYPOLOGY_THRESHOLDS = TypologyThresholds()


class TypologyEvaluation(BaseModel):
    """Result of evaluating a formal typology predicate on concrete records."""

    model_config = ConfigDict(frozen=True)

    typology: Typology
    satisfied: bool
    matched_txn_ids: list[str]
    matched_device_ids: list[str]
    matched_account_ids: list[str]
    summary_metrics: dict[str, int | str | bool]
    reason: str


def _eval_fan_in(
    subject_account_id: str,
    txns: list[TransactionRecord],
    cfg: TypologyThresholds,
) -> TypologyEvaluation:
    incoming = sorted(
        (t for t in txns if t.dst_account_id == subject_account_id),
        key=lambda t: t.timestamp,
    )
    window = timedelta(hours=cfg.fan_in_window_hours)
    best_group: list[TransactionRecord] = []
    best_sources: set[str] = set()
    best_total = 0

    for i, start_txn in enumerate(incoming):
        end_time = start_txn.timestamp + window
        grp = [t for t in incoming[i:] if t.timestamp <= end_time]
        sources = {t.src_account_id for t in grp}
        total = sum(t.amount_cents for t in grp)
        if (len(sources), total) > (len(best_sources), best_total):
            best_group = grp
            best_sources = sources
            best_total = total

    satisfied = (
        len(best_sources) >= cfg.fan_in_min_sources
        and best_total >= cfg.fan_in_min_total_cents
    )
    return TypologyEvaluation(
        typology=Typology.FAN_IN,
        satisfied=satisfied,
        matched_txn_ids=[t.txn_id for t in best_group] if satisfied else [],
        matched_device_ids=[],
        matched_account_ids=sorted(best_sources) if satisfied else [],
        summary_metrics={
            "distinct_sources": len(best_sources),
            "required_sources": cfg.fan_in_min_sources,
            "window_total_cents": best_total,
            "required_total_cents": cfg.fan_in_min_total_cents,
            "window_hours": cfg.fan_in_window_hours,
        },
        reason=(
            f"Fan-in satisfied: {len(best_sources)} sources, {best_total} cents in {cfg.fan_in_window_hours}h"
            if satisfied
            else f"Fan-in threshold not met: {len(best_sources)}/{cfg.fan_in_min_sources} sources, {best_total}/{cfg.fan_in_min_total_cents} cents"
        ),
    )


def _eval_fan_out(
    subject_account_id: str,
    txns: list[TransactionRecord],
    cfg: TypologyThresholds,
) -> TypologyEvaluation:
    outgoing = sorted(
        (t for t in txns if t.src_account_id == subject_account_id),
        key=lambda t: t.timestamp,
    )
    window = timedelta(hours=cfg.fan_out_window_hours)
    best_group: list[TransactionRecord] = []
    best_targets: set[str] = set()
    best_total = 0

    for i, start_txn in enumerate(outgoing):
        end_time = start_txn.timestamp + window
        grp = [t for t in outgoing[i:] if t.timestamp <= end_time]
        targets = {t.dst_account_id for t in grp}
        total = sum(t.amount_cents for t in grp)
        if (len(targets), total) > (len(best_targets), best_total):
            best_group = grp
            best_targets = targets
            best_total = total

    satisfied = (
        len(best_targets) >= cfg.fan_out_min_targets
        and best_total >= cfg.fan_out_min_total_cents
    )
    return TypologyEvaluation(
        typology=Typology.FAN_OUT,
        satisfied=satisfied,
        matched_txn_ids=[t.txn_id for t in best_group] if satisfied else [],
        matched_device_ids=[],
        matched_account_ids=sorted(best_targets) if satisfied else [],
        summary_metrics={
            "distinct_targets": len(best_targets),
            "required_targets": cfg.fan_out_min_targets,
            "window_total_cents": best_total,
            "required_total_cents": cfg.fan_out_min_total_cents,
            "window_hours": cfg.fan_out_window_hours,
        },
        reason=(
            f"Fan-out satisfied: {len(best_targets)} targets, {best_total} cents in {cfg.fan_out_window_hours}h"
            if satisfied
            else f"Fan-out threshold not met: {len(best_targets)}/{cfg.fan_out_min_targets} targets, {best_total}/{cfg.fan_out_min_total_cents} cents"
        ),
    )


def _eval_smurfing(
    subject_account_id: str,
    txns: list[TransactionRecord],
    cfg: TypologyThresholds,
) -> TypologyEvaluation:
    structured = sorted(
        (
            t
            for t in txns
            if (t.src_account_id == subject_account_id or t.dst_account_id == subject_account_id)
            and cfg.smurfing_min_single_cents <= t.amount_cents <= cfg.smurfing_max_single_cents
        ),
        key=lambda t: t.timestamp,
    )
    window = timedelta(hours=cfg.smurfing_window_hours)
    best_group: list[TransactionRecord] = []
    best_total = 0

    for i, start_txn in enumerate(structured):
        end_time = start_txn.timestamp + window
        grp = [t for t in structured[i:] if t.timestamp <= end_time]
        total = sum(t.amount_cents for t in grp)
        if (len(grp), total) > (len(best_group), best_total):
            best_group = grp
            best_total = total

    satisfied = (
        len(best_group) >= cfg.smurfing_min_txns
        and best_total >= cfg.smurfing_min_total_cents
    )
    return TypologyEvaluation(
        typology=Typology.SMURFING,
        satisfied=satisfied,
        matched_txn_ids=[t.txn_id for t in best_group] if satisfied else [],
        matched_device_ids=[],
        matched_account_ids=(
            sorted({t.src_account_id for t in best_group} | {t.dst_account_id for t in best_group})
            if satisfied
            else []
        ),
        summary_metrics={
            "structured_txn_count": len(best_group),
            "required_txn_count": cfg.smurfing_min_txns,
            "window_total_cents": best_total,
            "required_total_cents": cfg.smurfing_min_total_cents,
            "window_hours": cfg.smurfing_window_hours,
        },
        reason=(
            f"Smurfing satisfied: {len(best_group)} near-threshold txns totaling {best_total} cents"
            if satisfied
            else f"Smurfing threshold not met: {len(best_group)}/{cfg.smurfing_min_txns} txns, {best_total}/{cfg.smurfing_min_total_cents} cents"
        ),
    )


def _eval_rapid_movement(
    subject_account_id: str,
    txns: list[TransactionRecord],
    cfg: TypologyThresholds,
) -> TypologyEvaluation:
    incoming = sorted(
        (t for t in txns if t.dst_account_id == subject_account_id),
        key=lambda t: t.timestamp,
    )
    outgoing = sorted(
        (t for t in txns if t.src_account_id == subject_account_id),
        key=lambda t: t.timestamp,
    )
    window = timedelta(hours=cfg.rapid_window_hours)

    best_in_total = 0
    best_out_total = 0
    best_matched: list[TransactionRecord] = []

    for i, in_start in enumerate(incoming):
        # Cluster incoming bursts within window
        in_end = in_start.timestamp + window
        in_grp = [t for t in incoming[i:] if t.timestamp <= in_end]
        in_total = sum(t.amount_cents for t in in_grp)
        if in_total < cfg.rapid_min_incoming_cents:
            continue
        out_deadline = in_grp[-1].timestamp + window
        out_grp = [
            t
            for t in outgoing
            if in_start.timestamp <= t.timestamp <= out_deadline
        ]
        out_total = sum(t.amount_cents for t in out_grp)
        # Exact rational check: out_total * denom >= in_total * num
        passes_ratio = (
            out_total * cfg.rapid_pass_through_denominator
            >= in_total * cfg.rapid_pass_through_numerator
        )
        if passes_ratio and (out_total > best_out_total):
            best_in_total = in_total
            best_out_total = out_total
            best_matched = in_grp + out_grp
        elif best_in_total == 0 and out_total > best_out_total:
            best_in_total = in_total
            best_out_total = out_total

    satisfied = (
        best_in_total >= cfg.rapid_min_incoming_cents
        and len(best_matched) > 0
        and (
            best_out_total * cfg.rapid_pass_through_denominator
            >= best_in_total * cfg.rapid_pass_through_numerator
        )
    )
    return TypologyEvaluation(
        typology=Typology.RAPID_MOVEMENT,
        satisfied=satisfied,
        matched_txn_ids=[t.txn_id for t in best_matched] if satisfied else [],
        matched_device_ids=[],
        matched_account_ids=(
            sorted({t.src_account_id for t in best_matched} | {t.dst_account_id for t in best_matched})
            if satisfied
            else []
        ),
        summary_metrics={
            "incoming_cents": best_in_total,
            "outgoing_cents": best_out_total,
            "required_min_incoming_cents": cfg.rapid_min_incoming_cents,
            "window_hours": cfg.rapid_window_hours,
        },
        reason=(
            f"Rapid movement satisfied: {best_out_total} cents out vs {best_in_total} cents in within {cfg.rapid_window_hours}h"
            if satisfied
            else f"Rapid movement threshold not met: in={best_in_total}, out={best_out_total} within {cfg.rapid_window_hours}h"
        ),
    )


def _eval_shared_device(
    subject_account_id: str,
    txns: list[TransactionRecord],
    sessions: list[SessionRecord],
    cfg: TypologyThresholds,
) -> TypologyEvaluation:
    device_accounts: dict[str, set[str]] = {}
    for sess in sessions:
        device_accounts.setdefault(sess.device_id, set()).add(sess.account_id)
    for txn in txns:
        if txn.device_id:
            device_accounts.setdefault(txn.device_id, set()).add(txn.src_account_id)

    window = timedelta(hours=cfg.shared_device_window_hours)
    best_device = ""
    best_accounts: set[str] = set()
    best_txns: list[TransactionRecord] = []
    best_total = 0

    for dev_id, accts in sorted(device_accounts.items()):
        if subject_account_id not in accts:
            continue
        # Coordinated transactions among accounts sharing this device (or on this device)
        rel_txns = sorted(
            (
                t
                for t in txns
                if t.device_id == dev_id
                or (t.src_account_id in accts and t.dst_account_id in accts)
            ),
            key=lambda t: t.timestamp,
        )
        for i, start_txn in enumerate(rel_txns):
            end_time = start_txn.timestamp + window
            grp = [t for t in rel_txns[i:] if t.timestamp <= end_time]
            total = sum(t.amount_cents for t in grp)
            if (len(accts), len(grp), total) > (len(best_accounts), len(best_txns), best_total):
                best_device = dev_id
                best_accounts = accts
                best_txns = grp
                best_total = total
        if not rel_txns and len(accts) > len(best_accounts):
            best_device = dev_id
            best_accounts = accts

    satisfied = (
        len(best_accounts) >= cfg.shared_device_min_accounts
        and len(best_txns) >= cfg.shared_device_min_txns
        and best_total >= cfg.shared_device_min_total_cents
    )
    return TypologyEvaluation(
        typology=Typology.SHARED_DEVICE,
        satisfied=satisfied,
        matched_txn_ids=[t.txn_id for t in best_txns] if satisfied else [],
        matched_device_ids=[best_device] if satisfied and best_device else [],
        matched_account_ids=sorted(best_accounts) if satisfied else [],
        summary_metrics={
            "shared_account_count": len(best_accounts),
            "required_accounts": cfg.shared_device_min_accounts,
            "coordinated_txn_count": len(best_txns),
            "coordinated_total_cents": best_total,
            "device_id": best_device,
        },
        reason=(
            f"Shared-device satisfied: device {best_device} linked to {len(best_accounts)} accounts with {len(best_txns)} coordinated txns ({best_total} cents)"
            if satisfied
            else f"Shared-device threshold not met: {len(best_accounts)}/{cfg.shared_device_min_accounts} accounts, {len(best_txns)}/{cfg.shared_device_min_txns} txns, {best_total}/{cfg.shared_device_min_total_cents} cents"
        ),
    )


def evaluate_typology(
    typology: Typology,
    subject_account_id: str,
    transactions: Iterable[TransactionRecord],
    sessions: Iterable[SessionRecord] = (),
    thresholds: TypologyThresholds = DEFAULT_TYPOLOGY_THRESHOLDS,
) -> TypologyEvaluation:
    """Evaluate whether a specific formal fraud typology holds for an account."""
    txns = list(transactions)
    sess_list = list(sessions)

    if typology == Typology.FAN_IN:
        return _eval_fan_in(subject_account_id, txns, thresholds)
    if typology == Typology.FAN_OUT:
        return _eval_fan_out(subject_account_id, txns, thresholds)
    if typology == Typology.SMURFING:
        return _eval_smurfing(subject_account_id, txns, thresholds)
    if typology == Typology.RAPID_MOVEMENT:
        return _eval_rapid_movement(subject_account_id, txns, thresholds)
    if typology == Typology.SHARED_DEVICE:
        return _eval_shared_device(subject_account_id, txns, sess_list, thresholds)

    # BENIGN: satisfied when NONE of the five fraud typologies hold
    fraud_checks = [
        _eval_fan_in(subject_account_id, txns, thresholds),
        _eval_fan_out(subject_account_id, txns, thresholds),
        _eval_smurfing(subject_account_id, txns, thresholds),
        _eval_rapid_movement(subject_account_id, txns, thresholds),
        _eval_shared_device(subject_account_id, txns, sess_list, thresholds),
    ]
    any_fraud = [c for c in fraud_checks if c.satisfied]
    return TypologyEvaluation(
        typology=Typology.BENIGN,
        satisfied=len(any_fraud) == 0,
        matched_txn_ids=[],
        matched_device_ids=[],
        matched_account_ids=[subject_account_id],
        summary_metrics={"triggered_typologies": len(any_fraud)},
        reason=(
            "No formal fraud typology conditions satisfied (benign)."
            if not any_fraud
            else f"Benign check failed; triggered {[c.typology.value for c in any_fraud]}"
        ),
    )
