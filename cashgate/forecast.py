"""Deterministic cash-flow expansion and replay; architecture.md section 6.

Nothing here chooses a plan or reads a preference. It expands the reconstructed
state into dated cash movements, replays a candidate's payments against them, and
reports every intermediate balance so no temporary breach can be concealed.
"""

from __future__ import annotations

import calendar
from collections import defaultdict
from datetime import date, timedelta
from decimal import ROUND_FLOOR, Decimal

from .contracts import (
    CashFlow,
    Checkpoint,
    FinancialState,
    ForecastResult,
    Payment,
    RecurringStream,
    CostCut,
)
from .evidence import CENT, cycle_key


def _clamped(year: int, month: int, day: int) -> date:
    """The cadence day inside one month, clamped independently for short months."""
    return date(year, month, min(day, calendar.monthrange(year, month)[1]))


def _next_month(year: int, month: int) -> tuple[int, int]:
    return year + month // 12, month % 12 + 1


def _occurrences(stream: RecurringStream, start: date, end: date):
    """Nominal occurrence dates of one stream inside the inclusive window."""
    low = max(start, stream.active_from)
    high = end if stream.active_until is None else min(end, stream.active_until)
    if low > high:
        return
    cadence = stream.cadence
    if cadence.kind == "calendar_month":
        # The original anchor day is preserved, so January 31 becomes February's
        # last day and then March 31 again rather than drifting to the 28th.
        year, month = low.year, low.month
        moment = _clamped(year, month, cadence.day_of_month)
        if moment < low:
            year, month = _next_month(year, month)
            moment = _clamped(year, month, cadence.day_of_month)
        while moment <= high:
            yield moment
            year, month = _next_month(year, month)
            moment = _clamped(year, month, cadence.day_of_month)
        return
    step = timedelta(days=cadence.interval_days)
    moment = cadence.anchor_date
    if moment < low:
        skipped = -(-(low - moment).days // cadence.interval_days)  # ceiling
        moment += skipped * step
    while moment <= high:
        yield moment
        moment += step


def _changed_amount(stream: RecurringStream, changes) -> Decimal | None:
    """Amount for this stream's future occurrences; None when it is stopped."""
    for change in changes:
        if change.stream_id != stream.stream_id:
            continue
        return None if change.action == "pause" else change.new_amount
    return stream.amount


def expand(state: FinancialState, changes: tuple[CostCut, ...] = ()) -> list[CashFlow]:
    """Explicit flows plus deduplicated recurring occurrences inside the horizon."""
    # An explicit record already represents its cycle, so the inferred occurrence
    # for that cycle is dropped instead of charging the entity twice.
    represented = {flow.cycle_key for flow in state.explicit_flows if flow.cycle_key is not None}
    # A committed explicit debit is not withdrawn by a spending change; only future
    # inferred occurrences of the stream move.
    flows = list(state.explicit_flows)
    for stream in state.streams:
        amount = _changed_amount(stream, changes)
        if amount is None or amount <= 0:
            continue
        for moment in _occurrences(stream, state.as_of, state.horizon_end):
            key = cycle_key(stream, moment)
            if key in represented:
                continue
            flows.append(CashFlow(
                flow_id=f"stream:{stream.stream_id}:{moment.isoformat()}",
                entity_id=stream.entity_id, date=moment, direction=stream.direction,
                amount=amount, kind="ordinary", source_txn_ids=(),
                claim_ids=stream.claim_ids, stream_id=stream.stream_id,
                cycle_key=key, description=stream.category))
    return flows


def _replay(state: FinancialState, flows, payments) -> ForecastResult:
    """Walk every balance change in the documented intraday order."""
    horizon, opening = state.horizon_end, state.opening_balance
    ordinary: dict[date, list[CashFlow]] = defaultdict(list)
    for flow in flows:
        if state.as_of <= flow.date <= horizon:
            ordinary[flow.date].append(flow)
    purchases: dict[date, list[Payment]] = defaultdict(list)
    for payment in payments:
        if state.as_of <= payment.date <= horizon:
            purchases[payment.date].append(payment)

    balance = opening
    checkpoints = [Checkpoint(date=state.as_of, phase="opening", flow_id=None, balance=balance)]
    # A bill-date payment is checked against the snapshot before that day's
    # ordinary cash, so a same-day credit cannot fund it.
    for payment in sorted(purchases.get(state.as_of, ()), key=lambda item: item.amount):
        balance -= payment.amount
        checkpoints.append(Checkpoint(
            date=state.as_of, phase="immediate_purchase", flow_id=None, balance=balance))

    for moment in sorted(set(ordinary) | set(purchases)):
        today = ordinary.get(moment, ())
        # Unknown intraday order resolves debits before credits, and every
        # intermediate balance is recorded, so no end-of-day netting hides a dip.
        for phase, direction, sign in (("ordinary_debit", "debit", -1), ("ordinary_credit", "credit", 1)):
            for flow in sorted((row for row in today if row.direction == direction),
                               key=lambda row: row.flow_id):
                balance += sign * flow.amount
                checkpoints.append(Checkpoint(
                    date=moment, phase=phase, flow_id=flow.flow_id, balance=balance))
        if moment == state.as_of:
            continue  # already applied above, against the opening snapshot
        for payment in sorted(purchases.get(moment, ()), key=lambda item: item.amount):
            balance -= payment.amount
            checkpoints.append(Checkpoint(
                date=moment, phase="purchase", flow_id=None, balance=balance))

    breach = next((point for point in checkpoints if point.balance < state.minimum_balance), None)
    violations = [f"blocking_issue:{issue.code}" for issue in state.issues if issue.blocking]
    if breach is not None:
        violations.append(f"balance_below_minimum:{breach.date.isoformat()}")
    deadline = state.bill.due_date
    early = [item for item in payments if item.date < state.as_of]
    beyond = [item for item in payments if item.date > horizon]
    late = [item for item in payments if item.date > deadline]
    for label, group in (("payment_before_request_date", early),
                         ("payment_after_horizon", beyond),
                         ("payment_after_deadline", late)):
        violations += [f"{label}:{item.date.isoformat()}" for item in group]
    total = sum((item.amount for item in payments), Decimal(0))
    short = bool(payments) and total < state.bill.amount_due
    if short:
        violations.append("payments_below_requested_amount")
    return ForecastResult(
        checkpoints=tuple(checkpoints),
        minimum_projected_balance=min(point.balance for point in checkpoints),
        first_breach=breach,
        ending_balance=checkpoints[-1].balance,
        safe=breach is None and not any(issue.blocking for issue in state.issues),
        completed=bool(payments) and not (early or beyond or late or short),
        violations=tuple(dict.fromkeys(violations)),
    )


def forecast(
    state: FinancialState,
    payments: tuple[Payment, ...] = (),
    changes: tuple[CostCut, ...] = (),
) -> ForecastResult:
    """Replay one candidate against the state; no payments means the baseline."""
    return _replay(state, expand(state, changes), payments)


def baseline_capacity(state: FinancialState) -> tuple[Decimal, date | None]:
    """Safe amount today and the earliest safe single full payment.

    Both read the unchanged baseline: optional spending changes never raise either
    number, and neither consults the entity's payment-method preferences.
    """
    flows = expand(state, ())
    baseline = _replay(state, flows, ())
    margin = baseline.minimum_projected_balance - state.minimum_balance
    capacity = max(Decimal(0), margin).quantize(CENT, rounding=ROUND_FLOOR)
    capacity = min(capacity, state.bill.amount_due)
    earliest = None
    for offset in range((state.horizon_end - state.as_of).days + 1):
        moment = state.as_of + timedelta(days=offset)
        # A qualifying date needs the whole trajectory safe, so a later credit
        # cannot excuse a breach that happens before the payment.
        trial = _replay(state, flows, (Payment(date=moment, amount=state.bill.amount_due),))
        if trial.safe:
            earliest = moment
            break
    return capacity, earliest
