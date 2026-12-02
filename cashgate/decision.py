"""Eligible candidates, ranking, verification and output serialization.

docs/architecture.md describes every rule here. The model never reaches this
module: candidates are finite and enumerated, each is replayed by the forecast, and
the explanation is written from the verified plan rather than generated.
"""

from __future__ import annotations

from datetime import date, timedelta
from decimal import ROUND_HALF_UP, Decimal
from itertools import combinations

from .contracts import Candidate, Decision, FinancialState, Payment, CostCut
from .evidence import CENT, HORIZON_DAYS
from .forecast import baseline_capacity, expand, forecast

PAUSABLE = frozenset({"pausable", "reducible_or_pausable"})
REDUCIBLE = frozenset({"reducible", "reducible_or_pausable"})
MAX_CHANGES = 3
MONTHS = ("January", "February", "March", "April", "May", "June",
          "July", "August", "September", "October", "November", "December")


class UnresolvedStateError(ValueError):
    """Reconstruction did not resolve a material fact, so no decision is possible.

    This is deliberately not `hold`: a processing failure must never be
    reported to the entity as a financial rejection.
    """

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


def _money(value: Decimal) -> Decimal:
    return value.quantize(CENT, rounding=ROUND_HALF_UP)


def _money_text(currency: str, amount: Decimal) -> str:
    """`INR 39,41,967` (lakh/crore grouping) for rupees, `USD 3,941,967` otherwise."""
    exact = _money(amount)
    text = f"{exact:,.0f}" if exact == exact.to_integral_value() else f"{exact:,.2f}"
    if currency != "INR":
        return f"{currency} {text}"
    sign, digits = ("-", text[1:]) if text.startswith("-") else ("", text)
    whole, _, paise = digits.replace(",", "").partition(".")
    head, tail = whole[:-3], whole[-3:]
    pairs = [head[max(0, end - 2):end] for end in range(len(head), 0, -2)][::-1]
    grouped = ",".join(pairs + [tail]) if head else tail
    return f"{currency} {sign}{grouped}" + (f".{paise}" if paise else "")


def _date_text(when: date) -> str:
    # A fixed month table keeps the wording independent of the process locale.
    return f"{when.day} {MONTHS[when.month - 1]} {when.year}"


def _option_key(option_id: str | None):
    """Lowest supplied option id, comparing a shared prefix then its number."""
    if option_id is None:
        return ("", 0, "")
    digits = len(option_id) - len(option_id.rstrip("0123456789"))
    if digits:
        return (option_id[:-digits], int(option_id[-digits:]), option_id)
    return (option_id, 0, option_id)


def _eligible_changes(state: FinancialState) -> tuple[CostCut, ...]:
    """Every permitted single adjustment, anchored on a supplied event id."""
    profile = state.profile
    actions: list[CostCut] = []
    for stream in state.streams:
        if stream.direction != "debit":
            continue
        if stream.anchor_txn_id is None:
            continue  # the output needs a supplied event id; never manufacture one
        if stream.protected or stream.category in profile.protected_categories:
            continue
        if (stream.flexibility in PAUSABLE
                and stream.category in profile.pausable_categories):
            actions.append(CostCut(
                action="pause", txn_id=stream.anchor_txn_id, stream_id=stream.stream_id))
        floor = stream.minimum_allowed_amount
        # A reduction searches the supplied floor only, and must actually lower the
        # stream, so a floor equal to the current amount is not an available change.
        if (stream.flexibility in REDUCIBLE
                and stream.category in profile.reducible_categories
                and floor is not None and floor < stream.amount):
            actions.append(CostCut(
                action="reduce_to", txn_id=stream.anchor_txn_id,
                stream_id=stream.stream_id, new_amount=floor))
    return tuple(actions)


def _change_sets(actions: tuple[CostCut, ...]):
    """The empty set plus every combination of up to three distinct streams."""
    yield ()
    for size in range(1, MAX_CHANGES + 1):
        for combination in combinations(actions, size):
            # Stopping and reducing one event are mutually exclusive.
            if len({item.stream_id for item in combination}) != size:
                continue
            if len({item.txn_id for item in combination}) != size:
                continue
            yield combination


def _candidate(method: str, option_id: str | None, payments, changes) -> Candidate:
    marks = "+".join(
        f"{item.action}:{item.txn_id}:{item.new_amount or ''}" for item in changes)
    schedule = "|".join(f"{item.date.isoformat()}:{item.amount}" for item in payments)
    return Candidate(
        candidate_id=f"{method}|{option_id or '-'}|{schedule}|{marks}",
        method=method, option_id=option_id, payments=tuple(payments), changes=tuple(changes),
        total_payable=sum((item.amount for item in payments), Decimal(0)),
        start_date=payments[0].date, completion_date=payments[-1].date)


def generate_candidates(
    state: FinancialState, capacity: Decimal, earliest: date | None
) -> tuple[Candidate, ...]:
    """Enumerate every eligible plan shape; safety is checked separately."""
    bill, profile = state.bill, state.profile
    methods = profile.approved_methods
    deadline = bill.due_date
    full = bill.amount_due
    # Every bill carries one pay-in-full term, used as the tie reference for
    # plans that no vendor term defines (part-payment and deferral).
    reference = next((option.term_id for option in state.payment_terms
                      if option.method == "full_payment"), None)
    sets = tuple(_change_sets(_eligible_changes(state)))
    candidates: list[Candidate] = []

    if "full_payment" in methods:
        for changes in sets:
            candidates.append(_candidate(
                "full_payment", reference, (Payment(date=state.as_of, amount=full),), changes))

    # The prescribed two-payment split uses the unchanged baseline numbers, so a
    # spending change can make it safe without altering either amount.
    if ("partial_payment" in methods and bill.part_payment_allowed
            and Decimal(0) < capacity < full
            and earliest is not None and state.as_of < earliest <= deadline):
        for changes in sets:
            candidates.append(_candidate("partial_payment", reference, (
                Payment(date=state.as_of, amount=capacity),
                Payment(date=earliest, amount=full - capacity)), changes))

    if "installments" in methods and profile.max_installments is not None:
        for option in state.payment_terms:
            if option.method != "installments":
                continue
            if option.installment_count > profile.max_installments:
                continue
            payments = tuple(
                Payment(date=option.first_due_date
                        + timedelta(days=option.interval_days * index),
                        amount=option.installment_amount)
                for index in range(option.installment_count))
            # The supplied fee is already inside the total; never add or reshape it.
            if sum((item.amount for item in payments), Decimal(0)) != option.total_payable:
                continue
            for changes in sets:
                candidates.append(
                    _candidate("installments", option.term_id, payments, changes))

    if ("full_payment" in methods and earliest is not None
            and state.as_of < earliest <= deadline):
        candidates.append(_candidate(
            "deferred", reference, (Payment(date=earliest, amount=full),), ()))
    return tuple(candidates)


def _debits(state: FinancialState, changes) -> Decimal:
    return sum((flow.amount for flow in expand(state, changes) if flow.direction == "debit"),
               Decimal(0))


def _minimal(accepted: list[Candidate]) -> list[Candidate]:
    """Drop a change set whose identical schedule is already safe with fewer cuts."""
    def marks(candidate):
        return frozenset((item.action, item.txn_id, item.new_amount)
                         for item in candidate.changes)

    keep = []
    for candidate in accepted:
        shape = (candidate.method, candidate.option_id, candidate.payments)
        mine = marks(candidate)
        if any(shape == (other.method, other.option_id, other.payments)
               and marks(other) < mine for other in accepted):
            continue
        keep.append(candidate)
    return keep


def _rank_key(state: FinancialState, candidate: Candidate, removed: Decimal):
    """The published preference order, then documented deterministic residuals."""
    return (
        0 if candidate.completion_date <= state.bill.due_date else 1,
        0 if not candidate.changes else 1,
        candidate.total_payable,
        candidate.start_date,
        len(candidate.payments),
        _option_key(candidate.option_id),
        removed,
        len(candidate.changes),
        candidate.candidate_id,
    )


def choose_decision(state: FinancialState) -> Decision:
    """Verify every eligible plan, rank the safe ones, and render the result."""
    blocking = [issue.code for issue in state.issues if issue.blocking]
    if blocking:
        raise UnresolvedStateError(
            "unresolved_state",
            "Reconstruction left a material fact unresolved (" + ", ".join(sorted(set(blocking)))
            + "); no affordability decision was produced.")

    capacity, earliest = baseline_capacity(state)
    accepted = []
    for candidate in generate_candidates(state, capacity, earliest):
        result = forecast(state, candidate.payments, candidate.changes)
        if result.safe and result.completed:
            accepted.append(candidate)
    accepted = _minimal(accepted)

    best = None
    if accepted:
        baseline = _debits(state, ())
        cache: dict[frozenset, Decimal] = {}

        def removed(candidate: Candidate) -> Decimal:
            if not candidate.changes:
                return Decimal(0)
            key = frozenset((item.action, item.txn_id, item.new_amount)
                            for item in candidate.changes)
            if key not in cache:
                cache[key] = baseline - _debits(state, candidate.changes)
            return cache[key]

        best = min(accepted, key=lambda item: _rank_key(state, item, removed(item)))

    if best is None:
        status, method, payments, changes = "hold", "no_payment", (), ()
    elif best.method == "deferred":
        status, method = "pay_later", "deferred"
        payments, changes = best.payments, best.changes
    elif best.method == "full_payment" and not best.changes:
        status, method = "pay_now", "full_payment"
        payments, changes = best.payments, best.changes
    else:
        status, method = "pay_with_plan", best.method
        payments, changes = best.payments, best.changes

    return Decision(
        bill_id=state.bill.bill_id,
        # Baseline metrics never move because a recommendation includes cuts, and
        # they ignore the entity's payment-method preferences.
        safe_to_pay_today=_money(capacity),
        outcome=status,
        payment_method=method,
        schedule=payments,
        earliest_full_payment_date=earliest,
        cost_cuts=changes,
        rationale=_explain(state, best),
    )


def _changes_text(state: FinancialState, changes) -> str:
    streams = {item.stream_id: item for item in state.streams}
    currency = state.profile.home_currency
    parts = []
    for change in changes:
        category = streams[change.stream_id].category.replace("_", " ")
        if change.action == "pause":
            parts.append(f"stop the {category} payment")
        else:
            parts.append(f"reduce the {category} payment to "
                         f"{_money_text(currency, change.new_amount)}")
    return " and ".join(parts)


def _explain(state: FinancialState, best: Candidate | None) -> str:
    """Describe only what the verified replay established."""
    currency = state.profile.home_currency
    floor = _money_text(currency, state.minimum_balance)
    requested = _money_text(currency, state.bill.amount_due)
    deadline = _date_text(state.bill.due_date)
    if best is None:
        return (f"Do not make this payment by {deadline}. No available option keeps the "
                f"{floor} minimum protected across the next {HORIZON_DAYS} days.")
    if best.method == "deferred":
        return (f"Pay {requested} in full on {_date_text(best.payments[0].date)}. "
                f"Paying earlier would take the balance below the {floor} minimum.")
    cuts = _changes_text(state, best.changes)
    if best.method == "full_payment":
        action = f"pay {requested} today"
        lead = f"{cuts}, then {action}" if cuts else action
        return (f"{lead[0].upper()}{lead[1:]}. This leaves at least {floor} available "
                f"over the next {HORIZON_DAYS} days.")
    if best.method == "partial_payment":
        first, second = best.payments
        action = (f"pay {_money_text(currency, first.amount)} today, then "
                  f"{_money_text(currency, second.amount)} on {_date_text(second.date)}")
        lead = f"{cuts}, then {action}" if cuts else action
        return (f"{lead[0].upper()}{lead[1:]}. This completes {requested} by "
                f"{deadline} and leaves at least {floor} available.")
    action = (f"use {len(best.payments)} installments of "
              f"{_money_text(currency, best.payments[0].amount)}, starting "
              f"{_date_text(best.start_date)}")
    lead = f"{cuts}, then {action}" if cuts else action
    total = _money_text(currency, best.total_payable)
    return (f"{lead[0].upper()}{lead[1:]}. The plan pays {total} in total and leaves at "
            f"least {floor} available.")


def serialize_plan(payments) -> str:
    if not payments:
        return "none"
    return "|".join(f"{item.date.isoformat()}:{_money(item.amount)}" for item in payments)


def serialize_changes(changes) -> str:
    if not changes:
        return "none"
    return "|".join(
        f"pause:{item.txn_id}" if item.action == "pause"
        else f"reduce_to:{item.txn_id}:{_money(item.new_amount)}"
        for item in changes)


def parse_plan(text: str) -> tuple[Payment, ...]:
    """Typed payments, so 620.4 and 620.40 compare equal."""
    if text == "none":
        return ()
    return tuple(Payment(date=when, amount=amount)
                 for when, _, amount in (part.partition(":") for part in text.split("|")))


def parse_changes(text: str) -> tuple[tuple[str, str, Decimal | None], ...]:
    """`pause:<txn_id>` / `reduce_to:<txn_id>:<amount>` entries as tuples."""
    if text == "none":
        return ()
    parsed = []
    for part in text.split("|"):
        bits = part.split(":")
        if bits[0] == "pause" and len(bits) == 2:
            parsed.append(("pause", bits[1], None))
        elif bits[0] == "reduce_to" and len(bits) == 3:
            parsed.append(("reduce_to", bits[1], Decimal(bits[2])))
        else:
            raise ValueError(f"unreadable cost cut: {part}")
    return tuple(parsed)


def output_row(decision: Decision) -> dict[str, str]:
    """The eight payment-run columns for one bill, in contract order."""
    earliest = decision.earliest_full_payment_date
    return {
        "bill_id": decision.bill_id,
        "safe_to_pay_today": str(_money(decision.safe_to_pay_today)),
        "outcome": decision.outcome,
        "payment_method": decision.payment_method,
        "schedule": serialize_plan(decision.schedule),
        "earliest_full_payment_date": earliest.isoformat() if earliest else "",
        "cost_cuts": serialize_changes(decision.cost_cuts),
        "rationale": decision.rationale,
    }
