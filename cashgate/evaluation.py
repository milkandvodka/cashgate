"""Structural validation, independent plan replay, sample comparison, usage totals.

evaluation/README.md sections 2 and 4 own the rules here. Expected sample fields
are read only by this module: predictions are produced from the label-free
`Dataset.context` bundle, so a label can never reach the decision engine. Nothing
here re-uses the decision engine's own selection logic, because a check that
shares its subject's reasoning proves nothing.
"""

from __future__ import annotations

import csv
import json
import statistics
from collections import Counter
from datetime import date
from decimal import Decimal, InvalidOperation
from pathlib import Path

from .contracts import OUTPUT_COLUMNS, Payment, SampleRow, CostCut
from .data import Dataset, load_dataset
from .decision import PAUSABLE, REDUCIBLE, UnresolvedStateError, choose_decision, output_row
from .evidence import build_state
from .forecast import forecast

SAMPLE_FILE = "sample_requests.csv"


def labels(dataset_dir: Path) -> dict[str, SampleRow]:
    """Read the solved examples. Evaluator-only; never reachable from prediction."""
    path = Path(dataset_dir) / SAMPLE_FILE
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        return {row["bill_id"]: SampleRow.model_validate(row)
                for row in csv.DictReader(stream, strict=True)}


def parse_plan(text: str) -> tuple[Payment, ...]:
    """Typed payments so 620.4 and 620.40 compare equal."""
    if text == "none":
        return ()
    payments = []
    for part in text.split("|"):
        when, _, amount = part.partition(":")
        payments.append(Payment(date=when, amount=amount))
    return tuple(payments)


def parse_changes(text: str) -> tuple[tuple[str, str, Decimal | None], ...]:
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
            raise ValueError(f"unreadable spending action: {part}")
    return tuple(parsed)


def validate_rows(rows: dict[str, dict[str, str]], dataset: Dataset,
                  expected=None) -> tuple[str, ...]:
    """Every output-contract rule that can be checked without the ground truth.

    `expected` names the bill ids that must be present. It defaults to the
    evaluation bills, which is the submission contract; a sample scoring run
    passes its own smaller set so unrelated bills are not reported missing.
    """
    bills = ({row.bill_id: row for row in dataset.bills}
                | {row.bill_id: row for row in dataset.sample_requests})
    required = {row.bill_id for row in dataset.bills} if expected is None else set(expected)
    problems: list[str] = []
    for bill_id in sorted(required - set(rows)):
        problems.append(f"{bill_id}: missing from the output")
    for bill_id in sorted(set(rows) - set(bills)):
        problems.append(f"{bill_id}: not a supplied bill")
    for bill_id in sorted(set(rows) & set(bills)):
        row, bill = rows[bill_id], bills[bill_id]
        if tuple(row) != OUTPUT_COLUMNS:
            problems.append(f"{bill_id}: columns must match the contract exactly")
            continue
        try:
            amount = Decimal(row["safe_to_pay_today"])
            plan = parse_plan(row["schedule"])
            changes = parse_changes(row["cost_cuts"])
        except (InvalidOperation, ValueError) as error:
            problems.append(f"{bill_id}: unreadable field ({error})")
            continue
        status, method = row["outcome"], row["payment_method"]
        earliest = row["earliest_full_payment_date"]
        if not Decimal(0) <= amount <= bill.amount_due:
            problems.append(f"{bill_id}: safe_to_pay_today outside 0..amount_due")
        if not row["rationale"].strip():
            problems.append(f"{bill_id}: rationale is empty")
        if len(changes) > 3:
            problems.append(f"{bill_id}: more than three spending changes")
        if len({event for _, event, _ in changes}) != len(changes):
            problems.append(f"{bill_id}: spending changes repeat an event")
        dates = [item.date for item in plan]
        if dates != sorted(dates):
            problems.append(f"{bill_id}: schedule is not chronological")
        if method == "no_payment":
            if plan or changes or status != "hold":
                problems.append(f"{bill_id}: no_payment must be an empty hold row")
        elif not plan:
            problems.append(f"{bill_id}: {method} must supply a payment plan")
        if status == "pay_now":
            if earliest != bill.run_date.isoformat():
                problems.append(f"{bill_id}: pay_now requires earliest == run_date")
            if method != "full_payment":
                problems.append(f"{bill_id}: pay_now requires full_payment")
        if status == "pay_later" and method != "deferred":
            problems.append(f"{bill_id}: pay_later requires wait")
        if method == "partial_payment":
            if status != "pay_with_plan":
                problems.append(f"{bill_id}: partial_payment requires pay_with_plan")
            if len(plan) != 2:
                problems.append(f"{bill_id}: partial_payment requires exactly two payments")
            elif sum((item.amount for item in plan), Decimal(0)) != bill.amount_due:
                problems.append(f"{bill_id}: partial payments must total amount_due")
            elif plan[0].amount != amount:
                problems.append(f"{bill_id}: first partial payment must equal safe_to_pay_today")
            if not bill.part_payment_allowed:
                problems.append(f"{bill_id}: bill does not allow partial payment")
        if method == "installments":
            offers = dataset.terms_by_request.get(bill_id, ())
            offered = {
                tuple((option.first_due_date.toordinal()
                       + option.interval_days * index, option.installment_amount)
                      for index in range(option.installment_count))
                for option in offers if option.method == "installments"
            }
            actual = tuple((item.date.toordinal(), item.amount) for item in plan)
            if actual not in offered:
                problems.append(f"{bill_id}: installment plan matches no supplied offer")
        if plan and plan[-1].date > bill.due_date:
            problems.append(f"{bill_id}: plan completes after due_date")
        if earliest:
            try:
                if date.fromisoformat(earliest) < bill.run_date:
                    problems.append(f"{bill_id}: earliest date precedes run_date")
            except ValueError:
                problems.append(f"{bill_id}: earliest date is not an ISO date")
    return tuple(problems)


def change_validity(state, changes) -> tuple[str, ...]:
    """Re-derive permission from the profile, independently of the planner."""
    profile = state.profile
    by_anchor = {item.anchor_txn_id: item for item in state.streams if item.anchor_txn_id}
    problems: list[str] = []
    for action, txn_id, new_amount in changes:
        stream = by_anchor.get(txn_id)
        if stream is None:
            problems.append(f"{txn_id}: not the anchor of any reconstructed stream")
            continue
        if stream.direction != "debit":
            problems.append(f"{txn_id}: not an expense stream")
        if stream.category in profile.protected_categories:
            problems.append(f"{txn_id}: category {stream.category} is protected")
        if action == "pause":
            if stream.flexibility not in PAUSABLE:
                problems.append(f"{txn_id}: flexibility {stream.flexibility} forbids stopping")
            if stream.category not in profile.pausable_categories:
                problems.append(f"{txn_id}: entity does not permit stopping {stream.category}")
        else:
            if stream.flexibility not in REDUCIBLE:
                problems.append(f"{txn_id}: flexibility {stream.flexibility} forbids reducing")
            if stream.category not in profile.reducible_categories:
                problems.append(f"{txn_id}: entity does not permit reducing {stream.category}")
            floor = stream.minimum_allowed_amount
            if floor is None or new_amount < floor:
                problems.append(f"{txn_id}: {new_amount} is below the supplied floor")
            if new_amount >= stream.amount:
                problems.append(f"{txn_id}: reduction does not lower the stream")
    return tuple(problems)


def predict(dataset: Dataset, bill_id: str, claims=()):
    """Produce one decision from the label-free bundle."""
    state = build_state(dataset.context(bill_id, include_samples=True), claims)
    try:
        return output_row(choose_decision(state)), state, None
    except UnresolvedStateError as error:
        return None, state, error.code


def _amount_agreement(pairs) -> dict:
    if not pairs:
        return {"compared": 0}
    errors = [abs(ours - theirs) for ours, theirs, _ in pairs]
    relative = [float(abs(ours - theirs) / requested) for ours, theirs, requested in pairs
                if requested > 0]
    return {
        "compared": len(pairs),
        "exact": sum(1 for ours, theirs, _ in pairs if ours == theirs),
        "within_a_cent": sum(1 for error in errors if error <= Decimal("0.01")),
        "mean_absolute_error": str(sum(errors, Decimal(0)) / len(errors)),
        "median_absolute_error": str(statistics.median(errors)),
        "max_absolute_error": str(max(errors)),
        "median_relative_error": round(statistics.median(relative), 4) if relative else None,
    }


def evaluate(dataset_dir: Path, predictions: Path | None = None) -> dict:
    """Compare deterministic predictions with the solved examples and verify safety.

    A supplied `predictions` CSV is validated and compared instead of predicting.
    Evidence claims are not extracted here: this measures the deterministic policy.
    """
    dataset = load_dataset(Path(dataset_dir))
    expected = labels(Path(dataset_dir))
    rows: dict[str, dict[str, str]] = {}
    states, unresolved = {}, {}
    if predictions is not None:
        with Path(predictions).open("r", encoding="utf-8-sig", newline="") as stream:
            for row in csv.DictReader(stream, strict=True):
                rows[row["bill_id"]] = row
    else:
        for bill_id in expected:
            row, state, failure = predict(dataset, bill_id)
            states[bill_id] = state
            if failure is None:
                rows[bill_id] = row
            else:
                unresolved[bill_id] = failure

    fields = ("safe_to_pay_today", "outcome", "payment_method",
              "schedule", "earliest_full_payment_date", "cost_cuts")
    agreement = Counter()
    confusion = {"outcome": Counter(), "payment_method": Counter()}
    amounts, day_errors = [], []
    false_present = false_blank = 0
    unsafe, invalid_changes, inconsistent = [], [], []

    for bill_id, label in sorted(expected.items()):
        row = rows.get(bill_id)
        if row is None:
            continue
        agreement["compared"] += 1
        ours = Decimal(row["safe_to_pay_today"])
        amounts.append((ours, label.safe_to_pay_today, label.amount_due))
        agreement["safe_to_pay_today"] += ours == label.safe_to_pay_today
        for field in ("outcome", "payment_method"):
            same = row[field] == getattr(label, field)
            agreement[field] += same
            confusion[field][(row[field], getattr(label, field))] += 1
        agreement["schedule"] += parse_plan(row["schedule"]) == parse_plan(label.schedule)
        agreement["cost_cuts"] += (
            set(parse_changes(row["cost_cuts"]))
            == set(parse_changes(label.cost_cuts)))
        mine = row["earliest_full_payment_date"]
        theirs = label.earliest_full_payment_date
        agreement["earliest_full_payment_date"] += (
            mine == (theirs.isoformat() if theirs else ""))
        if mine and theirs is None:
            false_present += 1
        elif not mine and theirs is not None:
            false_blank += 1
        elif mine and theirs is not None:
            day_errors.append(abs((date.fromisoformat(mine) - theirs).days))

        state = states.get(bill_id)
        if state is None:
            continue
        changes = parse_changes(row["cost_cuts"])
        problems = change_validity(state, changes)
        if problems:
            invalid_changes.append({"bill_id": bill_id, "problems": list(problems)})
        if row["payment_method"] != "no_payment":
            typed = tuple(
                CostCut(
                    action=action, txn_id=txn_id, new_amount=new_amount,
                    stream_id=next(item.stream_id for item in state.streams
                                   if item.anchor_txn_id == txn_id))
                for action, txn_id, new_amount in changes
                if any(item.anchor_txn_id == txn_id for item in state.streams))
            replay = forecast(state, parse_plan(row["schedule"]), typed)
            if not (replay.safe and replay.completed):
                unsafe.append({"bill_id": bill_id,
                               "violations": list(replay.violations)})
        currency = state.profile.home_currency
        if currency not in row["rationale"]:
            inconsistent.append({"bill_id": bill_id,
                                 "problem": "explanation omits the home currency"})

    compared = agreement["compared"] or 1
    return {
        "dataset": str(Path(dataset_dir).resolve()),
        "source": "supplied predictions" if predictions else "deterministic pipeline",
        "coverage": {
            "expected_samples": len(expected),
            "compared": agreement["compared"],
            "unresolved_reconstruction": unresolved,
            "produced_rows": len(rows),
        },
        # A sample scoring run must account for the samples it predicted; a supplied
        # prediction file must account for every evaluation bill.
        "structural_violations": list(validate_rows(
            rows, dataset, None if predictions is not None else set(expected))),
        "field_agreement": {
            field: f"{agreement[field]}/{agreement['compared']}" for field in fields},
        "field_accuracy": {
            field: round(agreement[field] / compared, 4) for field in fields},
        "safe_to_pay_today": _amount_agreement(amounts),
        "confusion": {
            name: {f"{ours} -> {theirs}": count
                   for (ours, theirs), count in sorted(counter.items())}
            for name, counter in confusion.items()},
        "earliest_date": {
            "false_present": false_present, "false_blank": false_blank,
            "mean_absolute_day_error": (
                round(statistics.mean(day_errors), 2) if day_errors else None)},
        "independent_verification": {
            "unsafe_or_incomplete_recommendations": unsafe,
            "invalid_spending_changes": invalid_changes,
            "explanation_inconsistencies": inconsistent},
        "note": ("Agreement with 25 public examples is not an estimate of the hidden score. "
                 "Evidence extraction is excluded, so this measures the deterministic policy."),
    }


def usage_totals(ledger: Path) -> dict:
    """Aggregate the metered ledger. Unreported usage stays unknown, never zero."""
    path = Path(ledger)
    if not path.exists():
        return {"calls": 0, "note": "no usage ledger exists yet"}
    calls, tokens = [], Counter()
    unknown = 0
    for line in path.read_text(encoding="utf-8").splitlines():
        record = json.loads(line)
        if record.get("event") != "finished":
            continue
        calls.append(record)
        for name in ("input_tokens", "cached_input_tokens", "output_tokens"):
            value = record.get(name)
            if isinstance(value, int):
                tokens[name] += value
            elif name != "cached_input_tokens":
                unknown += 1
    cost = sum((Decimal(item["estimated_cost_usd"]) for item in calls
                if item.get("estimated_cost_usd")), Decimal(0))
    by_phase = Counter(item.get("probe", "unknown") for item in calls)
    return {
        "calls": len(calls),
        "successful": sum(1 for item in calls if item.get("status") == "success"),
        "failed": sum(1 for item in calls if item.get("status") != "success"),
        "calls_by_kind": dict(by_phase),
        "models": sorted({item["model"] for item in calls if item.get("model")}),
        "input_tokens": tokens["input_tokens"],
        "cached_input_tokens": tokens["cached_input_tokens"],
        "output_tokens": tokens["output_tokens"],
        "counters_unavailable": unknown,
        "estimated_cost_usd": str(cost),
    }
