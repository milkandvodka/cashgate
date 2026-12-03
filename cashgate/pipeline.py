"""The payment run: decide every bill, route the rest to the exceptions queue.

For each bill the ledger is reconstructed, the model reads correspondence and
scanned documents when there are any, and the decision engine picks the best
safe plan. A bill that cannot be decided with confidence is never guessed: it
goes to `exceptions.csv` with the reason and the records involved.
"""

from __future__ import annotations

import csv
import hashlib
import json
import logging
from datetime import date, timedelta
from decimal import Decimal, InvalidOperation
from pathlib import Path

from .contracts import EXCEPTION_COLUMNS, OUTPUT_COLUMNS, Decision, FinancialState
from .data import Dataset, load_dataset
from .decision import UnresolvedStateError, choose_decision, output_row, parse_changes, parse_plan
from .evidence import build_state, extract_claims, needs_evidence
from .forecast import forecast

log = logging.getLogger("cashgate")


def _exception(bill_id: str, code: str, detail: str, sources=()) -> dict[str, str]:
    return {"bill_id": bill_id, "reason_code": code, "detail": detail,
            "source_ids": "|".join(dict.fromkeys(sources))}


def _blocked(bill_id: str, state: FinancialState) -> dict[str, str]:
    blocking = [issue for issue in state.issues if issue.blocking]
    return _exception(
        bill_id,
        "|".join(sorted({issue.code for issue in blocking})),
        "; ".join(issue.message for issue in blocking),
        [ref for issue in blocking for ref in issue.source_refs])


def validate_row(row: dict[str, str], dataset: Dataset) -> tuple[str, ...]:
    """Output-contract rules checked on every row before it is published."""
    bill = next(item for item in dataset.bills if item.bill_id == row["bill_id"])
    problems: list[str] = []
    if tuple(row) != OUTPUT_COLUMNS:
        return ("columns must match the contract exactly",)
    try:
        amount = Decimal(row["safe_to_pay_today"])
        plan = parse_plan(row["schedule"])
        cuts = parse_changes(row["cost_cuts"])
    except (InvalidOperation, ValueError) as error:
        return (f"unreadable field ({error})",)
    outcome, method = row["outcome"], row["payment_method"]
    earliest = row["earliest_full_payment_date"]
    if not Decimal(0) <= amount <= bill.amount_due:
        problems.append("safe_to_pay_today outside 0..amount_due")
    if not row["rationale"].strip():
        problems.append("rationale is empty")
    if len(cuts) > 3 or len({txn for _, txn, _ in cuts}) != len(cuts):
        problems.append("cost cuts must name at most three distinct entries")
    if [item.date for item in plan] != sorted(item.date for item in plan):
        problems.append("schedule is not chronological")
    if method == "no_payment":
        if plan or cuts or outcome != "hold":
            problems.append("no_payment must be an empty hold row")
    elif not plan:
        problems.append(f"{method} must supply a schedule")
    if outcome == "pay_now" and (earliest != bill.run_date.isoformat() or method != "full_payment"):
        problems.append("pay_now requires a full payment on the run date")
    if outcome == "pay_later" and method != "deferred":
        problems.append("pay_later requires a deferred payment")
    if method == "partial_payment":
        if outcome != "pay_with_plan" or len(plan) != 2 or not bill.part_payment_allowed:
            problems.append("partial payment needs pay_with_plan, two payments and vendor consent")
        elif sum((item.amount for item in plan), Decimal(0)) != bill.amount_due:
            problems.append("partial payments must total amount_due")
    if method == "installments":
        offered = {
            tuple((term.first_due_date.toordinal() + term.interval_days * index, term.installment_amount)
                  for index in range(term.installment_count))
            for term in dataset.terms_by_bill.get(bill.bill_id, ()) if term.method == "installments"}
        if tuple((item.date.toordinal(), item.amount) for item in plan) not in offered:
            problems.append("installment schedule matches no vendor term")
    if plan and plan[-1].date > bill.due_date:
        problems.append("schedule completes after due_date")
    if earliest and date.fromisoformat(earliest) < bill.run_date:
        problems.append("earliest date precedes run_date")
    return tuple(problems)


def _money(value: Decimal) -> str:
    return str(value.quantize(Decimal("0.01")))


def _lowest(result, start: date, end: date) -> dict:
    point = min(result.checkpoints, key=lambda item: (item.balance, item.date))
    # The lowest balance on each day of the horizon, intraday dips included; a
    # day with no movement carries the previous day's closing balance.
    lows: dict[date, Decimal] = {}
    closing: dict[date, Decimal] = {}
    for item in result.checkpoints:
        lows[item.date] = min(lows.get(item.date, item.balance), item.balance)
        closing[item.date] = item.balance
    daily, carried = [], result.checkpoints[0].balance
    for offset in range((end - start).days + 1):
        moment = start + timedelta(days=offset)
        daily.append(_money(lows.get(moment, carried)))
        carried = closing.get(moment, carried)
    return {"lowest_projected_balance": _money(point.balance), "lowest_on": point.date.isoformat(),
            "never_below_reserve": result.first_breach is None, "daily_low": daily}


def _audit(state: FinancialState, decision: Decision | None, row, exception, read_by_model: bool) -> dict:
    bill = state.bill
    trail = {
        "bill_id": bill.bill_id, "entity_id": bill.entity_id, "run_date": bill.run_date.isoformat(),
        "amount_due": _money(bill.amount_due), "due_date": bill.due_date.isoformat(),
        "evidence": {
            "read_by_model": read_by_model,
            "claims_accepted": [{
                "claim_id": claim.claim_id, "fact": claim.fact_type, "operation": claim.operation,
                "targets": list(claim.target_txn_ids), "amount": None if claim.amount is None else str(claim.amount),
                "currency": claim.currency,
                "settlement_date": claim.settlement_date.isoformat() if claim.settlement_date else None,
                "effective_from": claim.effective_from.isoformat() if claim.effective_from else None,
                "sources": [f"{ref.kind}:{ref.id}" for ref in claim.source_refs],
                "excerpt": claim.source_refs[0].excerpt,
            } for claim in state.accepted_claims],
        },
        "issues": [{"code": issue.code, "blocking": issue.blocking, "message": issue.message,
                    "sources": list(issue.source_refs)} for issue in state.issues],
        "cash_state": {
            "opening_balance": _money(state.opening_balance),
            "cash_reserve": _money(state.minimum_balance),
            "horizon_end": state.horizon_end.isoformat(),
            "recurring": [{
                "category": stream.category, "direction": stream.direction,
                "amount": _money(stream.amount),
                "cadence": (f"monthly on day {stream.cadence.day_of_month}"
                            if stream.cadence.kind == "calendar_month"
                            else f"every {stream.cadence.interval_days} days"),
                "from": stream.active_from.isoformat(),
                "until": stream.active_until.isoformat() if stream.active_until else None,
                "protected": stream.protected, "basis": stream.amount_basis,
                "latest_txn": stream.anchor_txn_id,
            } for stream in state.streams],
            "one_off": [{
                "date": flow.date.isoformat(), "direction": flow.direction, "amount": _money(flow.amount),
                "description": flow.description, "sources": list(flow.source_txn_ids or flow.claim_ids),
            } for flow in state.explicit_flows],
        },
        "decision": row,
        "exception": exception,
    }
    if decision is not None:
        trail["baseline"] = _lowest(forecast(state), state.as_of, state.horizon_end)
        trail["chosen_plan"] = _lowest(forecast(state, decision.schedule, decision.cost_cuts),
                                       state.as_of, state.horizon_end)
    return trail


def _write_csv(path: Path, columns, rows) -> None:
    partial = path.with_name(path.name + ".partial")
    with partial.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    partial.replace(path)


GENESIS = "0" * 64


def _canonical(value) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _digest(entry: dict) -> str:
    body = {key: value for key, value in entry.items() if key != "hash"}
    return hashlib.sha256(_canonical(body).encode("utf-8")).hexdigest()


def _chain(ledger: list[dict], bill_id: str, record: dict, is_exception: bool, audit_bytes: bytes) -> dict:
    """One append-only entry, linked to the previous one by its hash."""
    entry = {"seq": len(ledger) + 1, "bill_id": bill_id,
             "kind": "exception" if is_exception else "decision", "record": record,
             "audit_sha256": hashlib.sha256(audit_bytes).hexdigest(),
             "prev": ledger[-1]["hash"] if ledger else GENESIS}
    return entry | {"hash": _digest(entry)}


def verify_run(out_dir: Path) -> dict:
    """Recheck a finished run: the hash chain link by link, every published row
    against its ledger entry, and every audit file against its recorded hash."""
    out_dir = Path(out_dir)
    lines = (out_dir / "decision_ledger.jsonl").read_text(encoding="utf-8").splitlines()

    def fail(problem: str) -> dict:
        return {"ok": False, "entries": len(lines), "problem": problem, "head": None}

    # Each file on its own: a decision may only be published in payment_run.csv,
    # an exception only in exceptions.csv, and no bill may appear twice.
    published: dict[str, dict[str, dict]] = {}
    for kind, name in (("decision", "payment_run.csv"), ("exception", "exceptions.csv")):
        published[kind] = {}
        with (out_dir / name).open(encoding="utf-8", newline="") as stream:
            for row in csv.DictReader(stream):
                if row["bill_id"] in published[kind]:
                    return fail(f"{row['bill_id']} appears more than once in {name}")
                published[kind][row["bill_id"]] = row

    previous = GENESIS
    for number, line in enumerate(lines, start=1):
        entry = json.loads(line)
        if entry.get("prev") != previous or entry.get("hash") != _digest(entry):
            return fail(f"entry {number} ({entry.get('bill_id')}) does not match the hash chain")
        previous = entry["hash"]
        bill_id, kind = entry["bill_id"], entry["kind"]
        if published.get(kind, {}).pop(bill_id, None) != entry["record"]:
            return fail(f"published {kind} for {bill_id} differs from ledger entry {number}")
        audit = out_dir / "audit" / f"{bill_id}.json"
        if not audit.is_file() or hashlib.sha256(audit.read_bytes()).hexdigest() != entry["audit_sha256"]:
            return fail(f"audit file for {bill_id} differs from ledger entry {number}")
    strays = sorted(bill_id for rows in published.values() for bill_id in rows)
    if strays:
        return fail(f"published rows with no matching ledger entry: {', '.join(strays)}")
    # The head pins the whole chain: anyone holding it (the git commit, the
    # report) can tell if entries were dropped from the end.
    return {"ok": True, "entries": len(lines), "problem": None, "head": previous}


def run_payment_run(data_dir: Path, out_dir: Path, artifacts_dir: Path, client=None,
                    replay: bool = False) -> dict:
    """Decide every bill in `data_dir` and write the run to `out_dir`.

    `client` is an Ollama client (or anything with the same `chat`); with no
    client, bills that need evidence become `model_unavailable` exceptions.
    `replay` reads the model's earlier readings from the cache in
    `artifacts_dir` and never calls a model, so a committed run can be rebuilt
    exactly by anyone; a reading missing from the cache is a `not_cached`
    exception.
    """
    dataset = load_dataset(data_dir)
    out_dir = Path(out_dir)
    (out_dir / "audit").mkdir(parents=True, exist_ok=True)
    decided: list[dict] = []
    exceptions: list[dict] = []
    read_by_model: list[str] = []
    ledger: list[dict] = []
    for position, bill in enumerate(dataset.bills, start=1):
        context = dataset.context(bill.bill_id)
        state = build_state(context)
        decision = row = exception = None
        used_model = False
        if needs_evidence(context, state):
            if client is None and not replay:
                exception = _exception(bill.bill_id, "model_unavailable",
                                       "correspondence or documents need reading and no model is configured")
            else:
                try:
                    claims = extract_claims(context, client, artifacts_dir)
                    used_model = True
                    state = build_state(context, claims)
                except ValueError as error:
                    # An operational failure is an exception, never a hold.
                    exception = _exception(bill.bill_id, getattr(error, "code", "extraction_error"), str(error))
        if exception is None:
            try:
                decision = choose_decision(state)
                row = output_row(decision)
                problems = validate_row(row, dataset)
                if problems:
                    exception = _exception(bill.bill_id, "verification_failed", "; ".join(problems))
                    decision = row = None
            except UnresolvedStateError:
                exception = _blocked(bill.bill_id, state)
        if used_model:
            read_by_model.append(bill.bill_id)
        if exception is None:
            decided.append(row)
        else:
            exceptions.append(exception)
        trail = _audit(state, decision, row, exception, used_model)
        audit_bytes = (json.dumps(trail, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
        (out_dir / "audit" / f"{bill.bill_id}.json").write_bytes(audit_bytes)
        ledger.append(_chain(ledger, bill.bill_id, row or exception, exception is not None, audit_bytes))
        log.info("[%d/%d] %s -> %s", position, len(dataset.bills), bill.bill_id,
                 row["outcome"] if row else f"exception:{exception['reason_code']}")
    _write_csv(out_dir / "payment_run.csv", OUTPUT_COLUMNS, decided)
    _write_csv(out_dir / "exceptions.csv", EXCEPTION_COLUMNS, exceptions)
    partial = out_dir / "decision_ledger.jsonl.partial"
    partial.write_text("".join(_canonical(entry) + "\n" for entry in ledger), encoding="utf-8", newline="\n")
    partial.replace(out_dir / "decision_ledger.jsonl")
    return {
        "bills": len(dataset.bills), "decided": len(decided), "exceptions": len(exceptions),
        "read_by_model": len(read_by_model), "out": str(out_dir),
    }
