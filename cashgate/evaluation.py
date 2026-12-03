"""Score a payment run against the answer key and write the report.

Four questions, in order of what a finance controller cares about:
1. Did any approved payment breach the cash reserve under the TRUE ledger?
2. How often does the decision match the answer key, field by field?
3. Did the bills that cannot be decided end up in the exceptions queue, and
   only those?
4. What did the model cost?
"""

from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from decimal import Decimal
from pathlib import Path

from .contracts import CostCut, FinancialState
from .data import load_dataset
from .decision import UnresolvedStateError, _money_text, choose_decision, output_row, parse_changes, parse_plan
from .evidence import build_state
from .forecast import forecast

FIELDS = ("safe_to_pay_today", "outcome", "payment_method", "schedule",
          "earliest_full_payment_date", "cost_cuts")


def _rows(path: Path) -> dict[str, dict]:
    with Path(path).open(encoding="utf-8", newline="") as stream:
        return {row["bill_id"]: row for row in csv.DictReader(stream)}


def _same(field: str, ours: str, theirs: str) -> bool:
    if field == "safe_to_pay_today":
        return Decimal(ours) == Decimal(theirs)
    if field == "schedule":
        return parse_plan(ours) == parse_plan(theirs)
    if field == "cost_cuts":
        return set(parse_changes(ours)) == set(parse_changes(theirs))
    return ours == theirs


def _replay_against_truth(state: FinancialState, row: dict) -> tuple[list[str], Decimal]:
    """Run a plan through the true ledger; return what went wrong and how far
    below the reserve the balance would have gone."""
    by_anchor = {stream.anchor_txn_id: stream for stream in state.streams}
    cuts, problems = [], []
    for action, txn_id, amount in parse_changes(row["cost_cuts"]):
        stream = by_anchor.get(txn_id)
        if stream is None or stream.category in state.profile.protected_categories:
            problems.append(f"cost cut {txn_id} is not a permitted recurring cost")
            continue
        cuts.append(CostCut(action=action, txn_id=txn_id, stream_id=stream.stream_id, new_amount=amount))
    result = forecast(state, parse_plan(row["schedule"]), tuple(cuts))
    shortfall = max(Decimal(0), state.minimum_balance - result.minimum_projected_balance)
    if result.first_breach is not None:
        problems.append(f"balance {result.first_breach.balance} below reserve "
                        f"{state.minimum_balance} on {result.first_breach.date}")
    if not result.completed:
        problems.append("plan does not pay the bill in full by its due date")
    return problems, shortfall


def _naive_row(schedule: str) -> dict:
    return {"schedule": schedule, "cost_cuts": "none"}


def _ladder(dataset, states: dict, expected: dict, decided: dict) -> dict:
    """The same bills decided four ways, every payment replayed on the true ledger.

    pay_on_due_date: pay every bill in full on its due date.
    balance_check:   pay in full today if today's balance stays above the reserve.
    ledger_only:     cashgate's rules on the bank ledger alone, reading no evidence.
    cashgate:        the run being evaluated.
    """
    bills = {bill.bill_id: bill for bill in dataset.bills}
    policies: dict[str, dict] = {}
    for name in ("pay_on_due_date", "balance_check", "ledger_only", "cashgate"):
        policies[name] = {}
        for bill_id in expected:
            bill, state = bills[bill_id], states[bill_id]
            if name == "pay_on_due_date":
                row = _naive_row(f"{bill.due_date.isoformat()}:{bill.amount_due}")
            elif name == "balance_check":
                fits = state.opening_balance - bill.amount_due >= state.minimum_balance
                row = _naive_row(f"{bill.run_date.isoformat()}:{bill.amount_due}" if fits else "none")
            elif name == "ledger_only":
                try:
                    row = output_row(choose_decision(build_state(dataset.context(bill_id))))
                except UnresolvedStateError:
                    row = None
            else:
                row = decided.get(bill_id)
            policies[name][bill_id] = row
    ladder = {}
    for name, rows in policies.items():
        approved = unsafe = missed = unresolved = exact = 0
        shortfall = Decimal(0)
        for bill_id, row in rows.items():
            if row is None:
                unresolved += 1
            elif parse_plan(row["schedule"]):
                approved += 1
                problems, gap = _replay_against_truth(states[bill_id], row)
                if gap > 0 or any("cost cut" in problem for problem in problems):
                    unsafe += 1
                    shortfall += gap
            if (row is None or not parse_plan(row["schedule"])) and expected[bill_id]["outcome"] != "hold":
                missed += 1
            if row is not None and "outcome" in row:
                exact += all(_same(field, row[field], expected[bill_id][field]) for field in FIELDS)
        ladder[name] = {
            "approved": approved, "unsafe": unsafe, "reserve_shortfall": str(shortfall.quantize(Decimal("0.01"))),
            "missed_payable": missed, "unresolved": unresolved,
            "exact_match": exact if name in {"ledger_only", "cashgate"} else None,
        }
    return ladder


def wilson(hits: int, total: int, z: float = 1.96) -> list[float] | None:
    """95% Wilson score interval for hits/total; honest at small n and at 100%."""
    if total == 0:
        return None
    p = hits / total
    centre = (p + z * z / (2 * total)) / (1 + z * z / total)
    half = z * ((p * (1 - p) / total + z * z / (4 * total * total)) ** 0.5) / (1 + z * z / total)
    return [round(max(0.0, centre - half), 4), round(min(1.0, centre + half), 4)]


def usage_totals(ledger: Path) -> dict:
    """Aggregate the metered model ledger. Unreported counters stay unknown."""
    path = Path(ledger)
    if not path.exists():
        return {"calls": 0, "note": "no model calls recorded"}
    calls = [record for record in map(json.loads, path.read_text(encoding="utf-8").splitlines())
             if record.get("event") == "finished"]
    tokens, unknown = Counter(), 0
    for record in calls:
        for name in ("input_tokens", "cached_input_tokens", "output_tokens"):
            value = record.get(name)
            if isinstance(value, int):
                tokens[name] += value
            elif name != "cached_input_tokens":
                unknown += 1
    cost = sum((Decimal(item["estimated_cost_usd"]) for item in calls if item.get("estimated_cost_usd")),
               Decimal(0))
    evidence_calls = [item for item in calls if item.get("probe") == "evidence"]
    return {
        "calls": len(calls),
        "evidence_calls": len(evidence_calls),
        "failed": sum(1 for item in calls if item.get("status") != "success"),
        "models": sorted({item["model"] for item in calls if item.get("model")}),
        "input_tokens": tokens["input_tokens"],
        "cached_input_tokens": tokens["cached_input_tokens"],
        "output_tokens": tokens["output_tokens"],
        "counters_unavailable": unknown,
        "estimated_cost_usd": str(cost.quantize(Decimal("0.0001"))),
    }


def evaluate(data_dir: Path, truth_dir: Path, run_dir: Path, ledger: Path) -> dict:
    dataset = load_dataset(data_dir)
    truth_dir, run_dir = Path(truth_dir), Path(run_dir)
    expected = _rows(truth_dir / "payment_run.csv")
    expected_exceptions = _rows(truth_dir / "exceptions.csv")
    decided = _rows(run_dir / "payment_run.csv")
    flagged = _rows(run_dir / "exceptions.csv")
    scenarios = json.loads((truth_dir / "scenarios.json").read_text(encoding="utf-8"))

    states = {path.stem: FinancialState.model_validate_json(path.read_text(encoding="utf-8"))
              for path in (truth_dir / "states").glob("*.json")}
    field_hits, exact = Counter(), 0
    confusion = Counter()
    unsafe, incomplete, unreadable, misses = [], [], [], []
    by_tag = defaultdict(lambda: [0, 0])
    # Every payment the agent approved is replayed on the true ledger, including
    # payments on bills the answer key says should have gone to a person.
    for bill_id, ours in sorted(decided.items()):
        if not parse_plan(ours["schedule"]) or bill_id not in states:
            continue
        problems, _ = _replay_against_truth(states[bill_id], ours)
        breaches = [problem for problem in problems if not problem.startswith("plan does not pay")]
        if breaches:
            unsafe.append({"bill_id": bill_id, "problems": breaches})
        if len(breaches) < len(problems):
            incomplete.append(bill_id)
    for bill in dataset.bills:
        bill_id = bill.bill_id
        if bill_id not in expected:
            continue
        theirs, ours = expected[bill_id], decided.get(bill_id)
        confusion[(theirs["outcome"], ours["outcome"] if ours else "exception")] += 1
        matched = ours is not None and all(_same(field, ours[field], theirs[field]) for field in FIELDS)
        if ours is not None:
            for field in FIELDS:
                field_hits[field] += _same(field, ours[field], theirs[field])
        exact += matched
        if not matched:
            misses.append({"bill_id": bill_id, "expected": theirs["outcome"],
                           "got": ours["outcome"] if ours else f"exception:{flagged.get(bill_id, {}).get('reason_code', 'missing')}",
                           "fields": [field for field in FIELDS if ours is None or not _same(field, ours[field], theirs[field])],
                           "scenarios": [tag for tag in scenarios.get(bill_id, []) if ":" in tag and not tag.startswith("target")]})
        for tag in scenarios.get(bill_id, []):
            if tag.startswith(("llm:", "fx_")):
                by_tag[tag][0] += matched
                by_tag[tag][1] += 1
    for bill in dataset.bills:
        if bill.bill_id not in decided and bill.bill_id not in flagged:
            unreadable.append(bill.bill_id)

    true_positive = set(flagged) & set(expected_exceptions)
    reason_match = sum(flagged[bill_id]["reason_code"] == expected_exceptions[bill_id]["reason_code"]
                       for bill_id in true_positive)
    decision_bills = len(expected)
    agent_decided = sum(1 for bill_id in expected if bill_id in decided)
    usage = usage_totals(ledger)
    headline = {
        "bills": len(dataset.bills),
        "decision_match_rate": round(exact / decision_bills, 4) if decision_bills else None,
        "decision_match_ci": wilson(exact, decision_bills),
        "exception_precision": round(len(true_positive) / len(flagged), 4) if flagged else 1.0,
        "exception_recall": round(len(true_positive) / len(expected_exceptions), 4) if expected_exceptions else 1.0,
        "unsafe_payments": len(unsafe),
        "plans_finishing_after_due_date": len(incomplete),
        "decided_but_unresolvable": len(set(decided) & set(expected_exceptions)),
        "model_cost_usd": usage.get("estimated_cost_usd", "0"),
    }
    return {
        "headline": headline,
        "counts": {"decision_bills": decision_bills, "decided_by_agent": agent_decided,
                   "exact_matches": exact, "expected_exceptions": len(expected_exceptions),
                   "agent_exceptions": len(flagged), "exceptions_caught": len(true_positive),
                   "exception_reason_matches": reason_match, "missing_from_run": unreadable},
        "field_match": {field: f"{field_hits[field]}/{agent_decided}" for field in FIELDS},
        "outcome_confusion": {f"{theirs} -> {ours}": count for (theirs, ours), count in sorted(confusion.items())},
        "ladder": _ladder(dataset, states, expected, decided),
        "by_scenario": {tag: f"{hit}/{total}" for tag, (hit, total) in sorted(by_tag.items())},
        "unsafe": unsafe,
        "misses": misses,
        "agent_exceptions": [{"bill_id": bill_id, "reason_code": row["reason_code"],
                              "expected": bill_id in expected_exceptions}
                             for bill_id, row in sorted(flagged.items())],
        "usage": usage,
    }


LADDER_NAMES = {
    "pay_on_due_date": "Pay every bill in full on its due date",
    "balance_check": "Pay today if today's balance covers it",
    "ledger_only": "cashgate rules, bank ledger only (no model)",
    "cashgate": "**cashgate**",
}


def _ci(interval) -> str:
    return "n/a" if interval is None else f"{interval[0] * 100:.1f}-{interval[1] * 100:.1f}%"


def _pct(value) -> str:
    return "n/a" if value is None else f"{value * 100:.1f}%"


def write_report(result: dict, path: Path) -> None:
    """A one-page markdown report a controller can read in two minutes."""
    head, counts, usage = result["headline"], result["counts"], result["usage"]
    lines = [
        "# Payment run report",
        "",
        "| Metric | Value |",
        "|---|---|",
        f"| Bills in the run | {head['bills']} |",
        f"| Decision match rate (all six fields exact) | **{_pct(head['decision_match_rate'])}** "
        f"({counts['exact_matches']}/{counts['decision_bills']}; 95% CI {_ci(head['decision_match_ci'])}) |",
        f"| Payments that would breach the reserve under the true ledger | **{head['unsafe_payments']}** |",
        f"| Approved plans that would not finish by the due date | {head['plans_finishing_after_due_date']} |",
        f"| Exceptions caught (recall) | {_pct(head['exception_recall'])} "
        f"({counts['exceptions_caught']}/{counts['expected_exceptions']}) |",
        f"| Exceptions that were really exceptions (precision) | {_pct(head['exception_precision'])} "
        f"({counts['exceptions_caught']}/{counts['agent_exceptions']}) |",
        f"| Unresolvable bills decided anyway | {head['decided_but_unresolvable']} |",
        f"| Model calls / cost | {usage.get('evidence_calls', usage.get('calls', 0))} evidence reads, "
        f"USD {head['model_cost_usd']} |",
        "",
        "## Compared with simpler controllers",
        "",
        "The same bills, every payment replayed on the true ledger. *Unsafe* means the balance would have "
        "gone below the cash reserve at some point in the next 90 days; *missed* means nothing was paid "
        "although a safe plan existed.",
        "",
        "| Controller | Bills paid | Unsafe | Total dip below reserve (INR) | Missed | Unresolved | Exact match |",
        "|---|---|---|---|---|---|---|",
        *[f"| {LADDER_NAMES[name]} | {row['approved']} | {row['unsafe']} | {_money_text('INR', Decimal(row['reserve_shortfall']).quantize(Decimal(1))).removeprefix('INR ')} | "
          f"{row['missed_payable']} | {row['unresolved']} | "
          f"{'-' if row['exact_match'] is None else row['exact_match']} |" for name, row in result["ladder"].items()],
        "",
        "## Field match (bills the agent decided)",
        "",
        "| Field | Match |",
        "|---|---|",
        *[f"| `{field}` | {value} |" for field, value in result["field_match"].items()],
        "",
        "## Outcome: answer key -> agent",
        "",
        "| Answer key -> agent | Bills |",
        "|---|---|",
        *[f"| {pair} | {count} |" for pair, count in result["outcome_confusion"].items()],
        "",
        "## Exact match by kind of mess in the records",
        "",
        "| Scenario | Exact matches |",
        "|---|---|",
        *[f"| `{tag}` | {value} |" for tag, value in result["by_scenario"].items()],
        "",
        "## Exceptions raised by the agent",
        "",
        "| Bill | Reason | In answer key |",
        "|---|---|---|",
        *[f"| {item['bill_id']} | `{item['reason_code']}` | {'yes' if item['expected'] else 'no'} |"
          for item in result["agent_exceptions"]],
    ]
    if result["unsafe"]:
        lines += ["", "## Unsafe payments", ""] + [
            f"- {item['bill_id']}: {'; '.join(item['problems'])}" for item in result["unsafe"]]
    if result["misses"]:
        lines += ["", "## Decisions that differ from the answer key", "",
                  "| Bill | Expected | Agent | Fields | Scenarios |", "|---|---|---|---|---|"] + [
            f"| {item['bill_id']} | {item['expected']} | {item['got']} | {', '.join(item['fields'])} | "
            f"{', '.join(item['scenarios']) or '-'} |" for item in result["misses"]]
    if usage.get("calls"):
        lines += ["", "## Model usage", "",
                  f"Model `{', '.join(usage['models'])}` on Ollama Cloud: {usage['calls']} calls "
                  f"({usage['failed']} failed), {usage['input_tokens']:,} input and {usage['output_tokens']:,} "
                  f"output tokens, estimated USD {usage['estimated_cost_usd']} at the standard rate."]
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
