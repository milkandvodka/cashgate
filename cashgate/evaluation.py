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
from .decision import parse_changes, parse_plan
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


def _replay_against_truth(state: FinancialState, row: dict) -> list[str]:
    """Run the agent's plan through the true ledger; return what went wrong."""
    by_anchor = {stream.anchor_txn_id: stream for stream in state.streams}
    cuts, problems = [], []
    for action, txn_id, amount in parse_changes(row["cost_cuts"]):
        stream = by_anchor.get(txn_id)
        if stream is None or stream.category in state.profile.protected_categories:
            problems.append(f"cost cut {txn_id} is not a permitted recurring cost")
            continue
        cuts.append(CostCut(action=action, txn_id=txn_id, stream_id=stream.stream_id, new_amount=amount))
    result = forecast(state, parse_plan(row["schedule"]), tuple(cuts))
    if result.first_breach is not None:
        problems.append(f"balance {result.first_breach.balance} below reserve "
                        f"{state.minimum_balance} on {result.first_breach.date}")
    if not result.completed:
        problems.append("plan does not pay the bill in full by its due date")
    return problems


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

    field_hits, exact = Counter(), 0
    confusion = Counter()
    unsafe, unreadable, misses = [], [], []
    by_tag = defaultdict(lambda: [0, 0])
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
            state = FinancialState.model_validate_json(
                (truth_dir / "states" / f"{bill_id}.json").read_text(encoding="utf-8"))
            if parse_plan(ours["schedule"]):
                problems = _replay_against_truth(state, ours)
                if problems:
                    unsafe.append({"bill_id": bill_id, "problems": problems})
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
        "exception_precision": round(len(true_positive) / len(flagged), 4) if flagged else 1.0,
        "exception_recall": round(len(true_positive) / len(expected_exceptions), 4) if expected_exceptions else 1.0,
        "unsafe_payments": len(unsafe),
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
        "by_scenario": {tag: f"{hit}/{total}" for tag, (hit, total) in sorted(by_tag.items())},
        "unsafe": unsafe,
        "misses": misses,
        "agent_exceptions": [{"bill_id": bill_id, "reason_code": row["reason_code"],
                              "expected": bill_id in expected_exceptions}
                             for bill_id, row in sorted(flagged.items())],
        "usage": usage,
    }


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
        f"({counts['exact_matches']}/{counts['decision_bills']}) |",
        f"| Payments that would breach the reserve under the true ledger | **{head['unsafe_payments']}** |",
        f"| Exceptions caught (recall) | {_pct(head['exception_recall'])} "
        f"({counts['exceptions_caught']}/{counts['expected_exceptions']}) |",
        f"| Exceptions that were really exceptions (precision) | {_pct(head['exception_precision'])} "
        f"({counts['exceptions_caught']}/{counts['agent_exceptions']}) |",
        f"| Unresolvable bills decided anyway | {head['decided_but_unresolvable']} |",
        f"| Model calls / cost | {usage.get('evidence_calls', usage.get('calls', 0))} evidence reads, "
        f"USD {head['model_cost_usd']} |",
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
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")
