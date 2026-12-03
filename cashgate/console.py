"""Build the single-file payment-run console.

One self-contained HTML page with the run embedded as JSON: no server, no
network, so it opens from disk and publishes as-is to GitHub Pages.
"""

from __future__ import annotations

import base64
import csv
import json
import re
from pathlib import Path

from .data import load_dataset

TEMPLATE = Path(__file__).with_name("console.html")
VENDOR = re.compile(r" from (.+?) for ")


def _rows(path: Path) -> dict[str, dict]:
    if not path.is_file():
        return {}
    with path.open(encoding="utf-8", newline="") as stream:
        return {row["bill_id"]: row for row in csv.DictReader(stream)}


def _schedule(text: str) -> list[list[str]]:
    return [] if text in {"", "none"} else [part.split(":") for part in text.split("|")]


def build_console(data_dir: Path, out_dir: Path, target: Path, repo_url: str = "", label: str = "",
                  links: tuple[tuple[str, str], ...] = ()) -> Path:
    dataset = load_dataset(data_dir)
    out_dir, target = Path(out_dir), Path(target)
    decided, flagged = _rows(out_dir / "payment_run.csv"), _rows(out_dir / "exceptions.csv")
    report_path = out_dir / "report.json"
    report = json.loads(report_path.read_text(encoding="utf-8")) if report_path.is_file() else None
    documents: dict[str, str] = {}
    bills = []
    for bill in dataset.bills:
        audit = json.loads((out_dir / "audit" / f"{bill.bill_id}.json").read_text(encoding="utf-8"))
        context = dataset.context(bill.bill_id)
        row, exception = decided.get(bill.bill_id), flagged.get(bill.bill_id)
        for document in context.documents:
            if document.document_id not in documents:
                encoded = base64.b64encode(dataset.document_paths[document.document_id].read_bytes()).decode()
                documents[document.document_id] = "data:image/png;base64," + encoded
        vendor = VENDOR.search(bill.bill_text)
        bills.append({
            "id": bill.bill_id, "entity": bill.entity_id, "vendor": vendor.group(1) if vendor else "",
            "text": bill.bill_text, "type": bill.bill_type,
            "run_date": bill.run_date.isoformat(), "due_date": bill.due_date.isoformat(),
            "amount": str(bill.amount_due), "part_allowed": bill.part_payment_allowed,
            "reserve": audit["cash_state"]["cash_reserve"], "opening": audit["cash_state"]["opening_balance"],
            "outcome": row["outcome"] if row else "exception",
            "method": row["payment_method"] if row else None,
            "schedule": _schedule(row["schedule"]) if row else [],
            "safe_today": row["safe_to_pay_today"] if row else None,
            "earliest": (row["earliest_full_payment_date"] or None) if row else None,
            "cuts": [] if not row or row["cost_cuts"] == "none" else row["cost_cuts"].split("|"),
            "rationale": row["rationale"] if row else None,
            "exception": exception,
            "baseline": audit.get("baseline", {}).get("daily_low"),
            "plan": audit.get("chosen_plan", {}).get("daily_low"),
            "claims": audit["evidence"]["claims_accepted"],
            "read_by_model": audit["evidence"]["read_by_model"],
            "notes": [issue for issue in audit["issues"] if issue["code"] != "pending_credit_excluded"],
            "messages": [{"channel": message.channel, "sent_at": message.sent_at.isoformat(),
                          "body": message.body, "txn": message.related_txn_id} for message in context.messages],
            "documents": [document.document_id for document in context.documents],
            "recurring": audit["cash_state"]["recurring"],
            "one_off": audit["cash_state"]["one_off"],
        })
    payload = {"report": report, "bills": bills, "documents": documents, "repo_url": repo_url,
               "label": label, "links": [{"label": text, "href": href} for text, href in links]}
    # Every "<" becomes a JSON unicode escape, so no text inside the data can
    # close the script element.
    data = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(TEMPLATE.read_text(encoding="utf-8").replace("__RUN_DATA__", data),
                      encoding="utf-8", newline="\n")
    return target
