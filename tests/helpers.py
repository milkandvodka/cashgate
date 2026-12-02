"""Tiny on-disk datasets for loader, pipeline and evaluation tests."""

from __future__ import annotations

import csv
from pathlib import Path

from cashgate.data import CSV_HEADERS

RUN_DATE = "2026-12-01"


def ledger_row(txn_id: str, **fields) -> dict:
    row = {
        "txn_id": txn_id, "entity_id": "ent_1", "txn_type": "expense",
        "description": "office rent", "category": "rent", "direction": "debit",
        "amount": "40000.00", "currency": "INR", "txn_date": "2026-11-05",
        "settlement_date": "2026-11-05", "status": "settled", "linked_txn_id": "",
        "flexibility": "fixed", "minimum_allowed_amount": "",
    }
    return row | fields


def base_tables() -> dict[str, list[dict]]:
    """One entity with monthly rent, weekly receipts and one bill under review."""
    ledger = [ledger_row(f"rent_{month}", txn_date=f"2026-{month:02d}-05",
                         settlement_date=f"2026-{month:02d}-05") for month in (8, 9, 10, 11)]
    ledger += [ledger_row(f"rcpt_{index}", txn_type="income", description="card settlements",
                          category="sales_settlement", direction="credit", amount="30000.00",
                          txn_date=day, settlement_date=day)
               for index, day in enumerate(("2026-11-02", "2026-11-09", "2026-11-16",
                                            "2026-11-23", "2026-11-30"))]
    return {
        "bills.csv": [{
            "bill_id": "bill_1", "entity_id": "ent_1", "run_date": RUN_DATE,
            "bill_type": "inventory", "amount_due": "50000.00", "due_date": "2026-12-20",
            "part_payment_allowed": "true",
            "bill_text": "Invoice INV-77 from Kaveri Traders for packaging stock.",
        }],
        "entities.csv": [{
            "entity_id": "ent_1", "home_currency": "INR", "cash_balance": "250000.00",
            "cash_reserve": "100000.00", "priorities": "protect_payroll",
            "protected_categories": "rent|payroll", "reducible_categories": "",
            "pausable_categories": "", "approved_methods": "full_payment|installments",
            "max_installments": "3",
        }],
        "bank_ledger.csv": ledger,
        "payment_terms.csv": [{
            "term_id": "term_1", "bill_id": "bill_1", "method": "full_payment",
            "installment_amount": "50000.00", "installment_count": "1",
            "first_due_date": RUN_DATE, "interval_days": "", "financing_fee": "0.00",
            "total_payable": "50000.00",
        }],
        "fx_rates.csv": [],
        "correspondence.csv": [],
        "documents.csv": [],
    }


def write_dataset(directory: Path, tables: dict[str, list[dict]] | None = None) -> Path:
    tables = base_tables() if tables is None else tables
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "documents").mkdir(exist_ok=True)
    for name, header in CSV_HEADERS.items():
        with (directory / name).open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=header)
            writer.writeheader()
            writer.writerows(tables.get(name, []))
    return directory
