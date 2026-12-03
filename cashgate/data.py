"""Load and validate a payment-run dataset without inferring any decision."""

from __future__ import annotations

import csv
from collections import defaultdict
from dataclasses import dataclass
from datetime import date
from decimal import InvalidOperation
from pathlib import Path
from typing import Callable, TypeVar

from pydantic import ValidationError

from .contracts import (
    Bill,
    BillContext,
    Document,
    EntityProfile,
    ExchangeRate,
    LedgerTxn,
    Message,
    PaymentTerm,
    Record,
)


class DataValidationError(ValueError):
    """An input file violates its schema or relationship contract."""


CSV_MODELS: dict[str, type[Record]] = {
    "bills.csv": Bill,
    "entities.csv": EntityProfile,
    "bank_ledger.csv": LedgerTxn,
    "payment_terms.csv": PaymentTerm,
    "fx_rates.csv": ExchangeRate,
    "correspondence.csv": Message,
    "documents.csv": Document,
}
CSV_HEADERS = {name: tuple(model.model_fields) for name, model in CSV_MODELS.items()}
DOCUMENT_DIR = "documents"
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
T = TypeVar("T", bound=Record)


def _safe_name(value: str) -> bool:
    """A plain file name: no path separators, reserved characters or dot tricks."""
    return (value not in {".", ".."} and not value.endswith((".", " "))
            and not any(char in value for char in '/\\:*?"<>|\r\n\x00'))


def _groups(records: tuple[T, ...], attribute: str) -> dict[str, tuple[T, ...]]:
    grouped: dict[str, list[T]] = defaultdict(list)
    for record in records:
        key = getattr(record, attribute)
        if key is not None:
            grouped[key].append(record)
    return {key: tuple(value) for key, value in grouped.items()}


@dataclass(frozen=True, slots=True)
class Dataset:
    directory: Path
    bills: tuple[Bill, ...]
    profiles: dict[str, EntityProfile]
    events: dict[str, LedgerTxn]
    terms: dict[str, PaymentTerm]
    messages: dict[str, Message]
    documents: dict[str, Document]
    rates: dict[tuple[date, str, str], ExchangeRate]
    events_by_entity: dict[str, tuple[LedgerTxn, ...]]
    terms_by_bill: dict[str, tuple[PaymentTerm, ...]]
    messages_by_entity: dict[str, tuple[Message, ...]]
    documents_by_entity: dict[str, tuple[Document, ...]]
    documents_by_event: dict[str, tuple[Document, ...]]
    document_paths: dict[str, Path]

    def context(self, bill_id: str) -> BillContext:
        """One bill's isolated evidence bundle: its entity's records only."""
        bill = next((row for row in self.bills if row.bill_id == bill_id), None)
        if bill is None:
            raise DataValidationError(f"bills.csv: {bill_id} is not in this dataset")
        profile = self.profiles[bill.entity_id]
        # Correspondence written after the run date cannot inform the run.
        messages = tuple(
            row for row in self.messages_by_entity.get(bill.entity_id, ())
            if row.bill_id in {None, bill_id} and row.sent_at.date() <= bill.run_date)
        documents = tuple(row for row in self.documents_by_entity.get(bill.entity_id, ())
                          if row.bill_id in {None, bill_id})
        return BillContext(
            bill=bill,
            profile=profile,
            events=self.events_by_entity.get(bill.entity_id, ()),
            payment_terms=self.terms_by_bill.get(bill_id, ()),
            messages=messages,
            documents=documents,
            document_paths=tuple(self.document_paths[row.document_id] for row in documents),
            exchange_rates=tuple(row for row in self.rates.values()
                                 if row.to_currency == profile.home_currency),
        )


def _read_table(directory: Path, filename: str, model: type[T], origins: dict[int, tuple[str, int]]) -> tuple[T, ...]:
    rows: list[T] = []
    try:
        with (directory / filename).open("r", encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream, strict=True)
            if tuple(reader.fieldnames or ()) != CSV_HEADERS[filename]:
                raise DataValidationError(f"{filename}: row 1: columns must exactly match the documented header and order")
            for cells in reader:
                row_number = reader.line_num
                if None in cells or any(value is None for value in cells.values()):
                    raise DataValidationError(f"{filename}: row {row_number}: cell count does not match the header")
                try:
                    record = model.model_validate(cells)
                except ValidationError as error:
                    # Only schema field names and error kinds, never original row values.
                    fields = ", ".join(
                        f"{'.'.join(map(str, item['loc'])) or 'record'} ({item['type']})"
                        for item in error.errors(include_input=False, include_context=False)[:4]
                    )
                    raise DataValidationError(f"{filename}: row {row_number}: invalid {fields}") from None
                except (InvalidOperation, OverflowError):
                    raise DataValidationError(f"{filename}: row {row_number}: decimal magnitude or precision is unsupported") from None
                rows.append(record)
                origins[id(record)] = (filename, row_number)
    except (OSError, UnicodeError, csv.Error):
        raise DataValidationError(f"{filename}: cannot read a valid UTF-8 CSV file") from None
    return tuple(rows)


def load_dataset(dataset_dir: Path) -> Dataset:
    """Read the seven CSVs and the scanned documents; reject malformed inputs."""
    directory = Path(dataset_dir).resolve()
    origins: dict[int, tuple[str, int]] = {}
    tables = {name: _read_table(directory, name, model, origins) for name, model in CSV_MODELS.items()}

    def fail(record: Record, field: str, reason: str) -> None:
        filename, line = origins[id(record)]
        raise DataValidationError(f"{filename}: row {line}: {field} {reason}")

    def index(records: tuple[T, ...], key: Callable[[T], object], field: str) -> dict:
        result = {}
        for record in records:
            identity = key(record)
            if identity in result:
                fail(record, field, "is duplicated")
            result[identity] = record
        return result

    bills = tables["bills.csv"]
    by_bill = index(bills, lambda row: row.bill_id, "bill_id")
    for bill in bills:
        # A bill id names its audit file, so it must be a plain file name.
        if not _safe_name(bill.bill_id):
            fail(bill, "bill_id", "is not a safe local filename")
    profiles = index(tables["entities.csv"], lambda row: row.entity_id, "entity_id")
    events = index(tables["bank_ledger.csv"], lambda row: row.txn_id, "txn_id")
    terms = index(tables["payment_terms.csv"], lambda row: row.term_id, "term_id")
    messages = index(tables["correspondence.csv"], lambda row: row.message_id, "message_id")
    documents = index(tables["documents.csv"], lambda row: row.document_id, "document_id")
    rates = index(tables["fx_rates.csv"], lambda row: (row.rate_date, row.from_currency, row.to_currency), "dated currency pair")

    for record in (*by_bill.values(), *events.values(), *messages.values(), *documents.values()):
        if record.entity_id not in profiles:
            fail(record, "entity_id", "does not resolve to an entity")

    for record in (*messages.values(), *documents.values()):
        if record.bill_id is not None:
            bill = by_bill.get(record.bill_id)
            if bill is None or bill.entity_id != record.entity_id:
                fail(record, "bill_id", "does not resolve to the same entity")
        if record.related_txn_id is not None:
            event = events.get(record.related_txn_id)
            if event is None or event.entity_id != record.entity_id:
                fail(record, "related_txn_id", "does not resolve to the same entity")

    for event in events.values():
        if event.linked_txn_id is not None:
            linked = events.get(event.linked_txn_id)
            if linked is None or linked.entity_id != event.entity_id:
                fail(event, "linked_txn_id", "does not resolve to the same entity")
            if linked.txn_id == event.txn_id:
                fail(event, "linked_txn_id", "must not reference itself")
        home_currency = profiles[event.entity_id].home_currency
        if event.direction != "non_cash" and event.currency != home_currency and event.settlement_date is not None:
            if (event.settlement_date, event.currency, home_currency) not in rates:
                fail(event, "currency", "has no exact settlement-date directed exchange rate")

    # Each linked chain is visited once, avoiding recursion limits on valid history.
    checked: set[str] = set()
    for event in events.values():
        path: set[str] = set()
        current = event
        while current.txn_id not in checked:
            if current.txn_id in path:
                fail(current, "linked_txn_id", "forms a lifecycle cycle")
            path.add(current.txn_id)
            if current.linked_txn_id is None:
                break
            current = events[current.linked_txn_id]
        checked.update(path)

    terms_by_bill = _groups(tuple(terms.values()), "bill_id")
    for term in terms.values():
        bill = by_bill.get(term.bill_id)
        if bill is None:
            fail(term, "bill_id", "does not resolve to a bill")
        if term.first_due_date < bill.run_date:
            fail(term, "first_due_date", "precedes run_date")
        if term.total_payable != bill.amount_due + term.financing_fee:
            fail(term, "total_payable", "differs from amount_due plus financing_fee")
        # Terms may exceed the approved methods, due date or horizon. The
        # decision engine rejects those candidates; the file itself is valid.
    for bill in bills:
        if not 1 <= len(terms_by_bill.get(bill.bill_id, ())) <= 4:
            fail(bill, "payment terms", "must contain one to four vendor terms")

    document_paths = {}
    document_dir = (directory / DOCUMENT_DIR).resolve()
    if documents and not document_dir.is_relative_to(directory):
        raise DataValidationError("documents.csv: document directory escapes the dataset directory")
    for document in documents.values():
        document_id = document.document_id
        if not _safe_name(document_id):
            fail(document, "document_id", "is not a safe local filename")
        try:
            path = (document_dir / f"{document_id}.png").resolve()
            if not path.is_relative_to(document_dir):
                fail(document, "document_id", "resolves outside the document directory")
            with path.open("rb") as stream:
                prefix = stream.read(9)
            if len(prefix) <= 8 or prefix[:8] != PNG_SIGNATURE:
                fail(document, "document_id", "does not resolve to a nonempty PNG")
        except OSError:
            fail(document, "document_id", "does not resolve to a readable local PNG")
        document_paths[document_id] = path

    documents_by_event = _groups(tuple(documents.values()), "related_txn_id")
    for event in events.values():
        if event.amount is None and not documents_by_event.get(event.txn_id):
            fail(event, "amount", "is blank without a linked scanned document")

    return Dataset(
        directory=directory,
        bills=bills,
        profiles=profiles,
        events=events,
        terms=terms,
        messages=messages,
        documents=documents,
        rates=rates,
        events_by_entity=_groups(tuple(events.values()), "entity_id"),
        terms_by_bill=terms_by_bill,
        messages_by_entity=_groups(tuple(messages.values()), "entity_id"),
        documents_by_entity=_groups(tuple(documents.values()), "entity_id"),
        documents_by_event=documents_by_event,
        document_paths=document_paths,
    )


def summarize_dataset(dataset: Dataset) -> dict[str, object]:
    """Structural counts and the amounts that only a scanned document can supply."""
    return {
        "dataset": str(dataset.directory),
        "counts": {
            "bills": len(dataset.bills),
            "entities": len(dataset.profiles),
            "ledger_transactions": len(dataset.events),
            "payment_terms": len(dataset.terms),
            "fx_rates": len(dataset.rates),
            "correspondence": len(dataset.messages),
            "documents": len(dataset.documents),
        },
        "currencies": sorted({profile.home_currency for profile in dataset.profiles.values()}),
        "amounts_only_in_documents": [
            {"txn_id": event.txn_id,
             "document_ids": [doc.document_id for doc in dataset.documents_by_event[event.txn_id]]}
            for event in dataset.events.values() if event.amount is None
        ],
    }
