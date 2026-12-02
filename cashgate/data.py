"""Load and inspect participant inputs without inferring financial answers."""

from __future__ import annotations

import csv
from collections import defaultdict
from dataclasses import dataclass
from datetime import date
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Callable, TypeVar

from pydantic import ValidationError

from .contracts import (
    BILL_COLUMNS,
    ExchangeRate,
    LedgerTxn,
    EntityProfile,
    Document,
    Message,
    OutputTemplateRow,
    Payment,
    PaymentTerm,
    Record,
    Bill,
    BillContext,
    SampleRow,
)


class DataValidationError(ValueError):
    """A participant input violates its schema or relationship contract."""


CSV_MODELS: dict[str, type[Record]] = {
    "bills.csv": Bill,
    "sample_requests.csv": SampleRow,
    "financial_profiles.csv": EntityProfile,
    "financial_events.csv": LedgerTxn,
    "request_payment_options.csv": PaymentTerm,
    "exchange_rates.csv": ExchangeRate,
    "messages.csv": Message,
    "documents.csv": Document,
    "output.csv": OutputTemplateRow,
}
CSV_HEADERS = {name: tuple(model.model_fields) for name, model in CSV_MODELS.items()}
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
T = TypeVar("T", bound=Record)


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
    sample_requests: tuple[Bill, ...]
    profiles: dict[str, EntityProfile]
    events: dict[str, LedgerTxn]
    options: dict[str, PaymentTerm]
    messages: dict[str, Message]
    documents: dict[str, Document]
    rates: dict[tuple[date, str, str], ExchangeRate]
    events_by_entity: dict[str, tuple[LedgerTxn, ...]]
    terms_by_request: dict[str, tuple[PaymentTerm, ...]]
    messages_by_entity: dict[str, tuple[Message, ...]]
    messages_by_request: dict[str, tuple[Message, ...]]
    messages_by_event: dict[str, tuple[Message, ...]]
    documents_by_entity: dict[str, tuple[Document, ...]]
    documents_by_request: dict[str, tuple[Document, ...]]
    documents_by_event: dict[str, tuple[Document, ...]]
    document_paths: dict[str, Path]
    template_request_ids: tuple[str, ...]

    def context(self, bill_id: str, include_samples: bool = False) -> BillContext:
        """Return an isolated bill bundle. Sample answers never enter Dataset."""
        choices = self.bills + self.sample_requests if include_samples else self.bills
        bill = next((row for row in choices if row.bill_id == bill_id), None)
        if bill is None:
            raise DataValidationError("bills.csv: bill_id is unavailable in the selected input set")
        profile = self.profiles[bill.entity_id]
        messages = tuple(
            row for row in self.messages_by_entity.get(bill.entity_id, ())
            if row.bill_id in {None, bill_id} and row.sent_at.date() <= bill.run_date
        )
        documents = tuple(row for row in self.documents_by_entity.get(bill.entity_id, ()) if row.bill_id in {None, bill_id})
        return BillContext(
            bill=bill,
            profile=profile,
            events=self.events_by_entity.get(bill.entity_id, ()),
            payment_terms=self.terms_by_request.get(bill_id, ()),
            messages=messages,
            documents=documents,
            document_paths=tuple(self.document_paths[row.document_id] for row in documents),
            exchange_rates=tuple(row for row in self.rates.values() if row.to_currency == profile.home_currency),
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


def _sample_shape(row: SampleRow) -> None:
    """Check label syntax only; financial sample comparison belongs to evaluation."""
    if row.safe_to_pay_today > row.amount_due:
        raise ValueError("sample safe_to_pay_today exceeds amount_due")
    if row.schedule != "none":
        payments = []
        for part in row.schedule.split("|"):
            payment_date, amount = part.split(":")
            payments.append(Payment(date=payment_date, amount=amount))
        if [payment.date for payment in payments] != sorted(payment.date for payment in payments):
            raise ValueError("sample schedule is not chronological")
    if row.cost_cuts != "none":
        changes = row.cost_cuts.split("|")
        if len(changes) > 3:
            raise ValueError("sample cost_cuts has more than three actions")
        seen = set()
        for change in changes:
            parts = change.split(":")
            if len(parts) == 2 and parts[0] == "pause":
                pass
            elif len(parts) == 3 and parts[0] == "reduce_to":
                amount = Decimal(parts[2])
                if not amount.is_finite() or amount < 0:
                    raise ValueError("sample reduction amount is invalid")
            else:
                raise ValueError("sample spending action has invalid syntax")
            if not parts[1].strip() or parts[1] in seen:
                raise ValueError("sample spending action target is empty or repeated")
            seen.add(parts[1])


def load_dataset(dataset_dir: Path) -> Dataset:
    """Read the nine documented CSVs and local documents; reject malformed inputs."""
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
    samples = []
    for sample in tables["sample_requests.csv"]:
        try:
            _sample_shape(sample)
        except (ValueError, InvalidOperation):
            fail(sample, "output fields", "contain invalid sample-label syntax")
        # Construct the input-only type; never retain a SampleRow in the dataset.
        bill = Bill.model_validate({name: getattr(sample, name) for name in BILL_COLUMNS})
        origins[id(bill)] = origins[id(sample)]
        samples.append(bill)
    sample_requests = tuple(samples)
    all_requests = index(bills + sample_requests, lambda row: row.bill_id, "bill_id")
    profiles = index(tables["financial_profiles.csv"], lambda row: row.entity_id, "entity_id")
    events = index(tables["financial_events.csv"], lambda row: row.txn_id, "txn_id")
    options = index(tables["request_payment_options.csv"], lambda row: row.term_id, "term_id")
    messages = index(tables["messages.csv"], lambda row: row.message_id, "message_id")
    documents = index(tables["documents.csv"], lambda row: row.document_id, "document_id")
    rates = index(tables["exchange_rates.csv"], lambda row: (row.rate_date, row.from_currency, row.to_currency), "dated currency pair")
    template = index(tables["output.csv"], lambda row: row.bill_id, "bill_id")
    if set(template) != {row.bill_id for row in bills}:
        raise DataValidationError("output.csv: bill_id coverage must exactly match bills.csv")

    for record in (*all_requests.values(), *events.values(), *messages.values(), *documents.values()):
        if record.entity_id not in profiles:
            fail(record, "entity_id", "does not resolve to a financial profile")

    for record in (*messages.values(), *documents.values()):
        if record.bill_id is not None:
            bill = all_requests.get(record.bill_id)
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

    terms_by_request = _groups(tuple(options.values()), "bill_id")
    for option in options.values():
        bill = all_requests.get(option.bill_id)
        if bill is None:
            fail(option, "bill_id", "does not resolve to a supplied bill")
        if option.first_due_date < bill.run_date:
            fail(option, "first_due_date", "precedes run_date")
        if option.total_payable != bill.amount_due + option.financing_fee:
            fail(option, "total_payable", "differs from amount_due plus financing_fee")
        # Offered terms may exceed preferences, deadline, or horizon. The later
        # decision engine must reject those candidates, not reject the input file.
    for bill in all_requests.values():
        if not 2 <= len(terms_by_request.get(bill.bill_id, ())) <= 4:
            fail(bill, "payment options", "must contain two to four supplied offers")

    document_paths = {}
    media_directory = (directory / "media" / "documents").resolve()
    if documents and not media_directory.is_relative_to(directory):
        raise DataValidationError("documents.csv: media directory escapes the dataset directory")
    for image in documents.values():
        document_id = image.document_id
        if document_id in {".", ".."} or any(char in document_id for char in '/\\:*?"<>|\r\n\x00') or document_id.endswith((".", " ")):
            fail(image, "document_id", "is not a safe local filename")
        try:
            path = (media_directory / f"{document_id}.png").resolve()
            if not path.is_relative_to(media_directory):
                fail(image, "document_id", "resolves outside the media directory")
            with path.open("rb") as stream:
                prefix = stream.read(9)
            if len(prefix) <= 8 or prefix[:8] != PNG_SIGNATURE:
                fail(image, "document_id", "does not resolve to a nonempty PNG")
        except OSError:
            fail(image, "document_id", "does not resolve to a readable local PNG")
        document_paths[document_id] = path

    documents_by_event = _groups(tuple(documents.values()), "related_txn_id")
    for event in events.values():
        if event.amount is None and not documents_by_event.get(event.txn_id):
            fail(event, "amount", "is blank without a linked image")

    return Dataset(
        directory=directory,
        bills=bills,
        sample_requests=sample_requests,
        profiles=profiles,
        events=events,
        options=options,
        messages=messages,
        documents=documents,
        rates=rates,
        events_by_entity=_groups(tuple(events.values()), "entity_id"),
        terms_by_request=terms_by_request,
        messages_by_entity=_groups(tuple(messages.values()), "entity_id"),
        messages_by_request=_groups(tuple(messages.values()), "bill_id"),
        messages_by_event=_groups(tuple(messages.values()), "related_txn_id"),
        documents_by_entity=_groups(tuple(documents.values()), "entity_id"),
        documents_by_request=_groups(tuple(documents.values()), "bill_id"),
        documents_by_event=documents_by_event,
        document_paths=document_paths,
        template_request_ids=tuple(template),
    )


def summarize_dataset(dataset: Dataset) -> dict[str, object]:
    """Return structural observations and unresolved media amounts, never predictions."""
    return {
        "dataset": str(dataset.directory),
        "counts": {
            "bills.csv": len(dataset.bills),
            "sample_requests.csv": len(dataset.sample_requests),
            "financial_profiles.csv": len(dataset.profiles),
            "financial_events.csv": len(dataset.events),
            "request_payment_options.csv": len(dataset.options),
            "exchange_rates.csv": len(dataset.rates),
            "messages.csv": len(dataset.messages),
            "documents.csv": len(dataset.documents),
            "output.csv": len(dataset.template_request_ids),
        },
        "currencies": sorted({profile.home_currency for profile in dataset.profiles.values()}),
        "unresolved_amounts": [
            {"txn_id": event.txn_id, "image_ids": [image.document_id for image in dataset.documents_by_event[event.txn_id]]}
            for event in dataset.events.values() if event.amount is None
        ],
        "media_files": [{"document_id": key, "path": str(path)} for key, path in dataset.document_paths.items()],
    }
