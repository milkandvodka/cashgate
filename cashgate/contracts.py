"""Validated input boundaries and typed handoff records; no financial decisions."""

from __future__ import annotations

import re
from datetime import date, datetime
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Annotated, Literal, Self

from pydantic import (
    AfterValidator,
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    model_validator,
)


def _decimal(value: object) -> Decimal:
    if isinstance(value, (float, bool)) or not isinstance(value, (str, int, Decimal)):
        raise ValueError("money must be a decimal string, Decimal, or exact integer")
    try:
        result = Decimal(value)
    except (InvalidOperation, ValueError):
        raise ValueError("invalid decimal") from None
    if not result.is_finite():
        raise ValueError("decimal must be finite")
    return result


def _date(value: object) -> date:
    if type(value) is date:
        return value
    if not isinstance(value, str) or not re.fullmatch(r"\d{4}-\d{2}-\d{2}", value):
        raise ValueError("date must use YYYY-MM-DD")
    try:
        return date.fromisoformat(value)
    except ValueError:
        raise ValueError("invalid calendar date") from None


def _timestamp(value: object) -> datetime:
    if isinstance(value, str):
        if not re.match(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}", value):
            raise ValueError("timestamp must use ISO-8601 with a timezone")
        try:
            value = datetime.fromisoformat(value)
        except ValueError:
            raise ValueError("invalid ISO-8601 timestamp") from None
    if not isinstance(value, datetime) or value.utcoffset() is None:
        raise ValueError("timestamp must include a timezone")
    return value


def _integer(value: object) -> int:
    if type(value) is int:
        return value
    if isinstance(value, str) and re.fullmatch(r"[0-9]+", value):
        return int(value)
    raise ValueError("integer must contain decimal digits")


def _boolean(value: object) -> bool:
    if type(value) is bool:
        return value
    if isinstance(value, str) and value.lower() in {"true", "false"}:
        return value.lower() == "true"
    raise ValueError("boolean must be true or false")


def _nonblank(value: str) -> str:
    if not value.strip():
        raise ValueError("text must not be blank")
    return value


def _pipe_set(value: object) -> object:
    if not isinstance(value, str):
        return value
    if value == "":
        return frozenset()
    parts = value.split("|")
    if any(not part.strip() for part in parts):
        raise ValueError("pipe-separated values must not contain blank entries")
    return frozenset(parts)


def _optional(value: object) -> object:
    return None if value == "" else value


Text = Annotated[str, AfterValidator(_nonblank)]
Money = Annotated[Decimal, BeforeValidator(_decimal)]
PositiveMoney = Annotated[Money, Field(gt=0)]
NonnegativeMoney = Annotated[Money, Field(ge=0)]
ISODate = Annotated[date, BeforeValidator(_date)]
ISOTimestamp = Annotated[datetime, BeforeValidator(_timestamp)]
PositiveInt = Annotated[int, BeforeValidator(_integer), Field(gt=0)]
NonnegativeInt = Annotated[int, BeforeValidator(_integer), Field(ge=0)]
CSVBool = Annotated[bool, BeforeValidator(_boolean)]
OptionalText = Annotated[Text | None, BeforeValidator(_optional)]
OptionalDate = Annotated[ISODate | None, BeforeValidator(_optional)]
OptionalMoney = Annotated[PositiveMoney | None, BeforeValidator(_optional)]
OptionalFloor = Annotated[NonnegativeMoney | None, BeforeValidator(_optional)]
OptionalInt = Annotated[PositiveInt | None, BeforeValidator(_optional)]
TextSet = Annotated[frozenset[Text], BeforeValidator(_pipe_set)]

Currency = Literal["INR", "ZAR", "IDR", "USD", "EUR"]
PaymentMethod = Literal["full_payment", "partial_payment", "installments", "deferred", "no_payment"]
AcceptedMethod = Literal["full_payment", "partial_payment", "installments"]
Outcome = Literal["pay_now", "pay_with_plan", "pay_later", "hold"]
EventStatus = Literal["cancelled", "failed", "pending", "scheduled", "settled", "unrealized"]
Flexibility = Literal["fixed", "reducible", "pausable", "reducible_or_pausable"]
Direction = Literal["credit", "debit", "non_cash"]
CashDirection = Literal["credit", "debit"]


class Record(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)


class Bill(Record):
    bill_id: Text
    entity_id: Text
    run_date: ISODate
    bill_type: Literal["purchase", "travel", "education", "family_transfer", "debt_repayment", "investment", "housing", "emergency_expense", "other"]
    amount_due: PositiveMoney
    due_date: ISODate
    part_payment_allowed: CSVBool
    bill_text: Text

    @model_validator(mode="after")
    def validate_dates(self) -> Self:
        if self.due_date < self.run_date:
            raise ValueError("due_date precedes run_date")
        if self.amount_due != self.amount_due.quantize(Decimal("0.01")):
            raise ValueError("amount_due requires finer than cent payment precision")
        return self


class EntityProfile(Record):
    entity_id: Text
    home_currency: Currency
    cash_balance: NonnegativeMoney
    cash_reserve: NonnegativeMoney
    priorities: TextSet
    protected_categories: TextSet
    reducible_categories: TextSet
    pausable_categories: TextSet
    approved_methods: Annotated[frozenset[AcceptedMethod], BeforeValidator(_pipe_set), Field(min_length=1)]
    max_installments: OptionalInt

    @model_validator(mode="after")
    def validate_installment_preference(self) -> Self:
        accepts = "installments" in self.approved_methods
        if accepts != (self.max_installments is not None):
            raise ValueError("max_installments must be present exactly when installments are accepted")
        return self


class LedgerTxn(Record):
    txn_id: Text
    entity_id: Text
    txn_type: Literal["debt_payment", "expense", "income", "investment_purchase", "investment_sale", "investment_valuation", "refund", "subscription"]
    description: Text
    category: Text
    direction: Direction
    amount: OptionalMoney
    currency: Currency
    txn_date: ISODate
    settlement_date: OptionalDate
    status: EventStatus
    linked_txn_id: OptionalText
    flexibility: Flexibility
    minimum_allowed_amount: OptionalFloor

    @model_validator(mode="after")
    def validate_cash_and_floor(self) -> Self:
        if self.direction != "non_cash" and self.status in {"settled", "pending", "scheduled"} and self.settlement_date is None:
            raise ValueError("settlement_date is required for a resolved cash event")
        if self.status == "unrealized" and self.direction != "non_cash":
            raise ValueError("unrealized events must be non_cash")
        if self.flexibility in {"reducible", "reducible_or_pausable"} and self.minimum_allowed_amount is None:
            raise ValueError("minimum_allowed_amount is required for reducible events")
        if self.amount is not None and self.minimum_allowed_amount is not None and self.minimum_allowed_amount > self.amount:
            raise ValueError("minimum_allowed_amount exceeds amount")
        return self


class PaymentTerm(Record):
    term_id: Text
    bill_id: Text
    method: Literal["full_payment", "installments"]
    installment_amount: PositiveMoney
    installment_count: PositiveInt
    first_due_date: ISODate
    interval_days: OptionalInt
    financing_fee: NonnegativeMoney
    total_payable: PositiveMoney

    @model_validator(mode="after")
    def validate_schedule(self) -> Self:
        if self.method == "full_payment":
            if self.installment_count != 1 or self.interval_days is not None:
                raise ValueError("full_payment requires one payment and no interval")
        elif self.interval_days is None:
            raise ValueError("installments require interval_days")
        if self.installment_amount * self.installment_count != self.total_payable:
            raise ValueError("installment_amount times installment_count differs from total_payable")
        if any(amount != amount.quantize(Decimal("0.01")) for amount in (self.installment_amount, self.financing_fee, self.total_payable)):
            raise ValueError("payment option requires finer than cent payment precision")
        return self


class ExchangeRate(Record):
    rate_date: ISODate
    from_currency: Currency
    to_currency: Currency
    rate: PositiveMoney


class Message(Record):
    message_id: Text
    entity_id: Text
    bill_id: OptionalText
    related_txn_id: OptionalText
    sent_at: ISOTimestamp
    channel: Text
    body: Text


class Document(Record):
    document_id: Text
    entity_id: Text
    bill_id: OptionalText
    related_txn_id: OptionalText


OUTPUT_COLUMNS = (
    "bill_id", "safe_to_pay_today", "outcome", "payment_method",
    "schedule", "earliest_full_payment_date", "cost_cuts", "rationale",
)
BILL_COLUMNS = tuple(Bill.model_fields)


class SampleRow(Bill):
    """Evaluator-only boundary. Dataset construction immediately discards labels."""

    safe_to_pay_today: NonnegativeMoney
    outcome: Outcome
    payment_method: PaymentMethod
    schedule: Text
    earliest_full_payment_date: OptionalDate
    cost_cuts: Text
    rationale: Text


class OutputTemplateRow(Record):
    bill_id: Text
    safe_to_pay_today: Literal[""]
    outcome: Literal[""]
    payment_method: Literal[""]
    schedule: Literal[""]
    earliest_full_payment_date: Literal[""]
    cost_cuts: Literal[""]
    rationale: Literal[""]


class BillContext(Record):
    bill: Bill
    profile: EntityProfile
    events: tuple[LedgerTxn, ...]
    payment_terms: tuple[PaymentTerm, ...]
    messages: tuple[Message, ...]
    documents: tuple[Document, ...]
    document_paths: tuple[Path, ...]
    exchange_rates: tuple[ExchangeRate, ...]


class SourceRef(Record):
    kind: Literal["message", "image", "bill", "event"]
    id: Text
    locator: OptionalText = None
    excerpt: Text


class Cadence(Record):
    kind: Literal["calendar_month", "fixed_days"]
    day_of_month: Annotated[int | None, Field(ge=1, le=31)] = None
    interval_days: OptionalInt = None
    anchor_date: ISODate

    @model_validator(mode="after")
    def validate_cadence(self) -> Self:
        if self.kind == "calendar_month":
            valid = self.day_of_month is not None and self.interval_days is None
        else:
            valid = self.interval_days is not None and self.day_of_month is None
        if not valid:
            raise ValueError("cadence requires exactly its matching day or interval field")
        return self


class EvidenceClaim(Record):
    claim_id: Text
    entity_id: Text
    source_refs: Annotated[tuple[SourceRef, ...], Field(min_length=1)]
    target_txn_ids: tuple[Text, ...] = ()
    target_stream_refs: tuple[Text, ...] = ()
    scope: Literal["event", "stream", "bill", "profile"]
    fact_type: Literal["amount", "settlement_date", "status", "recurrence", "income_change", "obligation", "preference", "duplicate", "receipt_amount"]
    operation: Literal["confirm", "amend", "cancel", "delay", "settle", "clarify"]
    observed_at: ISOTimestamp | None = None
    effective_from: OptionalDate = None
    effective_until: OptionalDate = None
    amount: OptionalMoney = None
    minimum_amount: OptionalFloor = None
    currency: Currency | None = None
    settlement_date: OptionalDate = None
    status: EventStatus | None = None
    cadence: Cadence | None = None
    category: OptionalText = None
    source_identity: OptionalText = None
    preference_field: Literal["protected_categories", "reducible_categories", "pausable_categories", "approved_methods", "max_installments", "priorities"] | None = None
    preference_values: tuple[Text, ...] = ()
    confidence: Literal["high", "medium", "low"]
    ambiguity: OptionalText = None

    @model_validator(mode="after")
    def validate_fact(self) -> Self:
        if (self.amount is not None or self.minimum_amount is not None) and self.currency is None:
            raise ValueError("monetary claims require currency")
        if self.effective_from and self.effective_until and self.effective_until < self.effective_from:
            raise ValueError("claim effective_until precedes effective_from")
        required = {"amount": self.amount, "receipt_amount": self.amount, "settlement_date": self.settlement_date, "status": self.status, "recurrence": self.cadence, "preference": self.preference_field}
        if self.fact_type in required and required[self.fact_type] is None and self.ambiguity is None:
            raise ValueError("claim is missing its required fact value or explicit ambiguity")
        return self


class RecurringStream(Record):
    stream_id: Text
    entity_id: Text
    direction: CashDirection
    category: Text
    source_identity: Text
    anchor_txn_id: OptionalText
    source_txn_ids: tuple[Text, ...]
    claim_ids: tuple[Text, ...]
    amount: PositiveMoney
    cadence: Cadence
    active_from: ISODate
    active_until: OptionalDate
    protected: bool
    flexibility: Flexibility
    minimum_allowed_amount: OptionalFloor
    # expense_mean_latest3 is the frozen variable-expense basis. architecture.md
    # section 5 marks the estimator a revisable design assumption and PLAN.md
    # section 3C requires measuring it; the measurement is recorded in the shared
    # transcript. expense_max_latest3 stays listed so an earlier trace still parses.
    amount_basis: Literal["confirmed", "fixed_history", "expense_mean_latest3", "expense_max_latest3", "income_min_latest3"]
    certainty: Literal["confirmed", "supported_recurrence"]


class CashFlow(Record):
    flow_id: Text
    entity_id: Text
    date: ISODate
    direction: CashDirection
    amount: PositiveMoney
    kind: Literal["ordinary", "purchase"]
    source_txn_ids: tuple[Text, ...]
    claim_ids: tuple[Text, ...]
    stream_id: OptionalText
    cycle_key: OptionalText
    description: Text


class StateIssue(Record):
    code: Text
    message: Text
    source_refs: tuple[Text, ...]
    blocking: bool


class FinancialState(Record):
    bill: Bill
    profile: EntityProfile
    as_of: ISODate
    horizon_end: ISODate
    opening_balance: Money
    minimum_balance: NonnegativeMoney
    streams: tuple[RecurringStream, ...]
    explicit_flows: tuple[CashFlow, ...]
    payment_terms: tuple[PaymentTerm, ...]
    accepted_claims: tuple[EvidenceClaim, ...]
    issues: tuple[StateIssue, ...]
    policy_version: Text
    input_fingerprint: Text


class Payment(Record):
    date: ISODate
    amount: PositiveMoney


class CostCut(Record):
    action: Literal["pause", "reduce_to"]
    txn_id: Text
    stream_id: Text
    new_amount: OptionalFloor = None

    @model_validator(mode="after")
    def validate_action(self) -> Self:
        if (self.action == "reduce_to") != (self.new_amount is not None):
            raise ValueError("new_amount must be present exactly for reduce_to")
        return self


class Candidate(Record):
    candidate_id: Text
    method: Literal["full_payment", "partial_payment", "installments", "deferred"]
    option_id: OptionalText
    payments: tuple[Payment, ...]
    changes: tuple[CostCut, ...]
    total_payable: PositiveMoney
    start_date: ISODate
    completion_date: ISODate


class Checkpoint(Record):
    date: ISODate
    phase: Literal["opening", "immediate_purchase", "ordinary_debit", "ordinary_credit", "purchase"]
    flow_id: OptionalText
    balance: Money


class ForecastResult(Record):
    checkpoints: tuple[Checkpoint, ...]
    minimum_projected_balance: Money
    first_breach: Checkpoint | None
    ending_balance: Money
    safe: bool
    completed: bool
    violations: tuple[Text, ...]


class Decision(Record):
    bill_id: Text
    safe_to_pay_today: NonnegativeMoney
    outcome: Outcome
    payment_method: PaymentMethod
    schedule: tuple[Payment, ...]
    earliest_full_payment_date: OptionalDate
    cost_cuts: Annotated[tuple[CostCut, ...], Field(max_length=3)]
    rationale: Text


class UsageCall(Record):
    run_id: Text
    call_id: Text
    phase: Literal["setup", "evaluation", "final"]
    bill_ids: tuple[Text, ...]
    provider: Text
    model: Text
    prompt_version: Text
    input_fingerprint: Text
    started_at: ISOTimestamp
    duration_ms: NonnegativeInt
    status: Literal["success", "error"]
    attempt: PositiveInt
    input_tokens: NonnegativeInt | None
    cached_input_tokens: NonnegativeInt | None = None
    output_tokens: NonnegativeInt | None
    estimated_cost_usd: NonnegativeMoney | None
    pricing_basis: OptionalText
    actual_incremental_cost_usd: NonnegativeMoney | None = None
    error_code: OptionalText = None

    @model_validator(mode="after")
    def validate_cached_usage(self) -> Self:
        if self.cached_input_tokens is not None and (self.input_tokens is None or self.cached_input_tokens > self.input_tokens):
            raise ValueError("cached_input_tokens must be a subset of known input_tokens")
        return self


class RunManifest(Record):
    run_id: Text
    phase: Literal["setup", "evaluation", "final"]
    dataset_hashes: dict[str, str]
    code_revision: Text
    policy_version: Text
    prompt_version: Text
    provider: Text
    model: Text
    started_at: ISOTimestamp | None
    finished_at: ISOTimestamp | None
    output_sha256: OptionalText
    request_count: NonnegativeInt
    status: Literal["running", "complete", "failed"]
