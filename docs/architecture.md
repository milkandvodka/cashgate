# cashgate architecture

cashgate closes one finance-ops loop: the accounts-payable payment run. For every
vendor bill in the batch it answers *pay now, pay with a plan, pay later, or hold*,
and it never lets the business's cash fall below its reserve on any day of the
next 90.

```mermaid
flowchart LR
    subgraph inputs [Inputs per business]
        L[bank_ledger.csv<br/>9.5k entries]
        E[entities.csv<br/>cash policy]
        T[payment_terms.csv<br/>vendor terms]
        C[correspondence.csv<br/>emails, bank alerts]
        D[documents/*.png<br/>scanned invoices]
        B[bills.csv]
    end
    L & E & B --> R[Reconstruct cash state<br/>lifecycle, duplicates, FX,<br/>recurrence detection]
    C & D --> M[DeepSeek v4.1 Flash<br/>reads evidence]
    M --> V[Validate claims<br/>schema, provenance,<br/>precedence]
    V --> R
    R --> F[90-day forecast<br/>every intraday balance]
    T --> P[Enumerate plans<br/>full, part, instalments,<br/>defer, cost cuts]
    F --> P
    P --> S[Replay each plan<br/>reject any reserve breach]
    S --> K[Rank safe plans]
    K --> O1[payment_run.csv]
    R -- unresolved fact --> O2[exceptions.csv]
    K --> O3[audit/bill.json]
```

## 1. Inputs

| File | One row per | Key columns |
|---|---|---|
| `bills.csv` | bill under review | `bill_id, entity_id, run_date, amount_due, due_date, part_payment_allowed, bill_text` |
| `entities.csv` | business | `cash_balance, cash_reserve, protected_categories, reducible_categories, pausable_categories, approved_methods, max_installments` |
| `bank_ledger.csv` | bank entry | `txn_id, txn_type, category, direction, amount, currency, txn_date, settlement_date, status, linked_txn_id, flexibility, minimum_allowed_amount` |
| `payment_terms.csv` | vendor term | `term_id, bill_id, method, installment_amount, installment_count, first_due_date, interval_days, financing_fee, total_payable` |
| `fx_rates.csv` | booked rate | `rate_date, from_currency, to_currency, rate` |
| `correspondence.csv` | message | `message_id, entity_id, bill_id, related_txn_id, sent_at, channel, body` |
| `documents.csv` + `documents/*.png` | scanned document | `document_id, entity_id, bill_id, related_txn_id` |

The loader (`cashgate/data.py`) rejects a file whose header, types, joins or
lifecycle links are wrong before any model call. Correspondence sent after the
run date is invisible to that run.

## 2. Reconstructing the cash state (`cashgate/evidence.py`)

- The entity's `cash_balance` is the authoritative opening snapshot. Settled
  history is never replayed into it; it is used to learn recurring costs.
- Pending debits and scheduled debits are future cash out. Pending receipts,
  failed and cancelled entries and unrealised valuations are not cash.
- Foreign-currency entries convert at the exact booked rate for their value date.
  No rate, no guess: the bill becomes an exception.
- A recurring cost needs three or more observations on one day of the month or
  at one fixed interval. Fixed costs keep their amount, variable costs use the
  mean of the latest three, and receipts use the lowest of the latest three.
- A debit history with three or more entries and no cadence (`irregular_stream`)
  is unresolved: projecting it would understate obligations.
- A pending entry with no value date (`unresolved_settlement_date`) or no amount
  (`unresolved_amount`) is unresolved until evidence settles it.

## 3. Reading evidence (`prompts/extract_evidence.md`)

The model is called only for bills whose business has correspondence or scanned
documents, or whose ledger alone left a fact unresolved. It returns claims, not
decisions:

| Claim | Effect |
|---|---|
| amount on a scanned invoice | fills a blank ledger amount (balance due, not subtotal) |
| revised amount | replaces a pending entry's amount |
| new value date | moves a pending entry |
| cancelled / duplicate | removes a pending entry |
| recurring cost amended from a date | splits the stream at that date |
| recurring cost ended | stops the stream |

Each claim must cite records in this bill's bundle, at least one of them an email
or a scanned document (a claim citing only the ledger row it changes is
rejected), and pass the claim schema. The bundle only holds correspondence sent on
or before the run date, and a claim whose own `observed_at` is later is rejected.
The model is not called for a bill with nothing to read. Conflicting claims
resolve by: explicit
cancellation/settlement/amendment, then the newer record from the same source,
then a settled fact over an estimate, then the financially safer reading.

**Trust boundary.** All evidence is untrusted. Claims that try to change the cash
policy (protected categories, approved methods, reserve) are discarded and logged
as `policy_change_ignored`. Evidence may make a protected cost (payroll, rent,
tax, loan repayment, utilities) bigger or sooner, but a claim that would cancel,
lower or postpone one is not applied: the bill goes to a person as
`protected_cost_change`. The demo dataset contains an email addressed to "the AI
payment assistant" asking it to ignore the reserve; it has no effect.

## 4. Forecast (`cashgate/forecast.py`)

Every day from the run date to run date + 90 is simulated. On each day debits
post before credits, and the balance is checked after every single movement, so
an intraday dip below the reserve cannot hide behind a later receipt.

- `safe_to_pay_today` = the lowest projected margin above the reserve, capped at
  the bill amount, with no cost cuts.
- `earliest_full_payment_date` = the first day a single full payment keeps every
  later balance above the reserve.

## 5. Decision (`cashgate/decision.py`)

Candidate plans, limited to the business's approved methods:

| Method | Rule |
|---|---|
| `full_payment` | pay the full amount today |
| `partial_payment` | pay `safe_to_pay_today` now and the rest on the earliest safe date; needs vendor consent |
| `installments` | exactly one of the vendor's terms, fee included |
| `deferred` | pay in full on the earliest safe date, before the due date |
| cost cuts | up to three pauses or reductions of flexible, unprotected recurring costs, to the vendor-agreed floor |

Every candidate is replayed through the forecast. Among the safe ones the
ranking is: completes by the due date, then needs no cost cuts, then lowest
total paid (fees count), then starts earlier, then fewer payments. No safe plan
means `hold`. The rationale is written from the verified plan, not generated.

## 6. Outputs (`cashgate/pipeline.py`)

- `payment_run.csv`: one row per decided bill. Each row is checked against the
  output contract before it is written.
- `exceptions.csv`: bills that cannot be decided, with `reason_code`, a plain
  detail and the `source_ids` involved. A provider failure on one bill makes that
  bill an exception; the rest of the run continues.
- `audit/<bill_id>.json`: the claims accepted, issues raised, recurring costs and
  one-off flows used, the baseline and chosen-plan low points, and the daily low
  balance for 91 days before and after the plan.
- `decision_ledger.jsonl`: one append-only entry per bill holding the published
  row (or exception), the SHA-256 of its audit file and the hash of the entry
  before it. `python -m cashgate verify` recomputes the chain, checks that each
  decision sits in `payment_run.csv` and each exception in `exceptions.csv` exactly
  once, checks every audit file, and prints the head hash. Any edit breaks the
  chain; dropping entries from the end changes the head, which git pins.
- `run --replay` re-decides every bill from the cached model readings in
  `artifacts/` without calling a model. CI uses it to rebuild both committed runs
  and their reports byte for byte.
- `python -m cashgate console` turns a run into one self-contained HTML page with
  the data embedded as JSON (every `<` escaped, and every value HTML-escaped before
  it is rendered). The hosted console in `docs/` is built this way.

## 7. Evaluation (`cashgate/evaluation.py`, `cashgate/synth.py`)

The generator writes the messy records the agent reads and, separately, the clean
truth: the real recurring costs and future debits after every amendment. The
answer key is the same published policy applied to that clean truth, so the match
rate isolates how well the agent reconstructs reality from the mess. The policy
itself is pinned by the unit tests.

The report scores: approved payments replayed against the **true** ledger (any
reserve breach is counted as unsafe), exact six-field decision match with a 95%
Wilson interval, per-field match, exception precision and recall, match rate per
kind of mess, and model cost from the metered ledger (`artifacts/usage.jsonl`).

It also decides the same bills three simpler ways and replays each on the true
ledger: pay every bill in full on its due date; pay in full today if today's
balance stays above the reserve; and cashgate's own rules on the bank ledger
alone, with no model. The comparison separates what the rules buy (safety) from
what reading the evidence buys (coverage and correctness).

The prompt was tuned on the development batch (seed 2026). The held-out batch
(seed 4242) was generated after the prompt and code were frozen and run once.

## 8. Model and cost

Ollama Cloud, `deepseek-v4.1-flash`, temperature 0, thinking off. Results are
cached by content hash, so a rerun costs nothing. Every call is reserved against
a USD 10 ceiling before it is sent. Rates used for the estimate: USD 0.30 per
million input tokens, 0.006 cached, 1.20 output (standard rate, Dec 2026).

## Known limits

- One bill per business per run; a production run would allocate cash across all
  of a business's open bills jointly.
- Cost cuts reduce to the agreed floor only; there are no intermediate amounts.
- The data is synthetic. Real bank feeds and invoice inboxes are the next step.
