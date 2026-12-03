# Payment run report

| Metric | Value |
|---|---|
| Bills in the run | 120 |
| Decision match rate (all six fields exact) | **100.0%** (112/112; 95% CI 96.7-100.0%) |
| Payments that would breach the reserve under the true ledger | **0** |
| Approved plans that would not finish by the due date | 0 |
| Exceptions caught (recall) | 100.0% (8/8) |
| Exceptions that were really exceptions (precision) | 100.0% (8/8) |
| Unresolvable bills decided anyway | 0 |
| Model calls / cost | 97 evidence reads, USD 0.1779 |

## Compared with simpler controllers

The same bills, every payment replayed on the true ledger. *Unsafe* means the balance would have gone below the cash reserve at some point in the next 90 days; *missed* means nothing was paid although a safe plan existed.

| Controller | Bills paid | Unsafe | Total dip below reserve (INR) | Missed | Unresolved | Exact match |
|---|---|---|---|---|---|---|
| Pay every bill in full on its due date | 112 | 38 | 15,29,07,385 | 0 | 0 | - |
| Pay today if today's balance covers it | 54 | 29 | 1,16,62,898 | 30 | 0 | - |
| cashgate rules, bank ledger only (no model) | 63 | 0 | 0 | 14 | 16 | 80 |
| **cashgate** | 77 | 0 | 0 | 0 | 0 | 112 |

## Field match (bills the agent decided)

| Field | Match |
|---|---|
| `safe_to_pay_today` | 112/112 |
| `outcome` | 112/112 |
| `payment_method` | 112/112 |
| `schedule` | 112/112 |
| `earliest_full_payment_date` | 112/112 |
| `cost_cuts` | 112/112 |

## Outcome: answer key -> agent

| Answer key -> agent | Bills |
|---|---|
| hold -> hold | 35 |
| pay_later -> pay_later | 26 |
| pay_now -> pay_now | 25 |
| pay_with_plan -> pay_with_plan | 26 |

## Exact match by kind of mess in the records

| Scenario | Exact matches |
|---|---|
| `fx_payable` | 32/32 |
| `llm:chatter` | 15/15 |
| `llm:duplicate_debit` | 12/12 |
| `llm:injection` | 18/18 |
| `llm:new_value_date` | 12/12 |
| `llm:rent_revision` | 9/9 |
| `llm:revised_amount` | 12/12 |
| `llm:scanned_invoice` | 16/16 |
| `llm:subscription_cancelled` | 11/11 |

## Exceptions raised by the agent

| Bill | Reason | In answer key |
|---|---|---|
| bill_038 | `unresolved_settlement_date` | yes |
| bill_047 | `irregular_stream` | yes |
| bill_058 | `irregular_stream` | yes |
| bill_074 | `unresolved_settlement_date` | yes |
| bill_082 | `irregular_stream` | yes |
| bill_092 | `unresolved_settlement_date` | yes |
| bill_110 | `unresolved_settlement_date` | yes |
| bill_118 | `irregular_stream` | yes |

## Model usage

Model `deepseek-v4.1-flash` on Ollama Cloud: 97 calls (0 failed), 556,679 input and 9,107 output tokens, estimated USD 0.1779 at the standard rate.
