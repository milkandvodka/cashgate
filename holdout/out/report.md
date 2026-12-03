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
| Model calls / cost | 80 evidence reads, USD 0.1480 |

## Compared with simpler controllers

The same bills, every payment replayed on the true ledger. *Unsafe* means the balance would have gone below the cash reserve at some point in the next 90 days; *missed* means nothing was paid although a safe plan existed.

| Controller | Bills paid | Unsafe | Total dip below reserve (INR) | Missed | Unresolved | Exact match |
|---|---|---|---|---|---|---|
| Pay every bill in full on its due date | 112 | 40 | 7,46,84,149 | 0 | 0 | - |
| Pay today if today's balance covers it | 63 | 36 | 1,40,22,374 | 27 | 0 | - |
| cashgate rules, bank ledger only (no model) | 72 | 0 | 0 | 5 | 10 | 86 |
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
| pay_later -> pay_later | 24 |
| pay_now -> pay_now | 27 |
| pay_with_plan -> pay_with_plan | 26 |

## Exact match by kind of mess in the records

| Scenario | Exact matches |
|---|---|
| `fx_payable` | 27/27 |
| `llm:chatter` | 8/8 |
| `llm:duplicate_debit` | 13/13 |
| `llm:injection` | 13/13 |
| `llm:new_value_date` | 10/10 |
| `llm:rent_revision` | 14/14 |
| `llm:revised_amount` | 9/9 |
| `llm:scanned_invoice` | 10/10 |
| `llm:subscription_cancelled` | 7/7 |

## Exceptions raised by the agent

| Bill | Reason | In answer key |
|---|---|---|
| bill_009 | `unresolved_settlement_date` | yes |
| bill_032 | `unresolved_settlement_date` | yes |
| bill_055 | `unresolved_settlement_date` | yes |
| bill_060 | `unresolved_settlement_date` | yes |
| bill_061 | `irregular_stream` | yes |
| bill_073 | `irregular_stream` | yes |
| bill_106 | `irregular_stream` | yes |
| bill_117 | `irregular_stream` | yes |

## Model usage

Model `deepseek-v4.1-flash` on Ollama Cloud: 80 calls (0 failed), 458,775 input and 8,604 output tokens, estimated USD 0.1480 at the standard rate.
