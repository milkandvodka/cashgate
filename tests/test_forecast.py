"""Forecast expansion, replay and baseline metrics; no provider, no real labels."""

import sys
import unittest
from datetime import date, timedelta
from decimal import Decimal
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cashgate.contracts import (
    Cadence,
    CashFlow,
    FinancialState,
    Payment,
    RecurringStream,
    CostCut,
    StateIssue,
)
from cashgate.forecast import baseline_capacity, expand, forecast

from test_evidence import RUN_DATE, ENTITY, profile, bill

HORIZON_END = date(2026, 6, 8)  # RUN_DATE + 90 days, inclusive


def stream(stream_id="stream_a", **overrides):
    fields = {
        "stream_id": stream_id, "entity_id": ENTITY, "direction": "debit",
        "category": "groceries", "source_identity": "obligation_a",
        "anchor_txn_id": "event_a", "source_txn_ids": ("event_a",), "claim_ids": (),
        "amount": "100.00",
        "cadence": {"kind": "calendar_month", "day_of_month": 4, "anchor_date": "2026-03-04"},
        "active_from": "2026-03-05", "active_until": None, "protected": False,
        "flexibility": "fixed", "minimum_allowed_amount": None,
        "amount_basis": "fixed_history", "certainty": "supported_recurrence",
    } | overrides
    return RecurringStream.model_validate(fields)


def flow(flow_id="flow_a", **overrides):
    return CashFlow.model_validate({
        "flow_id": flow_id, "entity_id": ENTITY, "date": "2026-03-20", "direction": "debit",
        "amount": "50.00", "kind": "ordinary", "source_txn_ids": ("event_x",),
        "claim_ids": (), "stream_id": None, "cycle_key": None, "description": "Pending charge",
    } | overrides)


def make_state(streams=(), flows=(), issues=(), **overrides):
    fields = {
        "bill": bill(), "profile": profile(), "as_of": RUN_DATE,
        "horizon_end": HORIZON_END.isoformat(), "opening_balance": "5000.00",
        "minimum_balance": "1000.00", "streams": tuple(streams),
        "explicit_flows": tuple(flows), "payment_terms": (), "accepted_claims": (),
        "issues": tuple(issues), "policy_version": "test", "input_fingerprint": "test",
    } | overrides
    return FinancialState.model_validate(fields)


def pay(when, amount):
    return Payment.model_validate({"date": when, "amount": amount})


def dates(result, phase=None):
    return [point.date for point in result.checkpoints
            if phase is None or point.phase == phase]


class ExpansionTests(unittest.TestCase):
    """Recurring occurrences are generated on the cadence grid, once each."""

    def test_monthly_occurrences_land_on_the_anchor_day(self):
        flows = expand(make_state([stream()]))
        self.assertEqual([row.date for row in flows],
                         [date(2026, 4, 4), date(2026, 5, 4), date(2026, 6, 4)])
        self.assertTrue(all(row.direction == "debit" for row in flows))
        self.assertTrue(all(row.amount == Decimal("100.00") for row in flows))

    def test_month_end_anchor_clamps_per_month_without_drifting(self):
        long_month = stream(cadence={"kind": "calendar_month", "day_of_month": 31,
                                     "anchor_date": "2026-02-28"},
                            active_from="2026-03-01")
        flows = expand(make_state([long_month]))
        self.assertEqual([row.date for row in flows],
                         [date(2026, 3, 31), date(2026, 4, 30), date(2026, 5, 31)])

    def test_february_clamps_to_the_last_day_in_a_leap_and_common_year(self):
        for year, day in ((2026, 28), (2028, 29)):
            with self.subTest(year=year):
                monthly = stream(
                    cadence={"kind": "calendar_month", "day_of_month": 31,
                             "anchor_date": f"{year}-01-31"},
                    active_from=f"{year}-02-01")
                state = make_state(
                    [monthly], bill=bill(run_date=f"{year}-02-01",
                                               due_date=f"{year}-03-31"),
                    as_of=f"{year}-02-01", horizon_end=f"{year}-03-05")
                self.assertEqual([row.date for row in expand(state)], [date(year, 2, day)])

    def test_fixed_day_occurrences_step_from_the_cadence_anchor(self):
        interval = stream(cadence={"kind": "fixed_days", "interval_days": 10,
                                   "anchor_date": "2026-03-04"},
                          active_from="2026-03-05")
        flows = expand(make_state([interval]))
        self.assertEqual([row.date for row in flows][:4],
                         [date(2026, 3, 14), date(2026, 3, 24), date(2026, 4, 3), date(2026, 4, 13)])
        self.assertEqual(len(flows), 9)  # every 10 days through the horizon

    def test_expansion_never_precedes_the_request_date_or_active_from(self):
        early = stream(cadence={"kind": "fixed_days", "interval_days": 7,
                                "anchor_date": "2025-12-01"},
                       active_from="2025-12-02")
        flows = expand(make_state([early]))
        self.assertTrue(all(row.date >= date(2026, 3, 10) for row in flows))

    def test_active_until_truncates_the_stream(self):
        ended = stream(active_until="2026-04-30")
        self.assertEqual([row.date for row in expand(make_state([ended]))], [date(2026, 4, 4)])

    def test_a_window_that_closed_before_the_request_yields_nothing(self):
        closed = stream(active_until="2026-03-01")
        self.assertEqual(expand(make_state([closed])), [])

    def test_horizon_endpoint_is_inclusive(self):
        ending = stream(cadence={"kind": "fixed_days", "interval_days": 90,
                                 "anchor_date": "2026-03-10"},
                        active_from="2026-03-11")
        self.assertEqual([row.date for row in expand(make_state([ending]))], [HORIZON_END])
        beyond = stream(cadence={"kind": "fixed_days", "interval_days": 91,
                                 "anchor_date": "2026-03-10"},
                        active_from="2026-03-11")
        self.assertEqual(expand(make_state([beyond])), [])

    def test_an_explicit_record_suppresses_only_its_own_inferred_cycle(self):
        recurring = stream()
        april = CashFlow.model_validate(flow(
            flow_id="event:april", date="2026-04-04", amount="120.00",
            stream_id=recurring.stream_id,
            cycle_key=f"{recurring.stream_id}#2026-04").model_dump())
        flows = expand(make_state([recurring], [april]))
        self.assertEqual([(row.date, row.amount) for row in flows], [
            (date(2026, 4, 4), Decimal("120.00")),
            (date(2026, 5, 4), Decimal("100.00")),
            (date(2026, 6, 4), Decimal("100.00")),
        ])

    def test_an_untagged_explicit_record_suppresses_nothing(self):
        flows = expand(make_state([stream()], [flow(date="2026-04-04")]))
        self.assertEqual(len([row for row in flows if row.date == date(2026, 4, 4)]), 2)

    def test_expanded_occurrences_keep_stream_provenance(self):
        row = expand(make_state([stream()]))[0]
        self.assertEqual(row.stream_id, "stream_a")
        self.assertEqual(row.cycle_key, "stream_a#2026-04")
        self.assertEqual(row.kind, "ordinary")
        self.assertEqual(row.source_txn_ids, ())


class SpendingChangeTests(unittest.TestCase):
    """A change moves future inferred occurrences only."""

    def test_stop_removes_every_future_occurrence(self):
        change = CostCut.model_validate(
            {"action": "pause", "txn_id": "event_a", "stream_id": "stream_a"})
        self.assertEqual(expand(make_state([stream()]), (change,)), [])

    def test_reduce_to_lowers_every_future_occurrence(self):
        change = CostCut.model_validate({
            "action": "reduce_to", "txn_id": "event_a", "stream_id": "stream_a",
            "new_amount": "30.00"})
        flows = expand(make_state([stream()]), (change,))
        self.assertTrue(all(row.amount == Decimal("30.00") for row in flows))
        self.assertEqual(len(flows), 3)

    def test_a_change_only_affects_its_own_stream(self):
        change = CostCut.model_validate(
            {"action": "pause", "txn_id": "event_a", "stream_id": "stream_a"})
        other = stream("stream_b", category="dining", source_txn_ids=("event_b",))
        flows = expand(make_state([stream(), other]), (change,))
        self.assertTrue(all(row.stream_id == "stream_b" for row in flows))

    def test_a_reduction_to_zero_removes_the_occurrences(self):
        change = CostCut.model_validate({
            "action": "reduce_to", "txn_id": "event_a", "stream_id": "stream_a",
            "new_amount": "0"})
        self.assertEqual(expand(make_state([stream()]), (change,)), [])

    def test_a_change_applies_to_an_occurrence_due_on_the_request_date(self):
        due_today = stream(cadence={"kind": "calendar_month", "day_of_month": 10,
                                    "anchor_date": "2026-02-10"},
                           active_from="2026-02-11")
        self.assertIn(date(2026, 3, 10), [row.date for row in expand(make_state([due_today]))])
        change = CostCut.model_validate(
            {"action": "pause", "txn_id": "event_a", "stream_id": "stream_a"})
        self.assertNotIn(date(2026, 3, 10),
                         [row.date for row in expand(make_state([due_today]), (change,))])

    def test_a_committed_explicit_debit_survives_a_stop(self):
        recurring = stream()
        april = CashFlow.model_validate(flow(
            flow_id="event:april", date="2026-04-04", stream_id=recurring.stream_id,
            cycle_key=f"{recurring.stream_id}#2026-04").model_dump())
        change = CostCut.model_validate(
            {"action": "pause", "txn_id": "event_a", "stream_id": "stream_a"})
        flows = expand(make_state([recurring], [april]), (change,))
        self.assertEqual([row.flow_id for row in flows], ["event:april"])


class ReplayOrderTests(unittest.TestCase):
    """Intraday order is fixed and every intermediate balance is recorded."""

    def test_the_opening_snapshot_is_the_first_checkpoint(self):
        result = forecast(make_state())
        self.assertEqual(result.checkpoints[0].phase, "opening")
        self.assertEqual(result.checkpoints[0].balance, Decimal("5000.00"))
        self.assertEqual(result.ending_balance, Decimal("5000.00"))
        self.assertTrue(result.safe)
        self.assertFalse(result.completed)

    def test_debits_precede_credits_on_the_same_date(self):
        rows = [flow("flow_credit", direction="credit", amount="10.00"),
                flow("flow_debit", direction="debit", amount="20.00")]
        phases = [point.phase for point in forecast(make_state(flows=rows)).checkpoints]
        self.assertEqual(phases, ["opening", "ordinary_debit", "ordinary_credit"])

    def test_end_of_day_netting_cannot_conceal_a_breach(self):
        # The day nets to zero, but the debit alone dips under the floor first.
        rows = [flow("flow_debit", direction="debit", amount="4500.00"),
                flow("flow_credit", direction="credit", amount="4500.00")]
        result = forecast(make_state(flows=rows))
        self.assertFalse(result.safe)
        self.assertEqual(result.first_breach.phase, "ordinary_debit")
        self.assertEqual(result.minimum_projected_balance, Decimal("500.00"))
        self.assertEqual(result.ending_balance, Decimal("5000.00"))

    def test_a_request_date_payment_is_checked_against_the_snapshot(self):
        # A same-day credit must not fund the immediate purchase.
        rows = [flow("flow_credit", date=RUN_DATE, direction="credit", amount="1000.00")]
        result = forecast(make_state(flows=rows), (pay(RUN_DATE, "4500.00"),))
        self.assertEqual(result.checkpoints[1].phase, "immediate_purchase")
        self.assertEqual(result.checkpoints[1].balance, Decimal("500.00"))
        self.assertFalse(result.safe)

    def test_a_later_payment_follows_that_day_ordinary_cash(self):
        rows = [flow("flow_credit", date="2026-04-04", direction="credit", amount="100.00")]
        result = forecast(make_state(flows=rows), (pay("2026-04-04", "500.00"),))
        phases = [point.phase for point in result.checkpoints]
        self.assertEqual(phases, ["opening", "ordinary_credit", "purchase"])
        self.assertEqual(result.ending_balance, Decimal("4600.00"))

    def test_every_flow_produces_its_own_checkpoint(self):
        rows = [flow(f"flow_{index}", date="2026-04-04", amount="10.00") for index in range(5)]
        result = forecast(make_state(flows=rows))
        self.assertEqual(len(result.checkpoints), 6)  # opening plus five debits

    def test_flows_outside_the_horizon_are_not_replayed(self):
        rows = [flow("flow_late", date="2026-06-09", amount="4500.00"),
                flow("flow_early", date="2026-03-09", amount="4500.00")]
        result = forecast(make_state(flows=rows))
        self.assertEqual(len(result.checkpoints), 1)
        self.assertTrue(result.safe)

    def test_replay_is_deterministic_regardless_of_supplied_order(self):
        rows = [flow(f"flow_{index}", date="2026-04-04", amount=f"{index + 1}0.00")
                for index in range(4)]
        forward = forecast(make_state(flows=rows))
        backward = forecast(make_state(flows=list(reversed(rows))))
        self.assertEqual(forward.model_dump_json(), backward.model_dump_json())


class SafetyBoundaryTests(unittest.TestCase):
    """The floor is a hard boundary checked at every checkpoint."""

    def test_landing_exactly_on_the_minimum_is_safe(self):
        result = forecast(make_state(), (pay(RUN_DATE, "4000.00"),))
        self.assertEqual(result.minimum_projected_balance, Decimal("1000.00"))
        self.assertTrue(result.safe)
        self.assertIsNone(result.first_breach)

    def test_being_one_cent_short_is_not_safe(self):
        result = forecast(make_state(), (pay(RUN_DATE, "4000.01"),))
        self.assertFalse(result.safe)
        self.assertEqual(result.first_breach.balance, Decimal("999.99"))
        self.assertIn("balance_below_minimum:2026-03-10", result.violations)

    def test_an_earlier_breach_is_not_excused_by_a_later_credit(self):
        rows = [flow("flow_debit", date="2026-03-20", direction="debit", amount="4500.00"),
                flow("flow_credit", date="2026-04-20", direction="credit", amount="9000.00")]
        result = forecast(make_state(flows=rows))
        self.assertFalse(result.safe)
        self.assertEqual(result.first_breach.date, date(2026, 3, 20))
        self.assertGreater(result.ending_balance, Decimal("1000.00"))

    def test_a_blocking_state_issue_makes_every_replay_unsafe(self):
        blocked = make_state(issues=(StateIssue.model_validate({
            "code": "unresolved_amount", "message": "amount unknown",
            "source_refs": ("event_u",), "blocking": True}),))
        result = forecast(blocked)
        self.assertFalse(result.safe)
        self.assertIsNone(result.first_breach)
        self.assertIn("blocking_issue:unresolved_amount", result.violations)

    def test_a_non_blocking_issue_does_not_make_a_replay_unsafe(self):
        noted = make_state(issues=(StateIssue.model_validate({
            "code": "pending_credit_excluded", "message": "excluded",
            "source_refs": ("event_r",), "blocking": False}),))
        self.assertTrue(forecast(noted).safe)
        self.assertEqual(forecast(noted).violations, ())


class CompletionTests(unittest.TestCase):
    """Completion needs the whole amount, in time, inside the horizon."""

    def test_paying_the_full_amount_by_the_deadline_completes(self):
        result = forecast(make_state(), (pay(RUN_DATE, "500.00"),))
        self.assertTrue(result.completed)
        self.assertEqual(result.violations, ())

    def test_paying_less_than_the_requested_amount_does_not_complete(self):
        result = forecast(make_state(), (pay(RUN_DATE, "499.99"),))
        self.assertFalse(result.completed)
        self.assertIn("payments_below_requested_amount", result.violations)

    def test_instalments_totalling_more_than_requested_still_complete(self):
        payments = (pay(RUN_DATE, "200.00"), pay("2026-03-20", "200.00"),
                    pay("2026-03-30", "200.00"))
        result = forecast(make_state(), payments)
        self.assertTrue(result.completed)

    def test_a_payment_after_the_deadline_does_not_complete(self):
        result = forecast(make_state(), (pay("2026-04-01", "500.00"),))
        self.assertFalse(result.completed)
        self.assertIn("payment_after_deadline:2026-04-01", result.violations)

    def test_a_payment_beyond_the_horizon_does_not_complete(self):
        late = bill(due_date="2026-12-31")
        result = forecast(make_state(bill=late), (pay("2026-06-09", "500.00"),))
        self.assertFalse(result.completed)
        self.assertIn("payment_after_horizon:2026-06-09", result.violations)

    def test_a_payment_on_the_horizon_endpoint_is_inside_the_window(self):
        late = bill(due_date="2026-12-31")
        result = forecast(make_state(bill=late), (pay("2026-06-08", "500.00"),))
        self.assertTrue(result.completed)

    def test_a_payment_before_the_request_date_does_not_complete(self):
        result = forecast(make_state(), (pay("2026-03-09", "500.00"),))
        self.assertFalse(result.completed)
        self.assertIn("payment_before_request_date:2026-03-09", result.violations)

    def test_the_baseline_is_never_marked_completed(self):
        self.assertFalse(forecast(make_state()).completed)


class BaselineCapacityTests(unittest.TestCase):
    """Capacity and earliest full date read the unchanged baseline."""

    def test_capacity_is_the_smallest_margin_above_the_floor(self):
        rows = [flow("flow_debit", date="2026-04-04", direction="debit", amount="1500.00")]
        capacity, earliest = baseline_capacity(make_state(flows=rows))
        # 5000 - 1500 = 3500 minimum, less the 1000 floor, capped at the bill.
        self.assertEqual(capacity, Decimal("500.00"))
        self.assertEqual(earliest, date(2026, 3, 10))

    def test_capacity_is_capped_at_the_requested_amount(self):
        capacity, _ = baseline_capacity(make_state())
        self.assertEqual(capacity, Decimal("500.00"))

    def test_capacity_is_rounded_down_to_the_cent(self):
        rows = [flow("flow_debit", date="2026-04-04", amount="3599.999")]
        capacity, _ = baseline_capacity(make_state(flows=rows))
        self.assertEqual(forecast(make_state(flows=rows)).minimum_projected_balance,
                         Decimal("1400.001"))
        self.assertEqual(capacity, Decimal("400.00"))

    def test_capacity_is_zero_when_the_baseline_already_breaches(self):
        rows = [flow("flow_debit", date="2026-04-04", amount="4500.00")]
        capacity, earliest = baseline_capacity(make_state(flows=rows))
        self.assertEqual(capacity, Decimal("0.00"))
        self.assertIsNone(earliest)
        # Zero capacity does not certify that the baseline is safe.
        self.assertFalse(forecast(make_state(flows=rows)).safe)

    def test_the_earliest_date_waits_for_the_income_that_makes_it_safe(self):
        rows = [flow("flow_credit", date="2026-04-15", direction="credit", amount="2000.00")]
        big = bill(amount_due="4500.00", due_date="2026-05-30")
        state = make_state(flows=rows, bill=big)
        capacity, earliest = baseline_capacity(state)
        self.assertTrue(forecast(state).safe)
        # 4000 is safe today, but the full 4500 only clears once the credit lands.
        self.assertEqual(capacity, Decimal("4000.00"))
        self.assertFalse(forecast(state, (pay(RUN_DATE, "4500.00"),)).safe)
        self.assertEqual(earliest, date(2026, 4, 15))

    def test_the_earliest_date_ignores_the_deadline(self):
        rows = [flow("flow_credit", date="2026-05-01", direction="credit", amount="5000.00")]
        big = bill(amount_due="8000.00", due_date="2026-03-20")
        _, earliest = baseline_capacity(make_state(flows=rows, bill=big))
        self.assertEqual(earliest, date(2026, 5, 1))
        self.assertGreater(earliest, big.due_date)

    def test_the_earliest_date_is_absent_when_the_amount_never_becomes_safe(self):
        big = bill(amount_due="9000.00", due_date="2026-05-30")
        capacity, earliest = baseline_capacity(make_state(bill=big))
        self.assertEqual(capacity, Decimal("4000.00"))
        self.assertIsNone(earliest)

    def test_the_earliest_date_rejects_a_date_whose_prefix_already_breached(self):
        rows = [flow("flow_debit", date="2026-03-15", direction="debit", amount="4500.00"),
                flow("flow_credit", date="2026-03-16", direction="credit", amount="9000.00")]
        _, earliest = baseline_capacity(make_state(flows=rows))
        self.assertIsNone(earliest)

    def test_capacity_ignores_spending_changes_and_recurring_load_is_included(self):
        state = make_state([stream(amount="1000.00", flexibility="reducible_or_pausable",
                                   minimum_allowed_amount="0")])
        capacity, _ = baseline_capacity(state)
        # Three monthly occurrences of 1000 leave a 2000 minimum balance.
        self.assertEqual(capacity, Decimal("500.00"))
        self.assertEqual(forecast(state).minimum_projected_balance, Decimal("2000.00"))
        change = CostCut.model_validate(
            {"action": "pause", "txn_id": "event_a", "stream_id": "stream_a"})
        self.assertEqual(baseline_capacity(state)[0], Decimal("500.00"))
        self.assertEqual(forecast(state, (), (change,)).minimum_projected_balance,
                         Decimal("5000.00"))

    def test_the_earliest_date_may_be_the_horizon_endpoint(self):
        rows = [flow("flow_credit", date=HORIZON_END.isoformat(), direction="credit",
                     amount="5000.00")]
        big = bill(amount_due="8000.00", due_date="2026-12-31")
        _, earliest = baseline_capacity(make_state(flows=rows, bill=big))
        self.assertEqual(earliest, HORIZON_END)


class IntegrationTests(unittest.TestCase):
    """The forecast consumes a state built by the reconstruction stage."""

    def test_a_reconstructed_state_forecasts_without_special_casing(self):
        from cashgate.evidence import build_state
        from test_evidence import bundle, series

        rows = series("event_a", ["2026-01-04", "2026-02-04", "2026-03-04"], amount="200.00")
        rows += series("event_s", ["2025-12-15", "2026-01-15", "2026-02-15"],
                       direction="credit", txn_type="income", category="salary",
                       amount="900.00")
        state = build_state(bundle(rows))
        result = forecast(state)
        self.assertEqual(state.horizon_end - state.as_of, timedelta(days=90))
        self.assertTrue(result.safe)
        # Three grocery debits of 200 against three salary credits of 900.
        self.assertEqual(result.ending_balance, Decimal("5000.00") - 600 + 2700)
        # Salary on the 15th precedes the first grocery debit, so the opening
        # snapshot remains the lowest point of the whole trajectory.
        self.assertEqual(result.minimum_projected_balance, Decimal("5000.00"))
        self.assertEqual(result.checkpoints[1].phase, "ordinary_credit")
        capacity, earliest = baseline_capacity(state)
        self.assertEqual(capacity, Decimal("500.00"))
        self.assertEqual(earliest, date(2026, 3, 10))


if __name__ == "__main__":
    unittest.main()
