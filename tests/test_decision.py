"""Candidate eligibility, ranking, verification and output; synthetic fixtures only.

Every fixture's arithmetic is stated in a comment so an expected value can be
checked by hand. Opening balance is 5000.00 and the floor is 1000.00 throughout.
"""

import sys
import unittest
from datetime import date
from decimal import Decimal
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cashgate.contracts import OUTPUT_COLUMNS, PaymentTerm, StateIssue
from cashgate.decision import (
    UnresolvedStateError,
    _option_key,
    choose_decision,
    generate_candidates,
    output_row,
    serialize_changes,
    serialize_plan,
)
from cashgate.forecast import baseline_capacity, forecast

from test_evidence import RUN_DATE, profile, bill
from test_forecast import flow, make_state, stream

LATE = "2026-06-01"  # a deadline that lets a multi-month schedule complete


def option(option_id="payment_option_01", **overrides):
    return PaymentTerm.model_validate({
        "term_id": option_id, "bill_id": "request_fixture",
        "method": "full_payment", "installment_amount": "500.00",
        "installment_count": "1", "first_due_date": RUN_DATE,
        "interval_days": "", "financing_fee": "0.00",
        "total_payable": "500.00",
    } | overrides)


def instalments(option_id="payment_option_02", count=3, amount="175.00", fee="25.00",
                first=RUN_DATE, days=30):
    return option(option_id, method="installments", installment_amount=amount,
                  installment_count=str(count), first_due_date=first,
                  interval_days=str(days), financing_fee=fee,
                  total_payable=str(Decimal(amount) * count))


def permissive():
    """A profile that permits both actions on the dining category."""
    return profile(pausable_categories="dining",
                   reducible_categories="dining")


def flexible(stream_id="stream_a", **overrides):
    """A dining stream the permissive profile may stop or reduce to its floor."""
    return stream(stream_id, **({
        "category": "dining", "flexibility": "reducible_or_pausable",
        "minimum_allowed_amount": "10.00", "amount": "900.00"} | overrides))


def state_of(**overrides):
    overrides.setdefault("payment_terms", (option(), instalments()))
    return make_state(**overrides)


def decide(**overrides):
    return choose_decision(state_of(**overrides))


def cuttable(**overrides):
    """Two 1800.00 dining occurrences on 4 April and 4 May, ending 10 May."""
    return flexible(**({"amount": "1800.00", "active_until": "2026-05-10"} | overrides))


# Those two occurrences leave a 1400.00 minimum, so the baseline is safe and only
# 400.00 is free, but paying 500.00 today would dip to 900.00. No later date is
# safe either, so only a spending change can complete this bill.
def needs_a_cut(**overrides):
    return {"streams": (cuttable(),), "profile": permissive()} | overrides


class EligibilityTests(unittest.TestCase):
    """A method is only a candidate when the entity and the bill allow it."""

    def candidates(self, **overrides):
        state = state_of(**overrides)
        capacity, earliest = baseline_capacity(state)
        return state, generate_candidates(state, capacity, earliest)

    def test_only_accepted_methods_are_generated(self):
        _, only_full = self.candidates()
        self.assertEqual({item.method for item in only_full}, {"full_payment"})
        _, only_instalments = self.candidates(
            profile=profile(approved_methods="installments",
                            max_installments="6"))
        self.assertEqual({item.method for item in only_instalments}, {"installments"})

    # A 1500.00 debit then a 3000.00 credit leave a 3500.00 minimum, so 2500.00 of
    # the 3000.00 bill is safe today and the rest clears once the credit lands.
    def partial_case(self, **overrides):
        return {
            "flows": (flow("flow_debit", date="2026-03-20", amount="1500.00"),
                      flow("flow_credit", date="2026-04-15", direction="credit",
                           amount="3000.00")),
            "profile": profile(approved_methods="full_payment|partial_payment"),
            "bill": bill(amount_due="3000.00", due_date=LATE),
        } | overrides

    def test_partial_payment_needs_request_and_profile_permission(self):
        _, allowed = self.candidates(**self.partial_case())
        self.assertIn("partial_payment", {item.method for item in allowed})
        _, no_request = self.candidates(**self.partial_case(
            bill=bill(amount_due="3000.00", part_payment_allowed="false",
                            due_date=LATE)))
        self.assertNotIn("partial_payment", {item.method for item in no_request})
        _, no_profile = self.candidates(**self.partial_case(profile=profile()))
        self.assertNotIn("partial_payment", {item.method for item in no_profile})

    def test_partial_payment_uses_the_prescribed_two_payments(self):
        state, found = self.candidates(**self.partial_case())
        capacity, earliest = baseline_capacity(state)
        self.assertEqual((capacity, earliest), (Decimal("2500.00"), date(2026, 4, 15)))
        partial = next(item for item in found if item.method == "partial_payment")
        self.assertEqual([(item.date, item.amount) for item in partial.payments], [
            (date(2026, 3, 10), Decimal("2500.00")),
            (date(2026, 4, 15), Decimal("500.00")),
        ])
        self.assertEqual(sum(item.amount for item in partial.payments), Decimal("3000.00"))

    def test_partial_payment_is_absent_when_the_full_amount_is_already_safe(self):
        _, found = self.candidates(
            profile=profile(approved_methods="full_payment|partial_payment"))
        self.assertNotIn("partial_payment", {item.method for item in found})

    def test_partial_payment_is_absent_without_a_later_safe_date(self):
        _, found = self.candidates(**needs_a_cut(
            profile=profile(approved_methods="partial_payment")))
        self.assertEqual({item.method for item in found}, set())

    def test_instalment_schedules_follow_the_supplied_offer_exactly(self):
        _, found = self.candidates(
            profile=profile(approved_methods="installments",
                            max_installments="6"),
            payment_terms=(option(), instalments(days=28)))
        plan = next(item for item in found if item.method == "installments")
        self.assertEqual([item.date for item in plan.payments],
                         [date(2026, 3, 10), date(2026, 4, 7), date(2026, 5, 5)])
        self.assertTrue(all(item.amount == Decimal("175.00") for item in plan.payments))
        self.assertEqual(plan.total_payable, Decimal("525.00"))
        self.assertEqual(plan.option_id, "payment_option_02")
        self.assertEqual(plan.start_date, date(2026, 3, 10))
        self.assertEqual(plan.completion_date, date(2026, 5, 5))

    def test_an_offer_with_more_payments_than_the_user_allows_is_rejected(self):
        _, found = self.candidates(
            profile=profile(approved_methods="installments",
                            max_installments="2"))
        self.assertEqual(found, ())

    def test_an_offer_is_rejected_when_the_profile_forbids_installments(self):
        _, found = self.candidates(payment_terms=(option(), instalments()))
        self.assertEqual({item.method for item in found}, {"full_payment"})

    # A 3000.00 credit on 15 April makes the 6000.00 bill safe from that date.
    def wait_case(self, **overrides):
        return {
            "flows": (flow("flow_credit", date="2026-04-15", direction="credit",
                           amount="3000.00"),),
            "bill": bill(amount_due="6000.00", due_date=LATE),
        } | overrides

    def test_wait_requires_full_payment_acceptance_and_a_later_safe_date(self):
        _, found = self.candidates(**self.wait_case())
        waiting = next(item for item in found if item.method == "deferred")
        self.assertEqual(waiting.payments[0].date, date(2026, 4, 15))
        self.assertEqual(waiting.changes, ())
        _, no_full = self.candidates(**self.wait_case(
            profile=profile(approved_methods="installments",
                            max_installments="6")))
        self.assertNotIn("deferred", {item.method for item in no_full})

    def test_wait_is_absent_when_the_safe_date_misses_the_deadline(self):
        _, found = self.candidates(**self.wait_case(
            bill=bill(amount_due="6000.00", due_date="2026-04-01")))
        self.assertNotIn("deferred", {item.method for item in found})


class SpendingChangeEligibilityTests(unittest.TestCase):
    """Cuts need flexibility, category permission and a supplied anchor event."""

    def sets(self, *streams, **overrides):
        overrides.setdefault("profile", permissive())
        state = state_of(streams=streams, **overrides)
        capacity, earliest = baseline_capacity(state)
        return {tuple(sorted((item.action, item.txn_id) for item in candidate.changes))
                for candidate in generate_candidates(state, capacity, earliest)}

    def test_a_permitted_stream_offers_both_actions(self):
        self.assertEqual(self.sets(flexible()), {
            (), (("reduce_to", "event_a"),), (("pause", "event_a"),)})

    def test_a_protected_category_offers_nothing(self):
        self.assertEqual(self.sets(flexible(category="rent")), {()})

    def test_a_category_the_user_has_not_permitted_offers_nothing(self):
        # The default profile permits reducing dining only, never groceries.
        self.assertEqual(self.sets(flexible(category="groceries"), profile=profile()), {()})
        self.assertEqual(self.sets(flexible(), profile=profile()),
                         {(), (("reduce_to", "event_a"),)})

    def test_a_fixed_stream_offers_nothing(self):
        self.assertEqual(self.sets(flexible(flexibility="fixed",
                                            minimum_allowed_amount=None)), {()})

    def test_flexibility_limits_the_action_to_what_it_allows(self):
        self.assertEqual(self.sets(flexible(flexibility="pausable",
                                            minimum_allowed_amount=None)),
                         {(), (("pause", "event_a"),)})
        self.assertEqual(self.sets(flexible(flexibility="reducible")),
                         {(), (("reduce_to", "event_a"),)})

    def test_a_reduction_that_would_not_lower_the_stream_is_not_offered(self):
        self.assertEqual(self.sets(flexible(flexibility="reducible",
                                            minimum_allowed_amount="900.00")), {()})

    def test_a_stream_with_no_supplied_anchor_cannot_be_changed(self):
        self.assertEqual(self.sets(flexible(anchor_txn_id=None, source_txn_ids=())), {()})

    def test_one_stream_is_never_stopped_and_reduced_together(self):
        for combination in self.sets(flexible()):
            self.assertLessEqual(len(combination), 1)

    def test_at_most_three_distinct_streams_are_changed(self):
        streams = [
            flexible(f"stream_{letter}", anchor_txn_id=f"event_{letter}",
                     source_txn_ids=(f"event_{letter}",), amount="20.00",
                     cadence={"kind": "calendar_month", "day_of_month": day,
                              "anchor_date": f"2026-03-{day:02d}"})
            for day, letter in ((4, "a"), (6, "b"), (7, "c"), (8, "d"))
        ]
        found = self.sets(*streams)
        self.assertEqual({len(combination) for combination in found}, {0, 1, 2, 3})
        for combination in found:
            self.assertEqual(len({event for _, event in combination}), len(combination))


class SelectionTests(unittest.TestCase):
    """The published ranking order decides between safe plans."""

    def test_an_affordable_request_is_paid_in_full_today(self):
        result = decide()
        self.assertEqual(result.outcome, "pay_now")
        self.assertEqual(result.payment_method, "full_payment")
        self.assertEqual([(item.date, item.amount) for item in result.schedule],
                         [(date(2026, 3, 10), Decimal("500.00"))])
        self.assertEqual(result.cost_cuts, ())
        self.assertEqual(result.earliest_full_payment_date, date(2026, 3, 10))
        self.assertEqual(result.safe_to_pay_today, Decimal("500.00"))

    def test_no_change_plan_outranks_an_equally_safe_plan_with_cuts(self):
        result = decide(streams=(flexible(),), profile=permissive())
        self.assertEqual(result.cost_cuts, ())
        self.assertEqual(result.outcome, "pay_now")

    def test_a_cut_is_used_when_nothing_else_completes_the_request(self):
        result = decide(**needs_a_cut())
        self.assertEqual(result.outcome, "pay_with_plan")
        self.assertEqual(result.payment_method, "full_payment")
        self.assertEqual(len(result.cost_cuts), 1)
        self.assertEqual(result.cost_cuts[0].txn_id, "event_a")
        # Capacity stays the no-change value even though the plan uses a cut.
        self.assertEqual(result.safe_to_pay_today, Decimal("400.00"))
        self.assertIsNone(result.earliest_full_payment_date)

    def test_the_smaller_cut_wins_when_both_actions_make_the_plan_safe(self):
        result = decide(**needs_a_cut())
        # Reducing to the 10.00 floor removes less spending than stopping outright.
        self.assertEqual(result.cost_cuts[0].action, "reduce_to")
        self.assertEqual(result.cost_cuts[0].new_amount, Decimal("10.00"))

    def test_a_redundant_second_cut_is_discarded(self):
        # Either dining stream alone frees enough, so no two-cut plan survives.
        second = flexible("stream_b", anchor_txn_id="event_b",
                          source_txn_ids=("event_b",),
                          cadence={"kind": "calendar_month", "day_of_month": 6,
                                   "anchor_date": "2026-03-06"},
                          active_until="2026-05-10")
        result = decide(streams=(flexible(active_until="2026-05-10"), second),
                        profile=permissive())
        self.assertEqual(len(result.cost_cuts), 1)

    def test_a_safe_wait_outranks_an_immediate_plan_that_needs_cuts(self):
        # Two 1800.00 dining occurrences leave a 1400.00 minimum, so paying today
        # breaches; a 3000.00 credit on 20 May makes the untouched plan safe.
        result = decide(streams=(flexible(amount="1800.00", active_until="2026-05-10"),),
                        flows=(flow("flow_credit", date="2026-05-20", direction="credit",
                                    amount="3000.00"),),
                        profile=permissive(),
                        bill=bill(amount_due="500.00",
                                        due_date=LATE))
        self.assertEqual(result.payment_method, "deferred")
        self.assertEqual(result.outcome, "pay_later")
        self.assertEqual(result.cost_cuts, ())
        self.assertEqual(result.schedule[0].date, date(2026, 5, 20))

    def test_the_cheaper_total_wins_when_both_plans_are_safe(self):
        result = decide(profile=profile(
            approved_methods="full_payment|installments",
            max_installments="6"),
            bill=bill(due_date=LATE))
        # Full payment costs 500.00; the offer totals 525.00 including its fee.
        self.assertEqual(result.payment_method, "full_payment")
        self.assertEqual(result.outcome, "pay_now")

    def test_installments_are_chosen_when_full_payment_is_not_accepted(self):
        result = decide(profile=profile(approved_methods="installments",
                                        max_installments="6"),
                        bill=bill(due_date=LATE))
        self.assertEqual(result.payment_method, "installments")
        self.assertEqual(result.outcome, "pay_with_plan")
        self.assertEqual(len(result.schedule), 3)
        # Capacity and the earliest date ignore the method restriction entirely.
        self.assertEqual(result.earliest_full_payment_date, date(2026, 3, 10))
        self.assertEqual(result.safe_to_pay_today, Decimal("500.00"))

    def test_a_shorter_offer_wins_on_fewer_payments_at_equal_cost(self):
        cheap_long = instalments("payment_option_02", count=3, amount="175.00", fee="25.00")
        cheap_short = instalments("payment_option_03", count=2, amount="262.50", fee="25.00")
        result = choose_decision(state_of(
            profile=profile(approved_methods="installments",
                            max_installments="6"),
            bill=bill(due_date=LATE),
            payment_terms=(option(), cheap_long, cheap_short)))
        self.assertEqual(len(result.schedule), 2)
        self.assertEqual(result.schedule[0].amount, Decimal("262.50"))

    def test_option_ids_compare_by_their_numeric_suffix(self):
        order = sorted(["payment_option_10", "payment_option_2", "payment_option_01"],
                       key=_option_key)
        self.assertEqual(order, ["payment_option_01", "payment_option_2", "payment_option_10"])
        self.assertEqual(_option_key(None), ("", 0, ""))
        self.assertEqual(_option_key("offer"), ("offer", 0, "offer"))

    def test_identical_offers_select_the_lower_option_id_deterministically(self):
        twins = (option(), instalments("payment_option_09"), instalments("payment_option_10"))
        shared = dict(profile=profile(approved_methods="installments",
                                      max_installments="6"),
                      bill=bill(due_date=LATE), payment_terms=twins)
        first = choose_decision(state_of(**shared))
        again = choose_decision(state_of(**dict(shared, payment_terms=tuple(reversed(twins)))))
        self.assertEqual(serialize_plan(first.schedule), serialize_plan(again.schedule))
        self.assertEqual(first.payment_method, "installments")

    def test_an_unaffordable_request_is_no_payment(self):
        result = decide(bill=bill(amount_due="9000.00",
                                        due_date=LATE))
        self.assertEqual(result.outcome, "hold")
        self.assertEqual(result.payment_method, "no_payment")
        self.assertEqual(result.schedule, ())
        self.assertEqual(result.cost_cuts, ())
        self.assertIsNone(result.earliest_full_payment_date)
        self.assertEqual(result.safe_to_pay_today, Decimal("4000.00"))

    def test_capacity_and_earliest_date_survive_a_refusal(self):
        # The amount becomes safe on 1 May, which is after the stated deadline.
        result = decide(flows=(flow("flow_credit", date="2026-05-01", direction="credit",
                                    amount="6000.00"),),
                        bill=bill(amount_due="9000.00",
                                        due_date="2026-03-20"))
        self.assertEqual(result.outcome, "hold")
        self.assertEqual(result.earliest_full_payment_date, date(2026, 5, 1))
        self.assertEqual(result.safe_to_pay_today, Decimal("4000.00"))

    def test_a_reconstruction_failure_is_not_a_financial_rejection(self):
        blocked = state_of(issues=(StateIssue.model_validate({
            "code": "unresolved_amount", "message": "amount unknown",
            "source_refs": ("event_u",), "blocking": True}),))
        with self.assertRaises(UnresolvedStateError) as raised:
            choose_decision(blocked)
        self.assertEqual(raised.exception.code, "unresolved_state")
        self.assertIn("unresolved_amount", str(raised.exception))

    def test_every_recommended_plan_is_replay_verified(self):
        cases = {
            "immediate": {},
            "needs_cut": needs_a_cut(),
            "installments": dict(profile=profile(
                approved_methods="installments",
                max_installments="6"), bill=bill(due_date=LATE)),
            "refused": dict(bill=bill(amount_due="9000.00",
                                            due_date=LATE)),
        }
        for name, overrides in cases.items():
            with self.subTest(case=name):
                state = state_of(**overrides)
                result = choose_decision(state)
                self.assertLessEqual(result.safe_to_pay_today, state.bill.amount_due)
                self.assertGreaterEqual(result.safe_to_pay_today, Decimal(0))
                self.assertLessEqual(len(result.cost_cuts), 3)
                if result.payment_method == "no_payment":
                    self.assertEqual(result.schedule, ())
                    continue
                replay = forecast(state, result.schedule, result.cost_cuts)
                self.assertTrue(replay.safe)
                self.assertTrue(replay.completed)
                self.assertEqual(
                    sum(item.amount for item in result.schedule)
                    >= state.bill.amount_due, True)


class ExplanationTests(unittest.TestCase):
    """Explanations restate verified facts and nothing else."""

    def test_an_immediate_payment_names_the_amount_and_the_floor(self):
        self.assertEqual(
            decide().rationale,
            "Pay USD 500 today. This leaves at least USD 1,000 available over the next 90 days.")

    def test_a_wait_explains_why_paying_earlier_is_unsafe(self):
        result = decide(flows=(flow("flow_credit", date="2026-04-15", direction="credit",
                                    amount="3000.00"),),
                        bill=bill(amount_due="6000.00",
                                        due_date=LATE))
        self.assertEqual(result.rationale,
                         "Pay USD 6,000 in full on 15 April 2026. Paying earlier would take "
                         "the balance below the USD 1,000 minimum.")

    def test_a_refusal_names_the_deadline_and_the_protected_minimum(self):
        result = decide(bill=bill(amount_due="9000.00",
                                        due_date=LATE))
        self.assertEqual(result.rationale,
                         "Do not make this payment by 1 June 2026. No available option keeps "
                         "the USD 1,000 minimum protected across the next 90 days.")

    def test_a_cut_is_named_before_the_payment(self):
        result = decide(**needs_a_cut(
            streams=(cuttable(flexibility="pausable", minimum_allowed_amount=None),)))
        self.assertEqual(result.rationale,
                         "Stop the dining payment, then pay USD 500 today. This leaves at "
                         "least USD 1,000 available over the next 90 days.")

    def test_an_instalment_explanation_states_the_count_start_and_total(self):
        result = decide(profile=profile(approved_methods="installments",
                                        max_installments="6"),
                        bill=bill(due_date=LATE))
        self.assertEqual(result.rationale,
                         "Use 3 installments of USD 175, starting 10 March 2026. The plan pays "
                         "USD 525 in total and leaves at least USD 1,000 available.")

    def test_a_partial_explanation_states_both_payments(self):
        result = decide(
            flows=(flow("flow_debit", date="2026-03-20", amount="1500.00"),
                   flow("flow_credit", date="2026-04-15", direction="credit", amount="3000.00")),
            profile=profile(approved_methods="full_payment|partial_payment"),
            bill=bill(amount_due="3000.00", due_date=LATE))
        self.assertEqual(result.payment_method, "partial_payment")
        self.assertEqual(result.rationale,
                         "Pay USD 2,500 today, then USD 500 on 15 April 2026. This completes "
                         "USD 3,000 by 1 June 2026 and leaves at least USD 1,000 available.")

    def test_explanations_never_promise_or_hedge(self):
        cases = (decide(), decide(**needs_a_cut()),
                 decide(bill=bill(amount_due="9000.00",
                                        due_date=LATE)))
        for result in cases:
            text = result.rationale.lower()
            for banned in ("guarantee", "confidence", "probably", "might", "should be able"):
                self.assertNotIn(banned, text)


class SerializationTests(unittest.TestCase):
    """The eight output columns follow the contract exactly."""

    def test_a_plan_and_an_absent_change_set_serialize_as_documented(self):
        result = decide()
        self.assertEqual(serialize_plan(result.schedule), "2026-03-10:500.00")
        self.assertEqual(serialize_changes(result.cost_cuts), "none")
        self.assertEqual(serialize_plan(()), "none")
        self.assertEqual(serialize_changes(()), "none")

    def test_instalment_plans_are_chronological_and_pipe_separated(self):
        text = serialize_plan(decide(
            profile=profile(approved_methods="installments",
                            max_installments="6"),
            bill=bill(due_date=LATE)).schedule)
        self.assertEqual(text, "2026-03-10:175.00|2026-04-09:175.00|2026-05-09:175.00")
        stamps = [part.split(":")[0] for part in text.split("|")]
        self.assertEqual(stamps, sorted(stamps))

    def test_changes_serialize_with_their_action_and_floor(self):
        stopped = decide(**needs_a_cut(
            streams=(cuttable(flexibility="pausable", minimum_allowed_amount=None),)))
        self.assertEqual(serialize_changes(stopped.cost_cuts), "pause:event_a")
        reduced = decide(**needs_a_cut(streams=(cuttable(flexibility="reducible"),)))
        self.assertEqual(serialize_changes(reduced.cost_cuts),
                         "reduce_to:event_a:10.00")

    def test_the_output_row_has_the_contract_columns_in_order(self):
        row = output_row(decide())
        self.assertEqual(tuple(row), OUTPUT_COLUMNS)
        self.assertEqual(row["safe_to_pay_today"], "500.00")
        self.assertEqual(row["outcome"], "pay_now")
        self.assertEqual(row["payment_method"], "full_payment")
        self.assertEqual(row["earliest_full_payment_date"], "2026-03-10")
        self.assertTrue(all(isinstance(value, str) for value in row.values()))

    def test_an_absent_earliest_date_is_an_empty_cell(self):
        row = output_row(decide(bill=bill(amount_due="9000.00",
                                                due_date=LATE)))
        self.assertEqual(row["earliest_full_payment_date"], "")
        self.assertEqual(row["schedule"], "none")
        self.assertEqual(row["cost_cuts"], "none")

    def test_output_amounts_keep_two_decimal_places(self):
        # 5000 - 3599.999 leaves 1400.001, i.e. 400.001 above the floor.
        row = output_row(decide(flows=(flow("flow_debit", date="2026-04-04",
                                            amount="3599.999"),),
                                bill=bill(amount_due="2000.00",
                                                due_date=LATE)))
        self.assertEqual(row["safe_to_pay_today"], "400.00")


if __name__ == "__main__":
    unittest.main()


class MoneyTextTests(unittest.TestCase):
    """Rupee amounts read the way an Indian finance team writes them."""

    def test_rupees_use_lakh_and_crore_grouping(self):
        from cashgate.decision import _money_text
        self.assertEqual(_money_text("INR", Decimal("3941967")), "INR 39,41,967")
        self.assertEqual(_money_text("INR", Decimal("123456789.5")), "INR 12,34,56,789.50")
        self.assertEqual(_money_text("INR", Decimal("999")), "INR 999")
        self.assertEqual(_money_text("INR", Decimal("-120000")), "INR -1,20,000")

    def test_other_currencies_keep_thousands_grouping(self):
        from cashgate.decision import _money_text
        self.assertEqual(_money_text("USD", Decimal("3941967")), "USD 3,941,967")


if __name__ == "__main__":
    unittest.main()
