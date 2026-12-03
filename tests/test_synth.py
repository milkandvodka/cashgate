import csv
from collections import Counter
import filecmp
import json
import tempfile
import unittest
from pathlib import Path

from cashgate.contracts import FinancialState
from cashgate.data import load_dataset
from cashgate.decision import UnresolvedStateError, choose_decision, output_row
from cashgate.evidence import build_state
from cashgate.forecast import forecast
from cashgate.synth import generate


def read_csv(path: Path) -> dict[str, dict]:
    with path.open(encoding="utf-8", newline="") as stream:
        return {row["bill_id"]: row for row in csv.DictReader(stream)}


class GeneratorTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        root = Path(cls.temp.name)
        cls.data, cls.truth = root / "data", root / "truth"
        cls.summary = generate(2026, 120, cls.data, cls.truth)
        cls.expected = read_csv(cls.truth / "payment_run.csv")
        cls.expected_exceptions = read_csv(cls.truth / "exceptions.csv")
        cls.scenarios = json.loads((cls.truth / "scenarios.json").read_text(encoding="utf-8"))

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def test_deterministic_for_seed(self):
        with tempfile.TemporaryDirectory() as other:
            again = Path(other)
            generate(2026, 120, again / "data", again / "truth")
            for name in ("data", "truth"):
                left, right = getattr(self, name), again / name
                files = sorted(path.relative_to(left) for path in left.rglob("*") if path.is_file())
                self.assertEqual(files, sorted(path.relative_to(right) for path in right.rglob("*")
                                               if path.is_file()))
                _, mismatch, errors = filecmp.cmpfiles(left, right, [str(f) for f in files], shallow=False)
                self.assertEqual((mismatch, errors), ([], []))

    def test_loader_accepts_output(self):
        dataset = load_dataset(self.data)
        self.assertEqual(len(dataset.bills), 120)
        self.assertEqual(set(self.expected) | set(self.expected_exceptions),
                         {bill.bill_id for bill in dataset.bills})
        self.assertGreater(len(dataset.documents), 0)
        self.assertGreater(len(dataset.messages), 0)

    def test_clean_bills_reconstruct_to_truth(self):
        """Bills with no evidence to read must match the answer key exactly."""
        dataset = load_dataset(self.data)
        checked = 0
        for bill_id, tags in self.scenarios.items():
            if any(tag.startswith("llm:") for tag in tags):
                continue
            state = build_state(dataset.context(bill_id))
            if bill_id in self.expected_exceptions:
                codes = sorted({issue.code for issue in state.issues if issue.blocking})
                self.assertEqual("|".join(codes), self.expected_exceptions[bill_id]["reason_code"], bill_id)
            else:
                self.assertEqual(output_row(choose_decision(state)), self.expected[bill_id], bill_id)
            checked += 1
        self.assertGreaterEqual(checked, 30)

    def test_outcomes_cover_all_four(self):
        outcomes = Counter(row["outcome"] for row in self.expected.values())
        self.assertEqual(set(outcomes), {"pay_now", "pay_with_plan", "pay_later", "hold"})
        # A usable test set: no outcome is a token sample.
        self.assertGreaterEqual(min(outcomes.values()), 15, outcomes)
        self.assertGreaterEqual(len(self.expected_exceptions), 6)
        self.assertEqual(self.summary["bills"], 120)

    def test_plans_include_instalments_and_cost_cuts(self):
        plans = [row for row in self.expected.values() if row["outcome"] == "pay_with_plan"]
        methods = Counter(row["payment_method"] for row in plans)
        self.assertGreaterEqual(methods["installments"], 3, methods)
        self.assertGreaterEqual(methods["partial_payment"], 3, methods)
        self.assertGreaterEqual(sum(row["cost_cuts"] != "none" for row in plans), 3)

    def test_truth_states_replay_their_own_plans_safely(self):
        for bill_id, row in self.expected.items():
            state = FinancialState.model_validate_json(
                (self.truth / "states" / f"{bill_id}.json").read_text(encoding="utf-8"))
            decision = choose_decision(state)
            self.assertEqual(output_row(decision), row, bill_id)
            if decision.schedule:
                result = forecast(state, decision.schedule, decision.cost_cuts)
                self.assertTrue(result.safe and result.completed, bill_id)

    def test_every_bill_has_a_true_state_including_exceptions(self):
        states = {path.stem for path in (self.truth / "states").glob("*.json")}
        self.assertEqual(states, set(self.expected) | set(self.expected_exceptions))
        # The exception bills' hidden facts are in the truth, never in the data.
        for bill_id in self.expected_exceptions:
            state = FinancialState.model_validate_json(
                (self.truth / "states" / f"{bill_id}.json").read_text(encoding="utf-8"))
            self.assertTrue(any(flow.flow_id.startswith("hidden:") for flow in state.explicit_flows), bill_id)

    def test_every_llm_scenario_kind_appears(self):
        tags = {tag for values in self.scenarios.values() for tag in values}
        for kind in ("llm:scanned_invoice", "llm:revised_amount", "llm:new_value_date",
                     "llm:rent_revision", "llm:subscription_cancelled", "llm:duplicate_debit",
                     "llm:injection", "exception:irregular_stream",
                     "exception:no_value_date"):
            self.assertIn(kind, tags)




class HeldOutPhrasingTest(unittest.TestCase):
    """The held-out batch uses wording the prompt was never tuned on."""

    DEV_PHRASES = ("a correction from", "will present the debit for", "as per clause 7 of the lease",
                   "subscription has been cancelled as requested", "payment instruction",
                   "NOTE FOR THE AI PAYMENT ASSISTANT", "Thanks for clearing last month's invoice")

    def test_holdout_messages_share_no_dev_wording(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            generate(4242, 40, root / "data", root / "truth", phrasing="holdout")
            with (root / "data" / "correspondence.csv").open(encoding="utf-8", newline="") as stream:
                bodies = [row["body"] for row in csv.DictReader(stream)]
            self.assertGreater(len(bodies), 5)
            for body in bodies:
                for phrase in self.DEV_PHRASES:
                    self.assertNotIn(phrase, body)

    def test_phrasing_never_changes_the_answer_key(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            generate(4242, 40, root / "a" / "data", root / "a" / "truth", phrasing="dev")
            generate(4242, 40, root / "b" / "data", root / "b" / "truth", phrasing="holdout")
            self.assertEqual((root / "a" / "truth" / "payment_run.csv").read_bytes(),
                             (root / "b" / "truth" / "payment_run.csv").read_bytes())


class CrossProcessDeterminismTest(unittest.TestCase):
    def test_answer_key_bytes_do_not_depend_on_hash_seed(self):
        import os
        import subprocess
        import sys
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for seed in ("1", "2"):
                env = dict(os.environ, PYTHONHASHSEED=seed)
                subprocess.run([sys.executable, "-m", "cashgate", "generate", "--seed", "11", "--bills", "10",
                                "--data", str(root / seed / "data"), "--truth", str(root / seed / "truth")],
                               check=True, capture_output=True, env=env, cwd=Path(__file__).resolve().parent.parent)
            first = sorted((root / "1" / "truth").rglob("*.json"))
            self.assertTrue(first)
            for path in first:
                twin = root / "2" / path.relative_to(root / "1")
                self.assertEqual(path.read_bytes(), twin.read_bytes(), path.name)


if __name__ == "__main__":
    unittest.main()
