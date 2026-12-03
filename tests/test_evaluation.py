import csv
import shutil
import tempfile
from decimal import Decimal
import unittest
from pathlib import Path

from cashgate.contracts import EXCEPTION_COLUMNS, OUTPUT_COLUMNS
from cashgate.evaluation import evaluate, write_report
from cashgate.synth import generate


def read(path: Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def write(path: Path, columns, rows) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


class EvaluationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        root = Path(cls.temp.name)
        cls.data, cls.truth = root / "data", root / "truth"
        generate(7, 30, cls.data, cls.truth)
        cls.expected = read(cls.truth / "payment_run.csv")
        cls.expected_exceptions = read(cls.truth / "exceptions.csv")

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def run_dir(self, rows, exceptions) -> Path:
        folder = Path(tempfile.mkdtemp(dir=self.temp.name))
        write(folder / "payment_run.csv", OUTPUT_COLUMNS, rows)
        write(folder / "exceptions.csv", EXCEPTION_COLUMNS, exceptions)
        return folder

    def score(self, folder: Path) -> dict:
        return evaluate(self.data, self.truth, folder, folder / "no_ledger.jsonl")

    def test_perfect_run_scores_one(self):
        result = self.score(self.run_dir(self.expected, self.expected_exceptions))
        headline = result["headline"]
        self.assertEqual(headline["decision_match_rate"], 1.0)
        self.assertEqual((headline["exception_precision"], headline["exception_recall"]), (1.0, 1.0))
        self.assertEqual(headline["unsafe_payments"], 0)
        self.assertEqual(result["field_match"]["schedule"], f"{len(self.expected)}/{len(self.expected)}")

    def test_unsafe_plan_detected_against_truth(self):
        rows = [dict(row) for row in self.expected]
        held = next(row for row in rows if row["outcome"] == "hold")
        bill = next(item for item in read(self.data / "bills.csv") if item["bill_id"] == held["bill_id"])
        held.update(outcome="pay_now", payment_method="full_payment",
                    schedule=f"{bill['run_date']}:{bill['amount_due']}",
                    earliest_full_payment_date=bill["run_date"])
        result = self.score(self.run_dir(rows, self.expected_exceptions))
        self.assertEqual(result["headline"]["unsafe_payments"], 1)
        self.assertEqual([item["bill_id"] for item in result["unsafe"]], [held["bill_id"]])
        self.assertLess(result["headline"]["decision_match_rate"], 1.0)

    def test_a_decided_exception_bill_is_replayed_on_the_truth(self):
        missed, *kept = self.expected_exceptions
        bill = next(item for item in read(self.data / "bills.csv") if item["bill_id"] == missed["bill_id"])
        entity = next(item for item in read(self.data / "entities.csv") if item["entity_id"] == bill["entity_id"])
        reckless = dict(self.expected[0]) | {
            "bill_id": missed["bill_id"], "outcome": "pay_now", "payment_method": "full_payment",
            "schedule": f"{bill['run_date']}:{Decimal(entity['cash_balance']) * 2}",
            "earliest_full_payment_date": bill["run_date"], "cost_cuts": "none"}
        result = self.score(self.run_dir(self.expected + [reckless], kept))
        self.assertIn(missed["bill_id"], [item["bill_id"] for item in result["unsafe"]])
        self.assertEqual(result["headline"]["unsafe_payments"], 1)

    def test_exception_precision_recall(self):
        missed, *kept = self.expected_exceptions
        wrongly_flagged = self.expected[0]
        rows = self.expected[1:] + [wrongly_flagged | {"bill_id": missed["bill_id"]}]
        exceptions = kept + [{"bill_id": wrongly_flagged["bill_id"], "reason_code": "irregular_stream",
                              "detail": "", "source_ids": ""}]
        headline = self.score(self.run_dir(rows, exceptions))["headline"]
        expected_count = len(self.expected_exceptions)
        self.assertAlmostEqual(headline["exception_recall"], round((expected_count - 1) / expected_count, 4))
        self.assertAlmostEqual(headline["exception_precision"], round((expected_count - 1) / expected_count, 4))
        self.assertEqual(headline["decided_but_unresolvable"], 1)

    def test_baseline_ladder_replays_naive_policies_on_the_true_ledger(self):
        ladder = self.score(self.run_dir(self.expected, self.expected_exceptions))["ladder"]
        self.assertEqual(list(ladder), ["pay_on_due_date", "balance_check", "ledger_only", "cashgate"])
        holds = sum(row["outcome"] == "hold" for row in self.expected)
        # A bill with no safe plan breaches the reserve if it is paid in full when due.
        self.assertGreaterEqual(ladder["pay_on_due_date"]["unsafe"], holds)
        self.assertEqual(ladder["pay_on_due_date"]["approved"], len(self.expected))
        self.assertEqual(ladder["cashgate"]["unsafe"], 0)
        self.assertEqual(ladder["cashgate"]["missed_payable"], 0)
        for row in ladder.values():
            self.assertLessEqual(row["unsafe"], row["approved"])
        self.assertGreater(Decimal(ladder["pay_on_due_date"]["reserve_shortfall"]), 0)
        # Without reading evidence, the bills whose facts sit in emails or scans go unresolved.
        self.assertGreater(ladder["ledger_only"]["unresolved"], 0)

    def test_report_written(self):
        result = self.score(self.run_dir(self.expected, self.expected_exceptions))
        folder = Path(tempfile.mkdtemp(dir=self.temp.name))
        write_report(result, folder / "report.md")
        text = (folder / "report.md").read_text(encoding="utf-8")
        self.assertIn("Decision match rate", text)
        self.assertIn("Exceptions", text)
        self.assertIn("Compared with simpler controllers", text)
        self.assertIn("95% CI", text)

    def test_report_writes_rupees_in_lakh_and_crore(self):
        result = self.score(self.run_dir(self.expected, self.expected_exceptions))
        result["ladder"]["pay_on_due_date"]["reserve_shortfall"] = "152907385.40"
        folder = Path(tempfile.mkdtemp(dir=self.temp.name))
        write_report(result, folder / "report.md")
        self.assertIn("15,29,07,385", (folder / "report.md").read_text(encoding="utf-8"))

    def test_match_rate_carries_a_wilson_interval(self):
        headline = self.score(self.run_dir(self.expected, self.expected_exceptions))["headline"]
        low, high = headline["decision_match_ci"]
        self.assertEqual(high, 1.0)
        # Wilson lower bound for n out of n at 95%: n / (n + 1.96^2).
        n = len(self.expected)
        self.assertAlmostEqual(low, round(n / (n + 1.96 ** 2), 4), places=4)


if __name__ == "__main__":
    unittest.main()
