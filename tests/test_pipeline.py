import csv
import json
import os
import tempfile
from decimal import Decimal
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

from cashgate.cli import main
from cashgate.contracts import EXCEPTION_COLUMNS, OUTPUT_COLUMNS
from cashgate.pipeline import run_payment_run, verify_run
from helpers import base_tables, ledger_row, write_dataset


class FakeClient:
    """Stands in for the Ollama client: returns a fixed reply or raises."""

    def __init__(self, content='{"claims": []}', error=None):
        self.content, self.error, self.calls = content, error, 0

    def chat(self, **kwargs):
        self.calls += 1
        if self.error is not None:
            raise self.error
        return {"model": "deepseek-v4.1-flash", "message": {"content": self.content},
                "prompt_eval_count": 100, "eval_count": 10}


def read_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def with_second_bill(tables):
    """bill_2 for the same entity, with a vendor email that only it can see."""
    tables["bills.csv"].append(tables["bills.csv"][0] | {
        "bill_id": "bill_2", "amount_due": "20000.00", "bill_text": "Freight invoice FR-9."})
    tables["payment_terms.csv"].append(tables["payment_terms.csv"][0] | {
        "term_id": "term_2", "bill_id": "bill_2", "installment_amount": "20000.00",
        "total_payable": "20000.00"})
    tables["correspondence.csv"] = [{
        "message_id": "msg_1", "entity_id": "ent_1", "bill_id": "bill_2", "related_txn_id": "",
        "sent_at": "2026-11-29T10:00:00+05:30", "channel": "vendor_email",
        "body": "Please find freight invoice FR-9 attached."}]
    return tables


class PipelineTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        root = Path(self.temp.name)
        self.data, self.out, self.artifacts = root / "data", root / "out", root / "artifacts"

    def tearDown(self):
        self.temp.cleanup()

    def test_clean_bill_is_decided(self):
        write_dataset(self.data)
        summary = run_payment_run(self.data, self.out, self.artifacts, client=None)
        rows = read_csv(self.out / "payment_run.csv")
        self.assertEqual(list(rows[0]), list(OUTPUT_COLUMNS))
        self.assertEqual([(row["bill_id"], row["outcome"]) for row in rows], [("bill_1", "pay_now")])
        self.assertEqual(read_csv(self.out / "exceptions.csv"), [])
        self.assertEqual(summary["decided"], 1)
        self.assertEqual(summary["exceptions"], 0)

    def test_unresolved_bill_goes_to_exceptions(self):
        tables = base_tables()
        tables["bank_ledger.csv"].append(ledger_row(
            "vendor_open", category="contractor", status="pending", settlement_date="",
            txn_date="2026-11-28"))
        write_dataset(self.data, tables)
        client = FakeClient()
        run_payment_run(self.data, self.out, self.artifacts, client=client)
        self.assertEqual(client.calls, 0)  # nothing to read, so the model is never asked
        self.assertEqual(read_csv(self.out / "payment_run.csv"), [])
        [row] = read_csv(self.out / "exceptions.csv")
        self.assertEqual(list(row), list(EXCEPTION_COLUMNS))
        self.assertEqual(row["bill_id"], "bill_1")
        self.assertEqual(row["reason_code"], "unresolved_settlement_date")
        self.assertIn("vendor_open", row["source_ids"])

    def test_missing_model_makes_evidence_bills_exceptions(self):
        write_dataset(self.data, with_second_bill(base_tables()))
        run_payment_run(self.data, self.out, self.artifacts, client=None)
        [row] = read_csv(self.out / "exceptions.csv")
        self.assertEqual((row["bill_id"], row["reason_code"]), ("bill_2", "model_unavailable"))

    def test_provider_failure_isolated_to_one_bill(self):
        write_dataset(self.data, with_second_bill(base_tables()))
        client = FakeClient(error=RuntimeError("connection reset"))
        summary = run_payment_run(self.data, self.out, self.artifacts, client=client)
        self.assertEqual([row["bill_id"] for row in read_csv(self.out / "payment_run.csv")], ["bill_1"])
        [row] = read_csv(self.out / "exceptions.csv")
        self.assertEqual((row["bill_id"], row["reason_code"]), ("bill_2", "provider_error"))
        self.assertEqual((summary["decided"], summary["exceptions"]), (1, 1))

    def test_audit_file_written(self):
        write_dataset(self.data)
        run_payment_run(self.data, self.out, self.artifacts, client=None)
        audit = json.loads((self.out / "audit" / "bill_1.json").read_text(encoding="utf-8"))
        self.assertEqual(audit["bill_id"], "bill_1")
        self.assertEqual(audit["decision"]["outcome"], "pay_now")
        self.assertIsNone(audit["exception"])
        self.assertFalse(audit["evidence"]["read_by_model"])
        categories = {item["category"] for item in audit["cash_state"]["recurring"]}
        self.assertEqual(categories, {"rent", "sales_settlement"})
        self.assertGreaterEqual(audit["chosen_plan"]["lowest_projected_balance"], "100000")

    def test_audit_carries_daily_lows_for_the_chart(self):
        write_dataset(self.data)
        run_payment_run(self.data, self.out, self.artifacts, client=None)
        audit = json.loads((self.out / "audit" / "bill_1.json").read_text(encoding="utf-8"))
        before, after = audit["baseline"]["daily_low"], audit["chosen_plan"]["daily_low"]
        self.assertEqual((len(before), len(after)), (91, 91))
        # Paying 50,000 today lowers every later day by exactly that amount.
        self.assertEqual(Decimal(before[0]) - Decimal(after[0]), Decimal("50000.00"))
        self.assertEqual(min(after, key=Decimal), audit["chosen_plan"]["lowest_projected_balance"])

    def test_decision_ledger_chain_verifies(self):
        write_dataset(self.data, with_second_bill(base_tables()))
        run_payment_run(self.data, self.out, self.artifacts, client=None)
        lines = (self.out / "decision_ledger.jsonl").read_text(encoding="utf-8").splitlines()
        self.assertEqual([json.loads(line)["bill_id"] for line in lines], ["bill_1", "bill_2"])
        result = verify_run(self.out)
        self.assertEqual((result["ok"], result["entries"], result["problem"]), (True, 2, None))

    def test_edited_payment_row_is_detected(self):
        write_dataset(self.data)
        run_payment_run(self.data, self.out, self.artifacts, client=None)
        path = self.out / "payment_run.csv"
        path.write_text(path.read_text(encoding="utf-8").replace("pay_now", "hold"), encoding="utf-8")
        result = verify_run(self.out)
        self.assertFalse(result["ok"])
        self.assertIn("bill_1", result["problem"])

    def test_edited_ledger_entry_breaks_the_chain(self):
        write_dataset(self.data, with_second_bill(base_tables()))
        run_payment_run(self.data, self.out, self.artifacts, client=None)
        path = self.out / "decision_ledger.jsonl"
        first, second = path.read_text(encoding="utf-8").splitlines()
        entry = json.loads(first)
        entry["record"]["outcome"] = "hold"
        path.write_text(json.dumps(entry) + "\n" + second + "\n", encoding="utf-8")
        result = verify_run(self.out)
        self.assertFalse(result["ok"])
        self.assertIn("entry 1", result["problem"])

    def test_edited_audit_file_is_detected(self):
        write_dataset(self.data)
        run_payment_run(self.data, self.out, self.artifacts, client=None)
        path = self.out / "audit" / "bill_1.json"
        path.write_text(path.read_text(encoding="utf-8").replace("pay_now", "pay_later"), encoding="utf-8")
        self.assertIn("audit", verify_run(self.out)["problem"])

    def test_forged_duplicate_payment_row_is_detected(self):
        write_dataset(self.data)
        run_payment_run(self.data, self.out, self.artifacts, client=None)
        path = self.out / "payment_run.csv"
        header, row = path.read_text(encoding="utf-8").splitlines()
        forged = row.replace("pay_now", "pay_now", 1).replace("bill_1,", "bill_1,", 1)
        path.write_text("\n".join([header, forged.replace(row.split(",")[1], "1.00", 1), row]) + "\n",
                        encoding="utf-8")
        result = verify_run(self.out)
        self.assertFalse(result["ok"])
        self.assertIn("more than once", result["problem"])

    def test_payment_row_for_an_exception_bill_is_detected(self):
        write_dataset(self.data, with_second_bill(base_tables()))
        run_payment_run(self.data, self.out, self.artifacts, client=None)
        path = self.out / "payment_run.csv"
        header, row = path.read_text(encoding="utf-8").splitlines()
        path.write_text("\n".join([header, row, row.replace("bill_1", "bill_2")]) + "\n", encoding="utf-8")
        result = verify_run(self.out)
        self.assertFalse(result["ok"])
        self.assertIn("bill_2", result["problem"])

    def test_verify_reports_the_chain_head(self):
        write_dataset(self.data)
        run_payment_run(self.data, self.out, self.artifacts, client=None)
        last = json.loads((self.out / "decision_ledger.jsonl").read_text(encoding="utf-8").splitlines()[-1])
        self.assertEqual(verify_run(self.out)["head"], last["hash"])

    def test_replay_rebuilds_a_run_from_cached_readings_without_a_model(self):
        write_dataset(self.data, with_second_bill(base_tables()))
        run_payment_run(self.data, self.out, self.artifacts, client=FakeClient())
        replayed = self.out.parent / "replayed"
        run_payment_run(self.data, replayed, self.artifacts, client=None, replay=True)
        for name in ("payment_run.csv", "exceptions.csv", "decision_ledger.jsonl", "audit/bill_2.json"):
            self.assertEqual((self.out / name).read_bytes(), (replayed / name).read_bytes(), name)

    def test_replay_without_a_cached_reading_is_an_exception(self):
        write_dataset(self.data, with_second_bill(base_tables()))
        run_payment_run(self.data, self.out, self.artifacts, client=None, replay=True)
        [row] = read_csv(self.out / "exceptions.csv")
        self.assertEqual((row["bill_id"], row["reason_code"]), ("bill_2", "not_cached"))

    def test_cli_verify_exit_code_follows_the_chain(self):
        write_dataset(self.data)
        run_payment_run(self.data, self.out, self.artifacts, client=None)
        with redirect_stdout(StringIO()), patch("cashgate.cli.load_env_file"):
            self.assertEqual(main(["verify", "--out", str(self.out)]), 0)
        audit = self.out / "audit" / "bill_1.json"
        audit.write_text(audit.read_text(encoding="utf-8") + " ", encoding="utf-8")
        with redirect_stdout(StringIO()), patch("cashgate.cli.load_env_file"):
            self.assertEqual(main(["verify", "--out", str(self.out)]), 2)

    def test_cli_run_without_key_writes_outputs(self):
        write_dataset(self.data)
        env = {key: value for key, value in os.environ.items() if key != "OLLAMA_API_KEY"}
        with patch.dict(os.environ, env, clear=True), redirect_stdout(StringIO()) as printed, \
                patch("cashgate.cli.load_env_file"):
            code = main(["run", "--data", str(self.data), "--out", str(self.out),
                         "--artifacts", str(self.artifacts)])
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(printed.getvalue())["decided"], 1)
        self.assertTrue((self.out / "payment_run.csv").is_file())


if __name__ == "__main__":
    unittest.main()
