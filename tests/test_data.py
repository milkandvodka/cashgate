import tempfile
import unittest
from decimal import Decimal
from pathlib import Path

from cashgate.data import DataValidationError, load_dataset
from helpers import base_tables, ledger_row, write_dataset


class LoaderTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name) / "data"

    def tearDown(self):
        self.temp.cleanup()

    def test_loads_minimal_dataset(self):
        dataset = load_dataset(write_dataset(self.root))
        self.assertEqual([bill.bill_id for bill in dataset.bills], ["bill_1"])
        context = dataset.context("bill_1")
        self.assertEqual(context.bill.amount_due, Decimal("50000.00"))
        self.assertEqual(len(context.events), 9)
        self.assertEqual(len(context.payment_terms), 1)

    def test_rejects_wrong_header(self):
        write_dataset(self.root)
        path = self.root / "bills.csv"
        path.write_text(path.read_text(encoding="utf-8").replace("amount_due", "amount", 1),
                        encoding="utf-8")
        with self.assertRaisesRegex(DataValidationError, "bills.csv"):
            load_dataset(self.root)

    def test_pending_without_value_date_loads(self):
        tables = base_tables()
        tables["bank_ledger.csv"].append(ledger_row(
            "vendor_open", category="contractor", status="pending", settlement_date="",
            txn_date="2026-11-28"))
        dataset = load_dataset(write_dataset(self.root, tables))
        self.assertIsNone(dataset.events["vendor_open"].settlement_date)

    def test_blank_amount_requires_document(self):
        tables = base_tables()
        tables["bank_ledger.csv"].append(ledger_row(
            "vendor_scan", category="contractor", status="pending", amount="",
            settlement_date="2026-12-10"))
        with self.assertRaisesRegex(DataValidationError, "amount"):
            load_dataset(write_dataset(self.root, tables))

    def test_context_excludes_future_correspondence(self):
        tables = base_tables()
        tables["correspondence.csv"] = [
            {"message_id": "msg_past", "entity_id": "ent_1", "bill_id": "", "related_txn_id": "",
             "sent_at": "2026-11-30T10:00:00+05:30", "channel": "vendor_email", "body": "Noted."},
            {"message_id": "msg_future", "entity_id": "ent_1", "bill_id": "", "related_txn_id": "",
             "sent_at": "2026-12-05T10:00:00+05:30", "channel": "vendor_email", "body": "Later."},
        ]
        context = load_dataset(write_dataset(self.root, tables)).context("bill_1")
        self.assertEqual([row.message_id for row in context.messages], ["msg_past"])




class SafeIdentifierTest(unittest.TestCase):
    def test_bill_id_must_be_a_safe_file_name(self):
        with tempfile.TemporaryDirectory() as folder:
            tables = base_tables()
            tables["bills.csv"][0]["bill_id"] = "../../escape"
            tables["payment_terms.csv"][0]["bill_id"] = "../../escape"
            with self.assertRaisesRegex(DataValidationError, "bill_id"):
                load_dataset(write_dataset(Path(folder) / "data", tables))


if __name__ == "__main__":
    unittest.main()
