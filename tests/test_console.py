import json
import re
import tempfile
import unittest
from pathlib import Path

from cashgate.console import build_console
from cashgate.pipeline import run_payment_run
from helpers import write_dataset


def embedded(html: str) -> dict:
    match = re.search(r'<script type="application/json" id="run-data">(.*?)</script>', html, re.S)
    return json.loads(match.group(1))


class ConsoleTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        root = Path(self.temp.name)
        self.data, self.out = root / "data", root / "out"
        write_dataset(self.data)
        run_payment_run(self.data, self.out, root / "artifacts", client=None)

    def tearDown(self):
        self.temp.cleanup()

    def test_console_embeds_every_bill_with_its_cash_line(self):
        page = build_console(self.data, self.out, self.out / "console.html")
        html = page.read_text(encoding="utf-8")
        payload = embedded(html)
        [bill] = payload["bills"]
        self.assertEqual(bill["id"], "bill_1")
        self.assertEqual(bill["outcome"], "pay_now")
        self.assertEqual((len(bill["baseline"]), len(bill["plan"])), (91, 91))
        self.assertEqual(bill["reserve"], "100000.00")
        self.assertIsNone(payload["report"])

    def test_console_carries_no_local_paths(self):
        html = build_console(self.data, self.out, self.out / "console.html").read_text(encoding="utf-8")
        self.assertNotIn(self.temp.name, html)
        self.assertNotIn(str(Path(self.temp.name)).replace("\\", "/"), html)

    def test_console_includes_the_report_when_present(self):
        (self.out / "report.json").write_text(json.dumps({"headline": {"bills": 1}, "ladder": {}}),
                                             encoding="utf-8")
        payload = embedded(build_console(self.data, self.out, self.out / "console.html").read_text(encoding="utf-8"))
        self.assertEqual(payload["report"]["headline"]["bills"], 1)

    def test_closing_script_tags_in_text_cannot_break_out(self):
        bills = self.data / "bills.csv"
        bills.write_text(bills.read_text(encoding="utf-8").replace(
            "packaging stock.", "packaging stock </script><script>alert(1)</script>"), encoding="utf-8")
        run_payment_run(self.data, self.out, Path(self.temp.name) / "artifacts", client=None)
        html = build_console(self.data, self.out, self.out / "console.html").read_text(encoding="utf-8")
        self.assertEqual(html.count("</script>"), 2)  # the data block and the app script only
        self.assertIn("alert(1)", embedded(html)["bills"][0]["text"])


if __name__ == "__main__":
    unittest.main()
