import importlib.util
from pathlib import Path
import unittest
from agent_prefill import report, account

where = Path(__file__).resolve().parents[1]/"experiments/agent/prefill/counters.py"
spec = importlib.util.spec_from_file_location("verify_prefill", where)
markers = importlib.util.module_from_spec(spec)
spec.loader.exec_module(markers)


class Audit(unittest.TestCase):
    def test_recorded(self):
        r = report()
        self.assertEqual(r["matched_first_reply"], {"host8": True, "large": False})
        self.assertEqual(r["verified_rows_and_element_floors"], {
            "group": (509091, 0), "amx": (522699, 5461619456),
            "large": (248610, 4674059264), "host8": (0, 3424715264)})

    def test_flags(self):
        self.assertEqual(account({"group": dict(assigned=16, verified=16)}, "group"), (16, 0))
        for which, verified in [("group", 0), ("amx", 16), ("large", 3), ("host8", 16)]:
            with self.assertRaises(ValueError):
                account({"group": dict(assigned=16, verified=verified)}, which)

    def test_bad_logs(self):
        group = "S4 final grouped 16 verified=16"
        amx = "S4 AMX calls=1 positions=8 elements=18432 verify=1"
        for data in ([], [amx], [group, group], [group, "S4 AMX mismatch at a layer"],
                     [group, amx, amx], ["S4 final grouped 10 verified=9"],
                     ["S4 final grouped 4 verified=0"], ["S4 grouped mismatch", group]):
            with self.assertRaises(ValueError):
                markers.counters(data)
        got = markers.counters([amx, "other log line", group])
        self.assertEqual(account(got, "amx"), (16, 18432))
