import unittest

from pass_cost import generation
from pass_cost_cpu import micro, streams


class PassTraceTest(unittest.TestCase):
    def setUp(self):
        self.row = {"completion_tokens": 7, "accepted": 4, "draft_tokens": 5}
        self.log = (
            "S19 dispatch class=0 position_limit=2\n"
            "S19 dispatch class=1 position_limit=4\n"
            "PC64 width=5 replay=0 follow=0\n"
            "PC61 width=5 rollback=1 replay=0 trim=0 restore=0 copied=0\n"
            "PC65 layers=500 values=10240 checked=0\n"
            "PC64 width=0 replay=0 follow=1\n"
            "S19 dispatch class=0 position_limit=2\n"
            "PC64 width=2 replay=0 follow=0\n"
        )

    def test_include_single_token_step(self):
        result = generation(self.log, self.row)
        self.assertEqual(result["calls"], 2)
        self.assertEqual(result["total_target_positions"], 7)
        self.assertEqual(result["followups"], 1)
        self.assertEqual(result["rollbacks"], 1)

    def test_reject_bad_stream(self):
        for old,new in (("width=0","width=1"),("checked=0","checked=1"),
                        ("copied=0","copied=1"),("width=5 rollback","width=4 rollback"),
                        ("S19 dispatch class=1","no code"),("restore=0","restore=1")):
            with self.subTest(field=old), self.assertRaises(ValueError):
                generation(self.log.replace(old,new), self.row)
        with self.assertRaises(ValueError):
            generation(self.log, dict(self.row, accepted=3))
        with self.assertRaises(ValueError):
            generation(self.log, dict(self.row, draft_tokens=4))

    def test_incomplete_repeated_bench(self):
        with self.assertRaises(ValueError):
            micro([])
        with self.assertRaises(ValueError):
            micro([dict(kernel="gate",width="3",stream="1",rep="0",first="0",
                        baseline_ns="1",candidate_ns="0")])

    def test_incomplete_model_set(self):
        with self.assertRaises(ValueError):
            streams([])


if __name__=="__main__":
    unittest.main()
