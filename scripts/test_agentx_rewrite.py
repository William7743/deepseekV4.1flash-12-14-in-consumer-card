import unittest
from agentx_rewrite import fixture, classify


class Rewrite(unittest.TestCase):
    def test_edits(self):
        for kind in ("python", "ini"):
            for entries in (3, 18, 128):
                req, src, target = fixture(kind, entries, 173)
                self.assertTrue(req["messages"][1]["content"].endswith(src))
                self.assertNotIn(target, str(req["messages"]))
                self.assertEqual(len(src.splitlines()), len(target.splitlines()))
                self.assertEqual(sum(x!=y for x, y in zip(src.splitlines(), target.splitlines())), 2)
                self.assertEqual(classify(target+"\n", src, target, "stop", []), "correct")
                self.assertEqual(classify(src, src, target, "stop", []), "unmodified")
                self.assertEqual(classify(target+" ", src, target, "stop", []), "different")
                self.assertEqual(classify("```\n"+target+"\n```", src, target, "stop", []), "wrapped")
                self.assertEqual(classify(target, src, target, "stop", [{}]), "incomplete")
                self.assertEqual(classify(target, src, target, "length", []), "incomplete")
                self.assertEqual(fixture(kind, entries, 173), (req, src, target))
                self.assertNotEqual(fixture(kind, entries, 175)[1], src)

    def test_invalid_input(self):
        for args in (("c", 8, 0), ("ini", 2, 1), ("python", 129, 2)):
            with self.assertRaises(ValueError):
                fixture(*args)


if __name__ == "__main__":
    unittest.main()
