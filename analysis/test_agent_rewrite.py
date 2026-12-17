import copy
import unittest
from agent_rewrite import audit, matched, content_hash, fixture, digest


def data():
    req, _, txt = fixture("ini", 4, 3)
    msg = dict(role="assistant", content=txt)
    return [dict(index=i, kind="ini", entries=4, seed=3, fresh=False, target_sha256=content_hash(txt),
                 payload_sha256=digest(req), normalized_payload_sha256=digest(req),
                 content_sha256=content_hash(txt), reply_sha256=digest(msg),
                 status="correct", valid=True, offset_ns=200000000*i, finish="stop",
                 prompt_tokens=127, cached_tokens=120 if i else 0, completion_tokens=32,
                 events=2, headers_ns=50, content_ns=[2000000, 90000000],
                 done_ns=95000000, total_ns=100000000, read_bytes=0, prompt_ms=2,
                 predicted_ms=88, draft_tokens=30, accepted=20) for i in range(3)]


class TestRewrite(unittest.TestCase):
    def test_accepted(self):
        a = data()
        b = copy.deepcopy(a)
        for r in b:
            r.update(total_ns=125000000, draft_tokens=32)
        self.assertAlmostEqual(matched(a, b, True)["reduction_percent"], -25)
        self.assertEqual(matched(a, b, True)["n"], 2)
        self.assertNotIn("stream_tps", audit(b)[0])

    def test_different(self):
        for key, value in (("cached_tokens", 0), ("completion_tokens", 22),
                           ("reply_sha256", "f"*64), ("content_sha256", "0"*64),
                           ("payload_sha256", "d"*64), ("offset_ns", 1), ("accepted", 38),
                           ("target_sha256", "a"*64), ("finish", "length")):
            b = data()
            b[1][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                matched(data(), b, True)
        b = data()
        b[1].update(content_sha256=content_hash("unfinished"), status="different", valid=False)
        self.assertFalse(audit(b)[1]["exact"])
        with self.assertRaises(ValueError):
            matched(b, b)
        with self.assertRaises(ValueError):
            matched(data()[:1], data()[:1], True)
