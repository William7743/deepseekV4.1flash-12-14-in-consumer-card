import copy
import json
import unittest

import agent_long as ax


class LongContext(unittest.TestCase):
    def setUp(self):
        self.root = ax.D/"ag3long"
        self.rows = ax.load(self.root/"long-arrival.jsonl")
        self.events = ax.load(self.root/"events.jsonl")

    def test_cold_arrival(self):
        result = ax.audit(self.rows, "arrival")
        self.assertEqual(result["cached"], [0,132095,132159])
        self.assertAlmostEqual(result["seconds"],3013.437627,6)
        self.assertEqual(result["seconds"], max(result["completed_s"]))
        self.assertLess(result["seconds"],sum(result["ttot"])/2)
        self.assertAlmostEqual(result["read_gb"],525.48839,5)
        self.assertEqual([r["text_sha256"] for r in self.rows], [
            "ac963781257fad769ef84999a7107907010eb3c7e92c4077c176f7eb37eee762",
            "cf7d6e2d9597eee2b11b3e1d808936fdde8d0f37190575a17697bb21faf71cbd",
            "4ab728ccae52117e1320cfc5c4a6d3ab626bc7965f2696dc311115dbeb4a6009"])
        changed = copy.deepcopy(self.rows)
        changed[0]["text_sha256"] = "ab"*32
        self.assertEqual(ax.audit(changed,"arrival",self.rows)["matches"], [False,True,True])

    def test_invalid(self):
        for k, v in (("prompt_tokens",131071), ("payload_sha256","0"*64), ("read_bytes",7),
                     ("cached_tokens",1), ("completion_tokens",26), ("source_offset_s",0.01)):
            with self.subTest(key=k), self.assertRaises(ValueError):
                ax.audit([dict(self.rows[0], **{k:v})]+self.rows[1:], "arrival")
        for k, v in (("slot_tokens",132150), ("dispatch_us",40), ("release_us",0)):
            with self.subTest(key=k), self.assertRaises(ValueError):
                ax.dispatch(self.rows,[self.events[0],dict(self.events[1],**{k:v}),self.events[2]])

    def test_slot(self):
        result = ax.dispatch(self.rows,self.events)
        self.assertAlmostEqual(result[1]["slot_s"],28.800655,5)
        self.assertAlmostEqual(result[2]["extra_before_dispatch_s"],2812.0035,4)
        self.assertTrue(all(abs(x["residual_s"])<0.27 for x in result))

    def test_observations(self):
        samples = ax.load(self.root/"stats.jsonl")
        report = ax.checkpoints(samples)
        self.assertIn((131073,2914.49), report["markers"])
        self.assertEqual(report["oom_kills"],0)
        self.assertEqual(report["last_gpu_marker"],1050)
        for k in ("age_s","cpu_s","reads","faults","oom"):
            altered = list(samples)
            altered[-1] = dict(altered[-1],**{k:1 if k=="oom" else 0})
            with self.subTest(key=k), self.assertRaises(ValueError):
                ax.checkpoints(altered)

    def test_draft_types(self):
        data=json.loads((ax.D/"draft-types.json").read_text())
        rows=[v for g in data["types"].values() for v in g.values()]
        self.assertEqual(sum(r["tensors"] for r in rows),data["tensors"])
        self.assertEqual(data["tensors"],78)
        self.assertEqual(data["types"]["routed_experts"]["MXFP4"]["tensors"],9)
        self.assertLess(sum(r["bytes"] for r in rows),data["size"])
