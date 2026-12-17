import io
import json
import hashlib
from pathlib import Path
import sys
import types
import unittest
from unittest.mock import patch

import agentx_long_inputs as source
from agentx_session import select, digest


class ExtensionTests(unittest.TestCase):
    def test_selection(self):
        rows = [dict(index=i, tokens=132096, offset_s=i*0.35,
                     payload=source.payload("fixture"+str(i), 40)) for i in range(3)]
        catalog = [dict(index=r["index"], tokens=r["tokens"], offset_s=r["offset_s"], max_tokens=40,
                        payload_sha256=digest(r["payload"])) for r in rows]
        self.assertEqual(select(rows, catalog, [0, 2], "arrival"), [rows[0], rows[2]])
        for ids in ([], [1, 0], [2, 2], [3], list(range(7))):
            with self.assertRaises(ValueError):
                select(rows, catalog, ids, "serial")
        for mode in ("tail", "first"):
            with self.assertRaises(ValueError):
                select(rows, catalog, [1], mode)
        for change in (dict(tokens=131071), dict(payload=source.payload("altered", 40))):
            with self.assertRaises(ValueError):
                select([dict(rows[0], **change)] + rows[1:], catalog, [1], "arrival")

    def test_source(self):
        raw = b"".join(json.dumps(dict(id=trace, hash_id_scope="local", block_size=64,
                                         requests=list(range(355)))).encode()+b"\n"
                       for trace, _ in source.CASES.values())
        module = types.SimpleNamespace(open=lambda *args: io.BytesIO(raw))
        with patch.dict(sys.modules, {"zstandard": module}), patch.object(
                source, "SHA", hashlib.sha256(raw).hexdigest()):
            self.assertEqual(source.select(None), {"long":[282,283,284], "mid":[11,12,13]})
            self.assertEqual(source.select(None, True), {"long": list(source.EXTENSIONS)})
        path = Path(__file__).resolve().parents[1]/"measurements/agent-ttot/extensions/catalog.json"
        rows = json.loads(path.read_text())
        self.assertEqual([r["index"] for r in rows], list(source.EXTENSIONS))
        self.assertEqual(rows[7]["tokens"]-rows[2]["tokens"], 1664)
        self.assertEqual(rows[15]["max_tokens"], 592)
