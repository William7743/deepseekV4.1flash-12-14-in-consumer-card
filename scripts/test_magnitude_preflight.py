"""A model being recognized does not imply usable device support."""

import json
import unittest
from pathlib import Path

from magnitude_preflight import EXPECTED, summarize


class PreflightTest(unittest.TestCase):
    def test_host_record(self):
        p = (
            Path(__file__).resolve().parents[1]
            / "measurements/residency/engine/magnitude.json"
        )
        anchor = json.loads(p.read_text(encoding="utf8"))
        self.assertTrue(anchor.pop("folder_settings_restored"))
        catalog = {
            "models": [
                dict(
                    storageBytes=EXPECTED,
                    origin="private",
                    presentation={
                        "variantLabel": "Q2_K_S",
                        "displayName": anchor["model"],
                    },
                    servingState={
                        "_tag": "Assessed",
                        "metadata": anchor["metadata"],
                        "assessment": anchor["assessment"],
                    },
                )
            ]
        }
        hw = {
            "hardware": {
                "totalSystemMemoryBytes": 100 * 2**30,
                "gpuUnusedReason": anchor["gpu_error"],
            }
        }
        info = (
            "driverName = Moore Threads Vulkan Driver\napiVersion = 4206817 (1.3.225)\n"
        )
        info += "maxComputeSharedMemorySize = 16384\nshaderBufferInt64Atomics = false\ntimestampValidBits = 0\n"
        found = summarize(hw, catalog, info, "0.3.32", "2026-12-17")
        self.assertEqual(found, anchor)
        self.assertNotIn("private", json.dumps(found))
        self.assertEqual(
            found["assessment"]["totalRequiredBytes"] - found["host_limit_bytes"],
            found["assessment"]["deficitBytes"],
        )
        with self.assertRaises(ValueError):
            summarize(
                hw, catalog, info + "timestampValidBits = 64\n", "0.3.32", "2026-12-17"
            )
        catalog["models"][0]["servingState"]["_tag"] = "Assessing"
        with self.assertRaises(ValueError):
            summarize(hw, catalog, info, "0.3.32", "2026-12-17")


if __name__ == "__main__":
    unittest.main()
