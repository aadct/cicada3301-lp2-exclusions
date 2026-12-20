"""Contract tests for T5: Stage AS (digest census & 256-byte grid 2D cryptanalysis)."""

from __future__ import annotations

import hashlib
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
UPSTREAM = ROOT / "upstream"
RESULTS = ROOT / "results" / "stage_as_grid_hash.json"


def _ensure_paths() -> None:
    for p in (str(ROOT), str(UPSTREAM)):
        if p not in sys.path:
            sys.path.insert(0, p)


class TestT5StageAS(unittest.TestCase):
    def test_keccak_512_and_whirlpool_vectors(self) -> None:
        _ensure_paths()
        from lp2_attack import stage_as_grid_hash

        self.assertEqual(
            stage_as_grid_hash.keccak_512(b"").hex(),
            "0eab42de4c3ceb9235fc91acffe746b29c29a8c366b7c60e4e67c466f36a4304c00fa9caf9d87976ba469bcbe06713b435f091ef2769fb160cdab33d3670680e",
        )
        self.assertEqual(
            stage_as_grid_hash.keccak_512(b"abc").hex(),
            "18587dc2ea106b9a1563e32b3312421ca164c7f1f07bc922a9c83d77cea3a1e5d0c69910739025372dc14ac9642629379540c17e2a65b19d77aa511a9d00bb96",
        )
        self.assertNotEqual(stage_as_grid_hash.keccak_512(b"abc"), hashlib.sha3_512(b"abc").digest())
        self.assertEqual(
            stage_as_grid_hash.whirlpool_512(b"").hex(),
            "19fa61d75522a4669b44e39c1d2e1726c530232130d407f89afee0964997f7a73e83be698b288febcf88e3e03c4f0757ea8964e59b63d93708b138cc42a66eb3",
        )

    def test_rc4_crypt_and_involution(self) -> None:
        _ensure_paths()
        from lp2_attack import stage_as_grid_hash

        key = bytes.fromhex("0102030405")
        self.assertEqual(
            stage_as_grid_hash.rc4_crypt(key, bytes(16), drop=0).hex(),
            "b2396305f03dc027ccc3524a0a1118a8",
        )
        msg = b"WITHIN THE DEEP WEB THERE EXISTS A PAGE THAT HASHES TO"
        ct = stage_as_grid_hash.rc4_crypt(key, msg, drop=256)
        self.assertNotEqual(ct, msg)
        self.assertEqual(stage_as_grid_hash.rc4_crypt(key, ct, drop=256), msg)

    def test_grid_2d_readings(self) -> None:
        _ensure_paths()
        from lp2_attack import stage_as_grid_hash

        readings = stage_as_grid_hash.grid_2d_readings(list(range(256)))
        self.assertGreaterEqual(len(readings), 36)
        perms = [v for v in readings.values() if len(v) == 256 and sorted(v) == list(range(256))]
        self.assertTrue(all(isinstance(v, bytes) and len(v) == 256 for v in readings.values()))
        self.assertGreaterEqual(len(perms), 30)
        self.assertGreaterEqual(len(set(perms)), 30)

    def test_persisted_results_json(self) -> None:
        _ensure_paths()
        from lp2_attack import common

        self.assertTrue(RESULTS.is_file(), f"Missing {RESULTS}")
        rep = json.loads(RESULTS.read_text(encoding="utf-8"))
        common.validate_report_schema(rep)
        self.assertTrue(rep["controls"]["valid"])
        f = rep["findings"]
        dc = f["digest_census"]
        self.assertTrue({"sha512", "sha3_512", "keccak_512", "blake2b_512", "whirlpool"}.issubset(set(dc["algorithms"])))
        self.assertGreaterEqual(dc["objects_hashed"], 200)
        g2 = f["grid_2d"]
        self.assertGreaterEqual(g2["reading_count"], 36)
        self.assertGreaterEqual(g2["rc4_shared_head_trials"], 100)
        self.assertGreaterEqual(g2["modern_cipher_trials"], 100)


if __name__ == "__main__":
    unittest.main()
