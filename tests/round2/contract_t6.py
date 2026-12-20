"""Contract tests for T6: Stage BE physical stego, PGP, and C4 CV transcription."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
for p in (str(_ROOT), str(_ROOT / "upstream")):
    if p not in sys.path:
        sys.path.insert(0, p)


class TestT6PhysicalStegoC4(unittest.TestCase):
    def _mod(self):
        from lp2_attack import stage_be_physical_stego_c4 as sbe
        return sbe

    def test_01_jpeg_parser_exact(self):
        sbe = self._mod()
        p05 = (Path(__file__).resolve().parents[2] / "upstream/pages/page_05/images/05.jpg").read_bytes()
        r05 = sbe.parse_jpeg_segments(p05)
        self.assertEqual(r05["first_eoi_offset"], 336351)
        self.assertEqual(r05["trailing_bytes"], 336713)

        p10 = (Path(__file__).resolve().parents[2] / "upstream/pages/page_10/images/10.jpg").read_bytes()
        r10 = sbe.parse_jpeg_segments(p10)
        self.assertEqual(r10["first_eoi_offset"], 754660)
        self.assertEqual(r10["trailing_bytes"], 3486295)
        self.assertTrue(p10[r10["first_eoi_offset"] + 2 :].startswith(b"\xff\xd8"))

        p17 = (Path(__file__).resolve().parents[2] / "upstream/pages/page_17/images/17.jpg").read_bytes()
        r17 = sbe.parse_jpeg_segments(p17)
        self.assertEqual(r17["trailing_bytes"], 0)

    def test_02_pgp_clearsigned_verification_and_tamper(self):
        sbe = self._mod()
        raw = (Path(__file__).resolve().parents[2] / "upstream/data/outguess/page_00.txt").read_text(encoding="utf-8")
        ok = sbe.verify_pgp_clearsigned(raw)
        self.assertTrue(ok["verified"])
        self.assertEqual(ok["fingerprint"], "6D854CD7933322A601C3286D181F01E57A35090F")

        # Tamper 1 byte in signed body
        tampered = raw.replace("775d0481115f6e4f", "775d0481115f6e4e", 1)
        bad = sbe.verify_pgp_clearsigned(tampered)
        self.assertFalse(bad["verified"])

    def test_03_outguess_password_roundtrip_control(self):
        sbe = self._mod()
        with tempfile.TemporaryDirectory() as d:
            dpath = Path(d)
            msg = dpath / "secret.txt"
            msg.write_bytes(b"CICADA3301_ROUND2_OUTGUESS_CONTROL_PAYLOAD_" * 4)
            stego = dpath / "planted_17.jpg"
            subprocess.run(
                [
                    str(Path(__file__).resolve().parents[2] / "tools_bin/outguess"),
                    "-k",
                    "CICADA3301",
                    "-d",
                    str(msg),
                    str(Path(__file__).resolve().parents[2] / "upstream/pages/page_17/images/17.jpg"),
                    str(stego),
                ],
                check=True,
                capture_output=True,
            )
            res = sbe.scan_outguess_passwords([str(stego)], ["CICADA3301", "WRONGPW"], workers=2)
            hits = res.get("real_payload_hits") or []
            self.assertTrue(any(h.get("password") == "CICADA3301" and h.get("classification") == "REAL_PAYLOAD" for h in hits))

    def test_04_c4_cv_transcription(self):
        sbe = self._mod()
        templates = sbe.train_lp1_rune_templates(exclude_scans=(4,))
        self.assertGreaterEqual(len(templates), 29)
        pred = sbe.transcribe_page_cv(str(Path(__file__).resolve().parents[2] / "upstream/pages/page_04/images/04.jpg"), templates)
        self.assertIn("runes", pred)
        self.assertGreater(len(pred["runes"]), 50)

    def test_05_report_json_contract(self):
        from lp2_attack.common import validate_report_schema
        rpath = (Path(__file__).resolve().parents[2] / "results/stage_be_physical_stego_c4.json")
        self.assertTrue(rpath.is_file())
        rep = json.loads(rpath.read_text(encoding="utf-8"))
        validate_report_schema(rep)
        self.assertEqual(rep["stage"], "stage_be_physical_stego_c4")
        self.assertTrue(rep["controls"]["valid"])
        self.assertGreaterEqual(rep["trials"], 2000)
        for key in (
            "jpeg_forensics",
            "outguess_password_sweep",
            "undeciphered_marks",
            "pgp_corpus",
            "c4_cv_transcription",
        ):
            self.assertIn(key, rep["findings"])
        self.assertGreaterEqual(rep["findings"]["pgp_corpus"]["total_blocks"], 14)
        self.assertEqual(rep["findings"]["pgp_corpus"]["key_fingerprint"], "6D854CD7933322A601C3286D181F01E57A35090F")
        self.assertGreaterEqual(rep["findings"]["c4_cv_transcription"]["held_out_lp1_accuracy"], 0.40)
        self.assertGreaterEqual(rep["findings"]["c4_cv_transcription"]["lp2_pages_transcribed"], 3)


if __name__ == "__main__":
    unittest.main()
