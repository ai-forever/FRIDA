"""Exercise public argument validation without downloading weights."""

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from export_onnx import DENSE, MOE, parse_args


class ExportOptions(unittest.TestCase):
    def test_profiles(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = str(Path(tmp) / "export")
            dense = ["--model", DENSE, "--output", output]
            moe = ["--model", MOE, "--output", output]
            self.assertEqual(parse_args(dense).precision, "bf16")
            self.assertFalse(parse_args(dense + ["--precision", "int8"]).triton)
            self.assertEqual(parse_args(dense + [
                "--triton", "--low-memory", "--block-size", "16384"
            ]).block_size, 16384)
            self.assertTrue(parse_args(moe).moe)
            self.assertEqual(parse_args(moe + ["--moe-reduction", "fused"]).moe_reduction, "fused")
            for args in (
                dense + ["--block-size", "8192"],
                dense + ["--low-memory", "--block-size", "17"],
                dense + ["--precision", "int8", "--low-memory"],
                dense + ["--moe-reduction", "stable"],
                moe + ["--precision", "fp16"],
                moe + ["--low-memory"],
                dense + ["--output", tmp],
            ):
                with self.subTest(args=args), contextlib.redirect_stderr(io.StringIO()):
                    with self.assertRaises(SystemExit) as exc:
                        parse_args(args)
                    self.assertEqual(exc.exception.code, 2)

    def test_local_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            args = ["--model", tmp, "--output", str(Path(tmp) / "target"), "--local-files-only"]
            for text in ({}, {"num_experts": 256}):
                (Path(tmp) / "config.json").write_text(json.dumps({"backbone_config": {"text_config": text}}))
                self.assertEqual(parse_args(args).moe, bool(text))


if __name__ == "__main__":
    unittest.main()
