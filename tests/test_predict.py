import io
import sys
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import predict


class BatchSizeTest(unittest.TestCase):
    def test_nonpositive_batch_preserves_existing_predictions(self):
        with TemporaryDirectory() as folder:
            output = Path(folder) / "preds.csv"
            original = b"filename,prediction\nexample.png,sample\n"
            output.write_bytes(original)
            for size in ("-1", "0"):
                with self.subTest(batch=size):
                    argv = ["predict.py", "--images", folder, "--out", str(output), "--batch", size]
                    errors = io.StringIO()
                    with (
                        patch.object(sys, "argv", argv),
                        patch.object(predict, "ensure_weights", side_effect=AssertionError("loaded weights")),
                        redirect_stderr(errors),
                        self.assertRaises(SystemExit) as stopped,
                    ):
                        predict.main()
                    self.assertEqual(stopped.exception.code, 2)
                    self.assertIn("--batch must be a positive integer", errors.getvalue())
                    self.assertEqual(output.read_bytes(), original)
