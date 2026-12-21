"""S0 checkpoint path validation."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from grasp.servo import resolve_checkpoint


class ServoCheckpointTest(unittest.TestCase):
    def test_none_requires_an_explicit_checkpoint(self):
        with self.assertRaisesRegex(ValueError, "S0_CHECKPOINT 未配置"):
            resolve_checkpoint(None)

    def test_relative_checkpoint_resolves_from_project_root(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            checkpoint = root / "runs" / "grasp" / "servo.pt"
            checkpoint.parent.mkdir(parents=True)
            checkpoint.write_bytes(b"weights")
            with patch("grasp.servo.ROOT", root):
                self.assertEqual(resolve_checkpoint("runs/grasp/servo.pt"), checkpoint)

    def test_absolute_checkpoint_is_preserved(self):
        with tempfile.TemporaryDirectory() as tmp:
            checkpoint = Path(tmp) / "servo.pt"
            checkpoint.write_bytes(b"weights")
            with patch("grasp.servo.ROOT", Path("/unused")):
                self.assertEqual(resolve_checkpoint(checkpoint), checkpoint)

    def test_missing_checkpoint_reports_resolved_path(self):
        with tempfile.TemporaryDirectory() as tmp, patch("grasp.servo.ROOT", Path(tmp)):
            with self.assertRaisesRegex(ValueError, "runs/missing.pt"):
                resolve_checkpoint("runs/missing.pt")


if __name__ == "__main__":
    unittest.main()
