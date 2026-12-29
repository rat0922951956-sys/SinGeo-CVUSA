"""Synthetic fixtures only. Run with python -m unittest -v test_prepare_cvusa."""

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import prepare_cvusa as cv


class DatasetTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        for name in ("splits", "bingmap/19", "streetview/panos", "split_locations"):
            (self.root / name).mkdir(parents=True)
        for idx, split in enumerate(("train", "val"), 1):
            sat = f"bingmap/19/{idx:07}.jpg"
            ground = f"streetview/panos/{idx:07}.jpg"
            for rel in (sat, ground):
                (self.root / rel).write_bytes(b"test")
            (self.root / f"splits/{split}-19zl.csv").write_text(
                f"{sat},{ground},unused.png\n", encoding="utf-8"
            )
        self.gps = self.root / "split_locations/all.csv"
        self.gps.write_text("0,0,35.6,-108.2,0\n", encoding="utf-8")
        self.train = self.root / "splits/train-19zl.csv"
        self.val = self.root / "splits/val-19zl.csv"
        sizes = patch.object(cv, "EXPECTED", {"train": 1, "val": 1})
        sizes.start()
        self.addCleanup(sizes.stop)

    def test_manifest_is_aggregate_and_never_overwrites(self):
        path = self.root / "summary.json"
        args = [str(self.root), "--check-gps", "--manifest", str(path)]
        with contextlib.redirect_stdout(io.StringIO()):
            cv.main(args)
        raw = path.read_text(encoding="utf-8")
        report = json.loads(raw)
        self.assertTrue(report["gps_checked"])
        self.assertEqual(report["splits"]["val"]["image_bytes"], 8)
        self.assertEqual(len(report["splits"]["train"]["pair_list_sha256"]), 64)
        for token in (self.root.name, "bingmap", "streetview", "-108.2", ".jpg"):
            self.assertNotIn(token, raw)
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            cv.main(args)
        self.assertEqual(path.read_text(encoding="utf-8"), raw)

    def test_incomplete_split(self):
        with patch.object(cv, "EXPECTED", {"train": 35532, "val": 8884}):
            with self.assertRaisesRegex(ValueError, "expected 35532 pairs"):
                cv.validate(self.root)

    def test_duplicate_across_splits(self):
        self.val.write_bytes(self.train.read_bytes())
        with self.assertRaisesRegex(ValueError, "duplicate satellite"):
            cv.validate(self.root)

    def test_duplicate_ground(self):
        self.val.write_text("bingmap/19/0000002.jpg,streetview/panos/0000001.jpg\n")
        with self.assertRaisesRegex(ValueError, "reused panorama"):
            cv.validate(self.root)

    def test_forbid_paths_outside_dataset(self):
        for value in ("../private.jpg", "/outside.jpg", "C:/outside.jpg", "a\\b.jpg"):
            with self.subTest(value=value):
                self.val.write_text(f"bingmap/19/0000002.jpg,{value}\n")
                with self.assertRaisesRegex(ValueError, "relative path"):
                    cv.validate(self.root)

    def test_empty_and_missing_file(self):
        image = self.root / "streetview/panos/0000001.jpg"
        image.write_bytes(b"")
        with self.assertRaisesRegex(ValueError, "nonempty"):
            cv.validate(self.root)
        image.unlink()
        with self.assertRaisesRegex(ValueError, "train-19zl.csv, record 1"):
            cv.validate(self.root)

    def test_invalid_gps_only_checked_on_request(self):
        self.gps.write_text("0,0,nan,0,0\n")
        self.assertFalse(cv.validate(self.root)["gps_checked"])
        with self.assertRaisesRegex(ValueError, "invalid GPS"):
            cv.validate(self.root, check_gps=True)


if __name__ == "__main__":
    unittest.main()
