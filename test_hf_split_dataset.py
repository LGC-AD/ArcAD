"""Regression tests for MVTec files with the same stem in different defect folders."""
import json
import tempfile
import unittest
import warnings
from pathlib import Path

import torch
from PIL import Image

from hf_split_dataset import HFSplitDataset


def to_tensor(image):
    return torch.tensor(list(image.getdata())).reshape(2, 2, -1).permute(2, 0, 1)


class MVTecMaskTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.rows = []
        for defect, value in (("metal_contamination", 10), ("cut", 20)):
            image = f"carpet/test/{defect}/008.png"
            mask = f"carpet/ground_truth/{defect}/008_mask.png"
            for path in (image, mask):
                (self.root / path).parent.mkdir(parents=True, exist_ok=True)
                Image.new("L", (2, 2), value).save(self.root / path)
            self.rows.append(dict(image=image, mask=mask, label=1, anomaly_class=defect))

    def load(self, phase="labeled", dataset="mvtec"):
        manifest = self.root / "splits" / dataset / "carpet.json"
        manifest.parent.mkdir(parents=True, exist_ok=True)
        manifest.write_text(json.dumps({phase: self.rows}))
        return HFSplitDataset(self.root, "carpet", to_tensor, to_tensor,
                              phase, dataset, self.root / "splits")

    def test_old_and_corrected_splits_read_identical_masks(self):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            fixed = self.load()
        self.rows[1]["mask"] = self.rows[0]["mask"]
        with self.assertWarnsRegex(UserWarning, "corrected 1 training mask"):
            old = self.load()
        self.assertEqual(old.rows, fixed.rows)
        self.assertEqual(old.gt_paths, fixed.gt_paths)
        self.assertEqual(old.img_paths, fixed.img_paths)
        self.assertEqual([int(old[i][1][0, 0, 0]) for i in range(2)], [10, 20])
        raw = json.loads((self.root / "splits/mvtec/carpet.json").read_text())
        self.assertEqual(raw["labeled"], self.rows)

    def test_missing_mask_never_uses_another_defect(self):
        (self.root / self.rows[1]["mask"]).unlink()
        self.rows[1]["mask"] = self.rows[0]["mask"]
        with self.assertRaisesRegex(FileNotFoundError, "cut/008_mask.png"):
            self.load()

    def test_test_rows_are_never_repaired_silently(self):
        self.assertEqual(self.load("test").rows, self.rows)
        self.rows[1]["mask"] = self.rows[0]["mask"]
        with self.assertRaisesRegex(ValueError, "test mask mismatch"):
            self.load("test")

    def test_other_datasets_keep_their_manifest_paths(self):
        self.rows[1]["mask"] = self.rows[0]["mask"]
        for name in ("visa", "realiad", "manta"):
            with self.subTest(name=name):
                self.assertEqual(self.load(dataset=name).rows, self.rows)


if __name__ == "__main__":
    unittest.main()
