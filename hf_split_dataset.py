"""Read public split manifests, preserving image membership, order and labels."""
import json
import os
import warnings
from pathlib import Path, PurePosixPath

import torch
from PIL import Image


def _check_mvtec_masks(root, category, phase, rows):
    """Resolve MVTec masks by defect folder and image stem, including older splits."""
    root = Path(root)
    repaired = 0
    for row in rows:
        if not int(row["label"]):
            continue
        image = PurePosixPath(row["image"])
        if (len(image.parts) != 4 or image.parts[:2] != (category, "test")
                or image.parts[2] in ("good", "..") or image.suffix != ".png"):
            raise ValueError(f"Unexpected MVTec anomaly image path: {image}")

        # Different defects can both have e.g. 008.png in the same category.
        expected = f"{category}/ground_truth/{image.parts[2]}/{image.stem}_mask.png"
        if row.get("mask") != expected:
            if phase != "labeled":
                raise ValueError(f"MVTec test mask mismatch for {image}: expected {expected}")
            row["mask"] = expected
            repaired += 1
        if not (root / expected).is_file():
            raise FileNotFoundError(f"Missing MVTec mask for {image}: {root / expected}")
    if repaired:
        warnings.warn(
            f"MVTec {category}: corrected {repaired} training mask path(s) in memory "
            "using the image defect folder. The split file is unchanged.",
            stacklevel=3,
        )


class HFSplitDataset(torch.utils.data.Dataset):
    def __init__(self, root, category, transform, gt_transform, phase,
                 dataset_name, split_dir="./splits"):
        if phase not in ("labeled", "test"):
            raise ValueError(phase)
        self.root = root
        self.transform = transform
        self.gt_transform = gt_transform
        self.phase = phase
        self.dataset_name = dataset_name
        manifest_path = Path(split_dir) / dataset_name / (category + ".json")
        data = json.loads(manifest_path.read_text())
        self.rows = data[phase]
        if dataset_name == "mvtec":
            _check_mvtec_masks(root, category, phase, self.rows)
        self.img_paths = [os.path.join(root, row["image"]) for row in self.rows]
        self.gt_paths = [os.path.join(root, row["mask"]) if row.get("mask") else None
                         for row in self.rows]
        self.labels = [int(row["label"]) for row in self.rows]
        self.types = [row["anomaly_class"] for row in self.rows]
        missing = [p for p in self.img_paths if not os.path.exists(p)]
        if missing:
            raise FileNotFoundError(f"{category}/{phase}: missing image {missing[0]}")

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        img = Image.open(self.img_paths[idx]).convert("RGB")
        img = self.transform(img)
        if self.labels[idx] == 0:
            gt = torch.zeros([1, img.size()[-2], img.size()[-2]])
        else:
            gt = Image.open(self.gt_paths[idx]).convert("L")
            gt = self.gt_transform(gt)
        assert img.size()[1:] == gt.size()[1:], "image.size != gt.size !!!"
        return img, gt, self.labels[idx], self.img_paths[idx]
