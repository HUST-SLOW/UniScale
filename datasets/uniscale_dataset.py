"""Prepare multi-scale supervision for Error-Suppressed Multi-Scale Training (EMT).

Each selected image contributes a sequence of crops. Joint-Scale (JS)
loss uses all crops together. Cross-Scale Perception (CSP) loss uses their
order and full-image boxes to compare adjacent views of the same anomaly.
"""

import random
import re
from pathlib import Path

import torch
from torch.utils.data import Dataset
from PIL import Image, ImageOps
from torchvision import transforms

from datasets.crop import training_crops
from utils.load_config import read_manifest, write_json


IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def natural_key(path):
    """Return filename sort tokens that place numeric parts in numeric order.

    Compare segments from left to right, treating digit runs as integers
    and ignoring case in text. This orders ``001.png``, ``2.png``, ``10.png``
    by 1, 2, 10 and puts ``image2.png`` before ``image10.png``.
    Directory components do not participate in the comparison.
    """
    return [
        int(piece) if piece.isdigit() else piece.lower()
        for piece in re.split(r"(\d+)", Path(path).name)
    ]


def image_files(directory):
    """List supported image files directly inside a directory in natural order.

    Args:
        directory: Directory path; nested directories are not traversed.

    Returns:
        List of ``Path`` objects, possibly empty. Extension matching ignores case.

    Raises:
        FileNotFoundError: The directory does not exist.
    """
    directory = Path(directory)
    if not directory.is_dir():
        raise FileNotFoundError("Image directory does not exist: %s" % directory)
    return sorted(
        (p for p in directory.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS),
        key=natural_key,
    )


def prepare_training_manifest(args, write=True):
    """Select deterministic image/mask pairs independently for each anomaly type.

    Args:
        args: Experiment namespace with image/mask directories, ordered anomaly
            names, token mapping, ``train_fraction``, and ``train_manifest`` path.
        write: Save the training split and the lists of paired and held-out samples.

    Returns:
        ``records`` contains the pairs used for training and mask area estimation.
        ``all_records`` lists every image with exactly one matching mask.
        ``evaluation_records`` contains the held-out pairs whose image and mask
        paths are both absent from the training split.

    Raises:
        FileNotFoundError: Required image or mask root directories are missing.
        ValueError: No usable classes, an explicitly requested class is absent,
            a training mask is missing or ambiguous, or the training split changed.
    """
    image_root, mask_root = Path(args.instance_data_dir), Path(args.mask_dir)
    if not image_root.is_dir() or not mask_root.is_dir():
        raise FileNotFoundError(
            "Expected product test/ and ground_truth/ directories: %s ; %s"
            % (image_root, mask_root)
        )
    records, all_records, counts = [], [], {}
    for anomaly in args.anomaly_names:
        directory = image_root / anomaly
        if not directory.is_dir():
            continue
        images = image_files(directory)
        if not images:
            continue

        # Select the first fraction of numerically ordered images before mask lookup.
        selected = max(1, int(len(images) * args.train_fraction))
        counts[anomaly] = {"available": len(images), "training": selected, "paired": 0, "evaluation": 0}
        for index, image in enumerate(images):
            candidates = [
                mask_root / anomaly / (image.stem + "_mask.png"),
                mask_root / anomaly / (image.stem + ".png"),
            ]
            matches = [p for p in candidates if p.is_file()]
            if len(matches) != 1:
                if index >= selected:
                    continue
                raise ValueError(
                    "Expected exactly one matching mask for %s; found %s" % (image, matches)
                )
            pair = {
                "anomaly": anomaly,
                "image_path": str(image.resolve()),
                "mask_path": str(matches[0].resolve()),
            }
            if index < selected:
                records.append(pair)
            all_records.append(pair)
            counts[anomaly]["paired"] += 1

    if not records:
        raise ValueError("No training images for the configured anomaly types in %s" % image_root)

    # Compare resolved paths across all anomaly types, including symbolic links.
    training_images = {Path(pair["image_path"]) for pair in records}
    training_masks = {Path(pair["mask_path"]) for pair in records}
    evaluation_records = []
    for pair in all_records:
        if Path(pair["image_path"]) in training_images or Path(pair["mask_path"]) in training_masks:
            continue
        evaluation_records.append(pair)
        counts[pair["anomaly"]]["evaluation"] += 1

    available = list(counts)
    requested = getattr(args, "selected_anomalies", None) or args.anomaly_names
    if getattr(args, "anomalies_explicit", requested != args.anomaly_names):
        missing = [name for name in requested if name not in counts]
        if missing:
            raise ValueError("No training images for requested anomaly types: %s" % missing)
    elif requested != available:
        missing = [name for name in args.anomaly_names if name not in counts]
        if missing:
            print("Skipping anomaly types without training images:", ", ".join(missing))
        args.selected_anomalies = available

    manifest = {
        "version": 1,
        "dataset": args.dataset,
        "product": args.product,
        "anomaly_names": available,
        "prompt_mapping": args.prompt_mapping,
        "split": {
            "method": "first_natural_sorted_pairs",
            "fraction": args.train_fraction,
            "minimum_nonempty": 1,
        },
        "counts": counts,
        "records": records,
        "all_records": all_records,
        "evaluation_records": evaluation_records,
    }
    if write:
        old_path = Path(args.train_manifest)
        if old_path.is_file():
            old = read_manifest(old_path)
            # Refresh pair lists and counts when the training split and tokens match.
            fields = ("version", "dataset", "product", "anomaly_names", "prompt_mapping", "split", "records")
            if any(old.get(key) != manifest[key] for key in fields):
                raise ValueError(
                    "Existing training manifest differs. Select a new --output-root "
                    "for a different experiment: %s" % old_path
                )
            if old == manifest:
                return manifest
        write_json(old_path, manifest)
    return manifest


class UniScaleTrainDataset(Dataset):
    """Group the crops and masks from one training image.

    Args:
        args: Resolved experiment settings, including the training manifest,
            product/token mapping, augmentation, and resolution.
        tokenizer: Tokenizer containing the product's learned anomaly tokens.

    Each item's scales share the same anomaly prompt, rotation, and flip. Their
    grouping is retained by ``collate_fn`` for losses that compare adjacent scales.
    """

    def __init__(self, args, tokenizer):
        """Load the selected records and verify their product and token metadata."""
        self.args, self.tokenizer = args, tokenizer
        manifest = read_manifest(args.train_manifest)
        if manifest.get("dataset") != args.dataset or manifest.get("product") != args.product:
            raise ValueError("Training manifest belongs to a different experiment.")
        # Labels and prompt tokens use the product's complete class order,
        # even if some classes have no images in this training set.
        self.defect_names = list(args.anomaly_names)
        self.prompt_mapping = dict(manifest["prompt_mapping"])
        available = set(manifest["anomaly_names"])
        if self.prompt_mapping != args.prompt_mapping or not available.issubset(self.prompt_mapping):
            raise ValueError("Dataset token mapping disagrees with configuration.")
        # The manifest already contains the training split for each anomaly type.
        self.records = manifest["records"]
        if not self.records:
            raise ValueError("Training split is empty.")

        # Resize the shorter side first so that rectangular crops keep their aspect ratio.
        size = args.resolution
        self.crop_transform = transforms.Compose([
            transforms.Resize(size, interpolation=transforms.InterpolationMode.BILINEAR),
            transforms.CenterCrop(size) if args.center_crop else transforms.RandomCrop(size),
            transforms.ToTensor(),
        ])
        self.normalize = transforms.Normalize([0.5], [0.5])

    def __len__(self):
        """Count the selected images before cropping."""
        return len(self.records)

    def __getitem__(self, index):
        """Create augmented tensors for all scales of one selected image/mask pair.

        Args:
            index: Index into the training manifest's selected records.

        Returns:
            Dictionary with ``pixel_values`` of shape ``(n, 3, H, W)`` in [-1, 1],
            ``mask`` of shape ``(n, 1, H, W)`` in [0, 1], and token/attention tensors
            of shape ``(n, L)``. ``n`` is this image's scale count, ``H = W`` is the
            configured resolution, and ``L`` is the tokenizer's maximum length.
            ``box`` contains the full-image crop bounds before augmentation.
            ``length`` stores n and ``label`` stores the anomaly index.
        """
        record = self.records[index]
        with Image.open(record["image_path"]) as source:
            image = ImageOps.exif_transpose(source).convert("RGB")
        with Image.open(record["mask_path"]) as source:
            mask = ImageOps.exif_transpose(source).convert("L")

        # 1. Apply Multi-Scale Cropping to the image and its anomaly mask together.
        crops = training_crops(
            image, mask, alpha=self.args.alpha, initial_padding=self.args.initial_padding
        )

        # 2. Share the rotation and flip across all image and mask scales.
        angle = random.choice((0, 90, 180, 270)) if self.args.rotation else 0
        flip = random.choice((None, "horizontal", "vertical")) if self.args.rotation else None
        images, masks, boxes = [], [], []
        for crop in crops:
            image_crop, mask_crop = crop["crop_img"], crop["crop_mask"]
            if angle:
                image_crop, mask_crop = image_crop.rotate(angle), mask_crop.rotate(angle)
            if flip == "horizontal":
                image_crop, mask_crop = ImageOps.mirror(image_crop), ImageOps.mirror(mask_crop)
            elif flip == "vertical":
                image_crop, mask_crop = ImageOps.flip(image_crop), ImageOps.flip(mask_crop)
            # RandomCrop samples separately for each image and mask. The original
            # box records the scale before these final resolution adjustments.
            images.append(self.normalize(self.crop_transform(image_crop)))
            masks.append(self.crop_transform(mask_crop))
            boxes.append(crop["box"])

        # 3. Repeat the anomaly tokens so each scale uses the same embedding e.
        prompt = self.prompt_mapping[record["anomaly"]]
        tokens = self.tokenizer(
            prompt,
            truncation=True,
            padding="max_length",
            max_length=self.tokenizer.model_max_length,
            return_tensors="pt",
        )
        scale_count = len(crops)
        return {
            "pixel_values": torch.stack(images),
            "mask": torch.stack(masks),
            "input_ids": tokens.input_ids.repeat(scale_count, 1),
            "attention_mask": tokens.attention_mask.repeat(scale_count, 1),
            "box": boxes,
            "length": scale_count,
            "label": self.defect_names.index(record["anomaly"]),
        }


def collate_fn(examples):
    """Flatten crops for JS and retain each image's scale count for CSP.

    Args:
        examples: Nonempty list of dataset items, with ``n_i`` scales per item.

    Returns:
        Batch dictionary with tensors concatenated along a leading dimension of
        ``sum(n_i)``. Boxes follow the same flattened order. ``length`` and ``label``
        remain one entry per original image, allowing losses to recover each group.

    Raises:
        ValueError: The input list is empty.
    """
    if not examples:
        raise ValueError("Cannot collate an empty batch.")
    batch = {
        name: torch.cat([item[name] for item in examples], dim=0)
        for name in ("pixel_values", "mask", "input_ids", "attention_mask")
    }
    batch.update(
        {
            "box": [box for item in examples for box in item["box"]],
            "length": [item["length"] for item in examples],
            "label": [item["label"] for item in examples],
        }
    )
    return batch
