"""Cross-Scale Perception (CSP) loss for Error-Suppressed Multi-Scale Training.

Each crop has the same decoder resolution but covers a different field of
view. The larger scale's anomaly mask locates the region to compare with
the smaller scale. Both predictions receive gradients through frozen LPIPS.
"""

from pathlib import Path

import torch
import torch.nn.functional as F

from datasets.crop import next_crop_box


def adjacent_scale_pairs(lengths, total_crops):
    """Pair neighboring scales within each image in the flattened batch.

    For scale counts [3, 2], the batch is [A1, A2, A3, B1, B2]. The pairs
    are (0, 1), (1, 2) and (3, 4). A3 and B1 belong to different images.
    """
    scale_counts = [int(count) for count in lengths]
    if not scale_counts or any(count < 1 for count in scale_counts):
        raise ValueError("Every original image must have at least one crop.")
    if sum(scale_counts) != total_crops:
        raise ValueError(f"Crop lengths sum to {sum(scale_counts)}, expected {total_crops}.")
    offset = 0
    for scale_count in scale_counts:
        for index in range(offset, offset + scale_count - 1):
            yield index, index + 1
        offset += scale_count


def alignment_side(small_box, large_box, alpha):
    """Choose the crop width in the larger scale's 512-pixel coordinate frame."""
    small_width = small_box[2] - small_box[0]
    large_width = large_box[2] - large_box[0]
    # When the width grows by a factor of alpha, the smaller crop spans
    # 512 / alpha pixels on the larger grid. Otherwise use its original width.
    # Ratios can change after contour merging or at the final full-image crop.
    if small_width * alpha == large_width:
        return 512 / alpha
    return small_width


def cross_scale_perception_loss(images, masks, boxes, lengths, perceptual_model, alpha=4.0):
    """Sum masked LPIPS distances over adjacent scales of each image.

    ``images`` contains decoded RGB predictions in [0, 1] with shape (N, 3, H, W).
    ``masks`` contains anomaly masks in [0, 1] with shape (N, 1, H, W).
    Boxes follow the same order as the crops and determine the alignment width.
    Each entry in ``lengths`` gives the number of crops from one image.
    """
    if images.ndim != 4 or images.shape[1] != 3:
        raise ValueError("CSP images must have shape [N, 3, H, W].")
    if masks.ndim != 4 or masks.shape[1] != 1 or masks.shape[0] != images.shape[0]:
        raise ValueError("CSP masks must have shape [N, 1, H, W].")
    if masks.shape[-2:] != images.shape[-2:] or len(boxes) != images.shape[0]:
        raise ValueError("CSP image/mask shapes and crop boxes must match.")
    # Keep a differentiable zero when every image has only one scale.
    loss = images[:0].sum()
    for small_index, large_index in adjacent_scale_pairs(lengths, images.shape[0]):
        # Locate the anomaly again after resizing. Only box selection uses an
        # 8-bit mask, so the image crops stay connected to the decoder.
        side = alignment_side(boxes[small_index], boxes[large_index], alpha)
        mask_array = (masks[large_index, 0].cpu().numpy() * 255).astype("uint8")
        x1, y1, x2, y2 = next_crop_box(mask_array, side)

        # Resize the same region in the prediction and its continuous mask.
        small_crop = images[small_index:small_index + 1]
        large_crop = images[large_index:large_index + 1, :, y1:y2, x1:x2]
        large_mask = masks[large_index:large_index + 1, :, y1:y2, x1:x2]
        size = images.shape[-2:]
        large_crop = F.interpolate(large_crop, size=size, mode="bilinear", align_corners=False)
        large_mask = F.interpolate(large_mask, size=size, mode="bilinear", align_corners=False)

        # Normalize for LPIPS and suppress each background with its own mask.
        small_mask = masks[small_index:small_index + 1]
        masked_small = ((small_crop - 0.5) / 0.5) * (small_mask > 0).float()
        masked_large = ((large_crop - 0.5) / 0.5) * (large_mask > 0).float()
        loss = loss + perceptual_model(masked_small, masked_large).sum()
    return loss


cross_scale_perceptual_loss = cross_scale_perception_loss


def build_perceptual_model(device, model_path=None, backbone_path=None):
    """Create frozen AlexNet LPIPS with separate calibration/backbone weights.

    model_path is LPIPS's learned linear calibration state, not an AlexNet
    checkpoint. An explicit backbone_path avoids torchvision's weight download.
    Without it, LPIPS follows its normal pretrained-backbone/cache behavior.
    """
    import lpips

    for label, path in (("LPIPS calibration", model_path), ("AlexNet backbone", backbone_path)):
        if path is not None and not Path(path).is_file():
            raise FileNotFoundError(f"{label} weights do not exist: {path}")
    model = lpips.LPIPS(
        net="alex",
        model_path=str(model_path) if model_path is not None else None,
        pnet_rand=backbone_path is not None,
    )
    if backbone_path is not None:
        state = torch.load(str(backbone_path), map_location="cpu")
        if isinstance(state, dict) and "state_dict" in state:
            state = state["state_dict"]
        if not isinstance(state, dict):
            raise ValueError("AlexNet backbone checkpoint must contain a state dictionary.")
        state = {key.removeprefix("module."): value for key, value in state.items()}
        mapped_state = {}
        for key in model.net.state_dict():
            # LPIPS retains torchvision's feature indices in slice1...slice5.
            source_key = "features." + key.split(".", 1)[1]
            if source_key not in state:
                raise ValueError(f"AlexNet backbone is missing {source_key}; do not pass LPIPS calibration weights here.")
            mapped_state[key] = state[source_key]
        model.net.load_state_dict(mapped_state, strict=True)
    model.eval().requires_grad_(False)
    return model.to(device)
