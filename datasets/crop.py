"""Multi-Scale Cropping for UniScale training and inference.

Error-Suppressed Multi-Scale Training (EMT) uses an anomalous image and its mask.
Generation-then-Fusion Denoising (GFD) starts with a normal image and a target
mask. Both keep crop boxes in the same 512 x 512 full-image coordinate system.
"""

import math

import cv2
import numpy as np
from PIL import Image


class Rect:
    """Store an axis-aligned rectangle and its derived area and center.

    Attributes:
        x: Left boundary in image coordinates.
        y: Top boundary in image coordinates.
        width: Horizontal extent in pixels.
        height: Vertical extent in pixels.
        area: Product of width and height.
        center: Two-element list containing the center's x and y coordinates.
    """

    def __init__(self, x, y, width, height):
        """Initialize rectangle geometry from its top-left corner and extents.

        Args:
            x: Left boundary in image coordinates.
            y: Top boundary in image coordinates.
            width: Horizontal extent in pixels.
            height: Vertical extent in pixels.
        """
        self.x = x
        self.y = y
        self.width = width
        self.height = height
        self.area = width * height
        self.center = [x + (width / 2), y + (height / 2)]


def to_tuple(x):
    """Recursively convert lists to tuples so box groups can be compared as sets.

    Args:
        x: A list, possibly containing nested lists, or a non-list value.

    Returns:
        A tuple with recursively converted list elements, or ``x`` unchanged
        when it is not a list.
    """
    if isinstance(x, list):
        return tuple(to_tuple(item) for item in x)
    return x


def box_within_image(box, shape):
    """Shift a square box inward when it crosses an image boundary.

    Preserve the side length even when merging distant contours produces a
    square larger than the frame. Training uses this width for the next scale.

    Args:
        box: ``(left, top, right, bottom)`` coordinates of a square crop.
        shape: Image array shape beginning with ``(height, width)``.

    Returns:
        A list of four coordinates after boundary shifts.

    Raises:
        AssertionError: If the input box is not square.
    """
    left, up, right, bottom = box
    assert right - left == bottom - up
    length = right - left
    if left < 0:
        left, right = 0, length
    elif right > shape[1]:
        left, right = shape[1] - length, shape[1]
    if up < 0:
        up, bottom = 0, length
    elif bottom > shape[0]:
        up, bottom = shape[0] - length, shape[0]
    out_box = [left, up, right, bottom]
    return out_box


def min_distance_of_rectangles(rect1, rect2):
    """Measure the shortest gap between two axis-aligned rectangles.

    An overlap along one axis reduces the distance to the other axis's gap.
    Separation along both axes uses the Euclidean corner-to-corner distance.

    Args:
        rect1: First ``Rect`` instance.
        rect2: Second ``Rect`` instance.

    Returns:
        A nonnegative distance for separated or touching rectangles. Returns
        -1 when their interiors overlap along both axes; touching edges yield 0.
    """
    min_dist = 0
    Dx = abs(rect1.center[0] - rect2.center[0])
    Dy = abs(rect1.center[1] - rect2.center[1])
    if (Dx < ((rect1.width + rect2.width) / 2)) and (
        Dy >= ((rect1.height + rect2.height) / 2)
    ):
        min_dist = Dy - ((rect1.height + rect2.height) / 2)
    elif (Dx >= ((rect1.width + rect2.width) / 2)) and (
        Dy < ((rect1.height + rect2.height) / 2)
    ):
        min_dist = Dx - ((rect1.width + rect2.width) / 2)
    elif (Dx >= ((rect1.width + rect2.width) / 2)) and (
        Dy >= ((rect1.height + rect2.height) / 2)
    ):
        delta_x = Dx - ((rect1.width + rect2.width) / 2)
        delta_y = Dy - ((rect1.height + rect2.height) / 2)
        min_dist = math.sqrt(delta_x * delta_x + delta_y * delta_y)
    else:
        min_dist = -1
    return min_dist


def merge_crop_boxes(crop_box_list, image_shape, max_merge_dist):
    """Merge neighboring crop boxes and return them in descending area order.

    Each box defines a neighborhood through pairwise distance comparisons.
    Duplicate neighborhoods and strict subset groups are discarded before each
    remaining group is merged. Merged rectangles are expanded to squares.

    Args:
        crop_box_list: Mutable list of ``(left, top, right, bottom)`` boxes.
            Boxes are removed and merged boxes are appended to this list.
        image_shape: Image array shape beginning with ``(height, width)``.
        max_merge_dist: Distance fraction multiplied by ``max(image_shape)``
            and truncated to an integer to obtain the pixel threshold.

    Returns:
        A new list of merged boxes sorted by decreasing area. Coordinates may
        be fractional or outside the image until adjusted by the caller.
    """
    # The overlap sentinel (-1) is included whenever the threshold is nonnegative.
    distance_threshold = int(max(image_shape) * max_merge_dist)
    merge_dict = {tuple(box): [] for box in crop_box_list}

    # Build a neighborhood for each original box using a strict distance cutoff.
    for box1 in crop_box_list:
        merge_dict[tuple(box1)] = [
            box2
            for box2 in crop_box_list
            if min_distance_of_rectangles(
                Rect(box1[0], box1[1], box1[2] - box1[0], box1[3] - box1[1]),
                Rect(box2[0], box2[1], box2[2] - box2[0], box2[3] - box2[1]),
            ) < distance_threshold
        ]

    # Sort members to identify duplicate neighborhoods independent of box order.
    merge_list = []

    for merge_group in merge_dict.values():
        if merge_group and sorted(merge_group) not in merge_list:
            merge_list.append(sorted(merge_group))

    temp_merge_list = []

    # A smaller neighborhood is redundant when another group contains all of it.
    for group1 in merge_list:
        for group2 in merge_list:
            if group1 != group2 and set(to_tuple(group1)).issubset(set(to_tuple(group2))):
                temp_merge_list.append(group1)

    for group_to_remove in temp_merge_list:
        if group_to_remove in merge_list:
            merge_list.remove(group_to_remove)

    # Replace each group's original entries with its square union.
    for merge_group in merge_list:
        if merge_group[0] in crop_box_list:
            crop_box_list.remove(merge_group[0])

        for other_box in merge_group[1:]:
            if other_box in crop_box_list:
                crop_box_list.remove(other_box)

        new_merged_box = merge_group[0]

        for other_box in merge_group[1:]:
            new_merged_box = (
                min(new_merged_box[0], other_box[0]),
                min(new_merged_box[1], other_box[1]),
                max(new_merged_box[2], other_box[2]),
                max(new_merged_box[3], other_box[3]),
            )

            # Expand the shorter axis symmetrically around the current union.
            width = new_merged_box[2] - new_merged_box[0]
            height = new_merged_box[3] - new_merged_box[1]
            if width > height:
                difference = (width - height) / 2
                new_merged_box = (
                    new_merged_box[0],
                    new_merged_box[1] - difference,
                    new_merged_box[2],
                    new_merged_box[3] + difference,
                )
            elif width < height:
                difference = (height - width) / 2
                new_merged_box = (
                    new_merged_box[0] - difference,
                    new_merged_box[1],
                    new_merged_box[2] + difference,
                    new_merged_box[3],
                )

        crop_box_list.append(new_merged_box)

    merged_box_list = sorted(
        crop_box_list, key=lambda x: (x[2] - x[0]) * (x[3] - x[1]), reverse=True
    )
    return merged_box_list


def mask_crop_boxes(mask, length=0, padding=0.1, max_merge_dist=1.0):
    """Find square crop boxes around the mask's external connected regions.

    Each external contour in the thresholded mask supplies a bounding rectangle.
    Its padded maximum extent and the requested ``length`` determine a square
    radius; nearby squares are merged and shifted against image boundaries.

    Args:
        mask: Single-channel uint8 array on the 512 x 512 image grid.
        length: Requested minimum side length before integer radius rounding.
            Zero lets the contour size and padding determine the first scale.
        padding: Fractional expansion of each contour's maximum extent before
            converting half that extent to an integer radius.
        max_merge_dist: Fraction of ``max(mask.shape)`` used as the distance
            threshold when merging candidate boxes.

    Returns:
        A list of square crop boxes in ``(left, top, right, bottom)`` order,
        sorted by decreasing area before boundary adjustment. An empty mask
        starts with a full-image box; no image patches are returned here.

    Raises:
        AssertionError: If a box passed to boundary adjustment is not square.
    """

    image_shape = mask.shape
    # Threshold only for contour detection. Training keeps the original mask values.
    binary_mask = np.where(mask > 127, 255, 0).astype(np.uint8)
    # External contours keep enclosed holes from becoming independent crop boxes.
    contours, _ = cv2.findContours(binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return [[0, 0, image_shape[1], image_shape[0]]]

    # Resolve area ties by coordinates so the last region is deterministic.
    bounds = [cv2.boundingRect(contour) for contour in contours]
    bounds.sort(key=lambda box: (box[2] * box[3], box))
    crop_box_list = []
    for x, y, width, height in bounds:
        cx, cy = x + width // 2, y + height // 2
        radius = max(int(max(height, width) * (1 + padding) * 0.5), int(length / 2))
        radius = min(radius, max(image_shape) // 2)
        box = (cx - radius, cy - radius, cx + radius, cy + radius)
        crop_box_list.append(box_within_image(box, image_shape))

    merged_box_list = merge_crop_boxes(
        crop_box_list=crop_box_list, image_shape=image_shape, max_merge_dist=max_merge_dist
    )

    return [box_within_image(box, image_shape) for box in merged_box_list]


def next_crop_box(mask, side, padding=0.0):
    """Select one training or CSP region from a mask on the model grid.

    Each scale retains the last region in descending area order. Converting
    fractional edges separately can leave the width and height one pixel apart.
    """
    boxes = mask_crop_boxes(mask, length=side, padding=padding)
    return tuple(map(int, boxes[-1]))


def resize_image_mask(image, mask):
    """Place the image and mask on the same grid before locating contours."""
    image = cv2.resize(np.asarray(image.convert("RGB")), (512, 512), interpolation=cv2.INTER_LINEAR)
    mask = cv2.resize(np.asarray(mask.convert("L")), (512, 512), interpolation=cv2.INTER_NEAREST)
    return image, mask


def crop_pair(image, mask, box):
    """Slice both arrays with the same integer bounds and retain the original box."""
    x0, y0, x1, y1 = box
    return {
        "crop_img": Image.fromarray(image[y0:y1, x0:x1]).convert("RGB"),
        "crop_mask": Image.fromarray(mask[y0:y1, x0:x1]).convert("L"),
        "box": box,
    }


def training_crops(image, mask, alpha=4.0, initial_padding=1.0):
    """Build the sequence of image-mask pairs used by JS and CSP.

    Start from the padded contour bounds. Later scales use the width of the
    selected region to set the next side length. The full image contributes a
    final training example even when the last contour crop spans the frame.
    """
    if not math.isfinite(alpha) or alpha <= 1:
        raise ValueError("alpha must be finite and greater than one.")
    if not math.isfinite(initial_padding) or initial_padding < 0:
        raise ValueError("initial_padding must be finite and nonnegative.")
    image, mask = resize_image_mask(image, mask)
    scales = []
    length = 0
    while length <= 512:
        padding = initial_padding if not scales else 0.0
        box = next_crop_box(mask, length, padding)
        next_length = int((box[2] - box[0]) * alpha)
        if next_length <= length:
            raise ValueError(f"Training crop width did not advance for box {box}.")
        scales.append(crop_pair(image, mask, box))
        length = next_length
    scales.append(crop_pair(image, mask, (0, 0, 512, 512)))
    return scales


def multi_scale_crop(good_image, mask, alpha=4.0, initial_padding=1.0):
    """Build the sequence of image-mask pairs for Generation-then-Fusion Denoising.

    Each scale retains the last region after contour merging. Its integer width
    determines the next scale. The full image is always the final denoising
    step, even when the preceding region already covers the frame.

    Args:
        good_image: A normal image for generation.
        mask: PIL anomaly mask; pixels above 127 are foreground after conversion
            to grayscale and nearest-neighbor resizing.
        alpha: Factor applied to the current crop width.
        initial_padding: Margin around the anomaly bounds.

    Returns:
        Each item contains ``crop_img`` (RGB PIL image), ``crop_mask`` (grayscale PIL
        image), and ``box`` (left, top, right, bottom) in full-image pixels.
        Right and bottom are exclusive. Each patch retains its box dimensions.

    Raises:
        ValueError: If parameters are invalid or integer rounding prevents the
            requested crop size from increasing.
    """
    if not math.isfinite(alpha) or alpha <= 1:
        raise ValueError("alpha must be finite and greater than one.")
    if not math.isfinite(initial_padding) or initial_padding < 0:
        raise ValueError("initial_padding must be finite and nonnegative.")
    image, mask_array = resize_image_mask(good_image, mask)
    mask_array = np.where(mask_array > 127, 255, 0).astype(np.uint8)
    scales = []
    length = 0
    while length < 512:
        padding = initial_padding if not scales else 0.0
        region = mask_crop_boxes(mask_array, length, padding=padding)[-1]
        # Inference caps oversized merged regions at the image boundary.
        # Truncate the four edges separately before computing the next width.
        box = (0, 0, 512, 512) if region[2] - region[0] > 512 else tuple(map(int, region))
        next_length = int((box[2] - box[0]) * alpha)
        if next_length <= length:
            raise ValueError(f"Inference crop width did not advance for box {box}.")
        scales.append(crop_pair(image, mask_array, box))
        length = next_length
    scales.append(crop_pair(image, mask_array, (0, 0, 512, 512)))
    return scales


crop = multi_scale_crop
