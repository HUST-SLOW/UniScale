"""Coordinate transforms for Multi-Scale Cropping, augmentation and fusion.

Boxes use ``(left, top, right, bottom)`` image coordinates. Right and bottom
denote exclusive crop boundaries, so a square image of side ``size`` occupies
``(0, 0, size, size)``. These helpers operate on coordinates without image arrays.
"""

import math


def contains(outer, inner):
    """Check whether one box encloses another, allowing shared boundaries.

    Args:
        outer: Four coordinates of the containing box.
        inner: Four coordinates of the box to test.

    Returns:
        True if every boundary of ``inner`` lies within ``outer``.
    """
    return (
        outer[0] <= inner[0]
        and outer[1] <= inner[1]
        and outer[2] >= inner[2]
        and outer[3] >= inner[3]
    )


def covering_square(boxes, size=512):
    """Enclose boxes in an integer square inside a square image.

    The union determines the required side length. Its center determines the
    initial placement, which is shifted inward at image boundaries. The result
    is checked against every input box after rounding and clipping.

    Args:
        boxes: Nonempty sequence of ``(left, top, right, bottom)`` boxes in the
            same image coordinate system.
        size: Image width and height, in pixels.

    Returns:
        An integer ``(left, top, right, bottom)`` tuple enclosing all boxes.

    Raises:
        ValueError: If there are no boxes, the computed side is nonpositive, or
            the inputs cannot fit within a square bounded by the image.
    """
    if not boxes:
        raise ValueError("No boxes to merge.")
    x0, y0 = min(b[0] for b in boxes), min(b[1] for b in boxes)
    x1, y1 = max(b[2] for b in boxes), max(b[3] for b in boxes)
    side = min(size, int(math.ceil(max(x1 - x0, y1 - y0))))
    if side <= 0:
        raise ValueError("Degenerate crop box.")
    left = min(max(int(math.floor((x0 + x1 - side) / 2)), 0), size - side)
    top = min(max(int(math.floor((y0 + y1 - side) / 2)), 0), size - side)
    box = (left, top, left + side, top + side)
    if not all(contains(box, candidate) for candidate in boxes):
        raise ValueError("Cannot fit crop boxes inside the image.")
    return box


def relative_box(small_box, big_box, size=512):
    """Find the destination of the current crop during Progressive Anomaly Fusion.

    Both boxes refer to the full image. Project each edge into the next
    crop at model resolution. Check the fractional coordinates before
    truncation so that a small out-of-bounds offset still triggers fallback.

    Args:
        small_box: Current ``(left, top, right, bottom)`` box to project.
        big_box: Next crop whose extracted image is resized.
        size: Width and height of the resized crop, in pixels.

    Returns:
        The projected box, or the original box when any edge falls outside
        the resized crop.

    Raises:
        ValueError: If the next crop has zero or negative width or height.
    """
    outer_width, outer_height = big_box[2] - big_box[0], big_box[3] - big_box[1]
    if min(outer_width, outer_height) <= 0:
        raise ValueError("Empty containing crop.")
    projected = (
        (small_box[0] - big_box[0]) / outer_width * size,
        (small_box[1] - big_box[1]) / outer_height * size,
        (small_box[2] - big_box[0]) / outer_width * size,
        (small_box[3] - big_box[1]) / outer_height * size,
    )
    if all(0 <= value <= size for value in projected):
        return tuple(map(int, projected))
    return tuple(small_box)


def transform_box(box, angle=0, flip=None, size=512):
    """Map a box through a right-angle rotation and an optional flip.

    Rotate the box in the full image first, then flip it along the rotated
    axes to match the order of the PIL transforms.

    Args:
        box: ``(left, top, right, bottom)`` box in the original square image.
        angle: Counter-clockwise rotation in degrees: 0, 90, 180, or 270.
        flip: ``"horizontal"``, ``"vertical"``, or None for no flip.
        size: Width and height of the square image, in pixels.

    Returns:
        The transformed ``(left, top, right, bottom)`` tuple.

    Raises:
        ValueError: If the rotation angle or flip direction is unsupported.
    """
    if angle not in (0, 90, 180, 270):
        raise ValueError("Only right-angle experiment augmentation is supported.")
    x0, y0, x1, y1 = box
    for _ in range(angle // 90):
        x0, y0, x1, y1 = y0, size - x1, y1, size - x0
    if flip == "horizontal":
        x0, x1 = size - x1, size - x0
    elif flip == "vertical":
        y0, y1 = size - y1, size - y0
    elif flip is not None:
        raise ValueError("Unknown flip: %s" % flip)
    return (x0, y0, x1, y1)
