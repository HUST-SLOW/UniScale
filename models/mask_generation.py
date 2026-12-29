"""GFD Stage 1. Data Preparation for Generation-then-Fusion Denoising.

Training masks define the area bounds. U²-Net estimates the foreground for
sampling Perlin masks and placing transformed training contours.
Each record pairs a normal image x_n^g with its target mask m_n^g so that
UniScaleInfer can crop them together at every scale.
"""

import hashlib
import json
import math
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}

PERLIN_THRESHOLD = 0.5
PERLIN_FIXED_ATTEMPTS = 1000
PERLIN_FALLBACK_RANGE = (0.0, 0.8)
PERLIN_MAX_ATTEMPTS = 2000
MAX_NORMAL_IMAGES = 3

# Sample contours independently. Their target area is measured over the full image.
STUCK_TOGETHER_PROBABILITY = 0.01
STUCK_TOGETHER_AREA = (0.18, 0.22)


# ----------------------
# Mask manifests and sample seeds
# ----------------------
def read_manifest(path, args):
    """Load a version-1 manifest for the configured dataset and product.

    Args:
        path: Path to a UTF-8 JSON manifest.
        args: Experiment configuration with ``dataset`` and ``product`` fields.

    Returns:
        dict: Parsed manifest. Record-specific checks belong to the caller.

    Raises:
        FileNotFoundError: The manifest file does not exist.
        ValueError: JSON parsing fails or its version, dataset, or product does
            not match the current experiment.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Manifest does not exist: {path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("version") != 1 or data.get("product") != args.product:
        raise ValueError(f"Manifest schema/product mismatch: {path}")
    if data.get("dataset") != args.dataset:
        raise ValueError(f"Manifest dataset mismatch: {path}")
    return data


def write_manifest(path, data):
    """Write formatted JSON through a temporary file beside the destination.

    Args:
        path: Destination manifest path. Missing parent directories are created.
        data: JSON-serializable manifest contents.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    temporary.replace(path)


def sample_seed(seed, product, anomaly, index):
    """Derive a stable unsigned 32-bit seed for one anomaly sample.

    Args:
        seed: Base experiment seed.
        product: Product name included in the seed identity.
        anomaly: Anomaly name included in the seed identity.
        index: Zero-based sample index within the anomaly category.

    Returns:
        int: The first four SHA-256 bytes of the colon-separated identity,
        interpreted as a little-endian integer.
    """
    value = f"{seed}:{product}:{anomaly}:{index}".encode("utf-8")
    return int.from_bytes(hashlib.sha256(value).digest()[:4], "little")


# ----------------------
# Perlin noise and area bounds
# ----------------------
def perlin(shape, frequency, rng, offset=None):
    """Construct a two-dimensional gradient Perlin field.

    Args:
        shape: Output ``(height, width)`` in pixels.
        frequency: Number of noise cells ``(rows, columns)`` along the two axes.
            Each image dimension must be divisible by its cell count.
        rng: NumPy random generator used to sample gradient directions.
        offset: Optional sampling origin ``(y, x)`` in pixels within the first cell.

    Returns:
        numpy.ndarray: Floating-point array of shape ``(height, width)``. Values
        are signed interpolation results scaled by ``sqrt(2)``. The caller
        applies the threshold directly to this field.

    Raises:
        ValueError: A frequency does not divide its axis or the offset is outside the cell.
    """
    import numpy as np

    height, width = shape
    rows, columns = frequency
    if height % rows or width % columns:
        raise ValueError("Image dimensions must be divisible by Perlin frequency")
    tile_y, tile_x = height // rows, width // columns
    y, x = np.arange(height), np.arange(width)
    lattice = (rows + 1, columns + 1)
    if offset is not None:
        dy, dx = offset
        if not (0 <= dy < tile_y and 0 <= dx < tile_x):
            raise ValueError("Perlin offset must lie within one grid cell")
        # A shifted window can cross the last cell. Extend the gradient
        # lattice by one cell but evaluate only the requested pixels.
        lattice = (rows + 2, columns + 2)
        y, x = y + dy, x + dx
        cell_y, cell_x = (y // tile_y)[:, None], (x // tile_x)[None, :]
    yy, xx = np.meshgrid(y / tile_y, x / tile_x, indexing="ij")
    grid = np.stack((yy % 1, xx % 1), axis=-1)
    angles = 2 * math.pi * rng.random(lattice)
    gradients = np.stack((np.cos(angles), np.sin(angles)), axis=-1)

    def dot(y_offset, x_offset):
        """Project corner gradients onto pixel displacements within each cell."""
        if offset is None:
            values = gradients[y_offset : y_offset + rows, x_offset : x_offset + columns]
            values = values.repeat(tile_y, axis=0).repeat(tile_x, axis=1)
        else:
            values = gradients[cell_y + y_offset, cell_x + x_offset]
        return ((grid - np.array([y_offset, x_offset])) * values).sum(axis=-1)

    # Quintic interpolation keeps the field smooth across adjacent noise cells.
    blend = 6 * grid**5 - 15 * grid**4 + 10 * grid**3

    def lerp(first, second, weight):
        """Interpolate the two corner projections using per-pixel weights."""
        return (second - first) * weight + first

    lower = lerp(dot(0, 0), dot(1, 0), blend[..., 0])
    upper = lerp(dot(0, 1), dot(1, 1), blend[..., 0])
    return math.sqrt(2) * lerp(lower, upper, blend[..., 1])


def training_area_ratios(manifest):
    """Compute anomaly area ratios for each type in the product's EMT training split.

    The ratio is the number of nonzero pixels divided by the full image area.
    The calculation includes all training types, even for a single-type generation run.
    """
    from PIL import Image

    ratios = {name: [] for name in manifest["anomaly_names"]}
    for record in manifest["records"]:
        with Image.open(record["mask_path"]) as image:
            pixels = image.width * image.height
            # Bin zero counts background pixels in both 0/1 and 0/255 masks.
            area = pixels - image.convert("L").histogram()[0]
        if area:
            ratios[record["anomaly"]].append(area / pixels)
    for name, values in ratios.items():
        if not values:
            raise ValueError(f"No nonempty real training masks for {name}")
    return ratios


def product_area_bounds(ranges):
    """Select a shared Perlin area interval from the product's training masks.

    Each pair (l_i, u_i) holds the smallest and largest nonzero area ratios
    for one anomaly type. R = max(u_i) and L = max(l_i) can come from
    different types. R - L measures how far the largest observed anomaly
    extends beyond the largest of the per-type minima.

    The returned fractions bound each connected component. The upper bound
    also limits the combined mask area. At 512 x 512, the strict lower bounds
    0.00002 and 0.0005 admit components starting at 6 and 132 pixels.
    """
    R = max(high for _, high in ranges)
    L = max(low for low, _ in ranges)
    # Round away subtraction noise at the 1% and 2% boundaries.
    spread = round(R - L, 12)
    # Use the peak ratio first. For intermediate peaks, the per-type minima
    # and the gap between L and R determine which area interval applies.
    if R < 0.0025:
        return 0.00002, 0.01
    if R >= 0.05:
        return 0.00002, 0.15
    if L < 0.005 or 0.01 <= spread < 0.02:
        return 0.0005, 0.02
    return 0.00002, 0.05


def area_priors(product, ratios):
    """Combine the shared product interval with anomaly-specific bounds."""
    # Estimate the shared interval from types with a minimum area of at most 15%,
    # excluding the exact category name "stuck_together".
    ranges = []
    for name, values in ratios.items():
        low = min(values)
        if name != "stuck_together" and low <= 0.15:
            ranges.append((low, max(values)))

    # Assign explicit bounds first, then fill the remaining types with the shared interval.
    priors = {}
    if "stuck_together" in ratios:
        priors["stuck_together"] = (0.00002, 0.30)
    if product == "pipe_fryum":
        for name in ("burnt", "similar_colour_spot", "small_scratches"):
            if name in ratios:
                priors[name] = (0.00002, 0.01)
    if len(priors) < len(ratios):
        if not ranges:
            raise ValueError(f"No training anomaly available to estimate area bounds for {product}")
        bounds = product_area_bounds(ranges)
        for name in ratios:
            priors.setdefault(name, bounds)
    return priors


# ----------------------
# Foreground extraction and mask sampling
# ----------------------
class UnusableForeground(ValueError):
    """The current normal image cannot provide a usable foreground."""


class PerlinSamplingError(RuntimeError):
    """No candidate passed the mask filters within the sampling budget."""


class ForegroundPredictor:
    """Estimate a binary object foreground with a frozen U2-Net and Otsu."""

    def __init__(self, checkpoint, device, resolution):
        """Load pretrained foreground weights for inference.

        Args:
            checkpoint: Path to a U2NET(3, 1) state dictionary.
            device: Torch device on which to run the foreground network.
            resolution: Height and width of the returned foreground masks.
        """
        import torch
        from models.modules._u2net import U2NET

        self.device = torch.device(device)
        self.resolution = resolution
        self.net = U2NET(3, 1)
        try:
            state = torch.load(str(checkpoint), map_location="cpu", weights_only=True)
        except TypeError:  # torch.load versions without the weights_only argument.
            state = torch.load(str(checkpoint), map_location="cpu")
        self.net.load_state_dict(state, strict=True)
        self.net.to(self.device).eval().requires_grad_(False)

    def __call__(self, path):
        """Predict the foreground of one normal RGB image.

        Args:
            path: Path to a normal image, converted to RGB on loading.

        Returns:
            numpy.ndarray: Nonempty ``uint8`` array of shape
            ``(resolution, resolution)`` with background 0 and foreground 1.

        Raises:
            ValueError: The input is entirely black, the network prediction is
                constant, or Otsu thresholding produces no foreground pixels.
        """
        import cv2
        import numpy as np
        import torch
        from PIL import Image
        from skimage.transform import resize

        with Image.open(path) as image:
            rgb = np.asarray(image.convert("RGB"))
        # Scale RGB values by the image maximum, then apply ImageNet channel
        # normalization to form the [1, 3, 320, 320] input to U2-Net.
        rgb = resize(rgb, (320, 320), mode="constant")
        maximum = float(rgb.max())
        if maximum <= 0:
            raise UnusableForeground(f"Cannot estimate foreground of an entirely black image: {path}")
        rgb = rgb / maximum
        rgb = (rgb - np.array([0.485, 0.456, 0.406])) / np.array([0.229, 0.224, 0.225])
        tensor = (
            torch.from_numpy(rgb.transpose(2, 0, 1).copy())
            .float()
            .unsqueeze(0)
            .to(self.device)
        )
        with torch.inference_mode():
            # Use the first U2-Net output, removing batch and channel dimensions.
            prediction = self.net(tensor)[0][0, 0]
            span = prediction.max() - prediction.min()
            if float(span) <= 0:
                raise UnusableForeground(f"U2-Net returned a constant foreground map: {path}")
            prediction = (prediction - prediction.min()) / span
            saliency = (prediction.cpu().numpy() * 255).astype(np.uint8)
        saliency = cv2.resize(
            saliency,
            (self.resolution, self.resolution),
            interpolation=cv2.INTER_CUBIC,
        )
        # Otsu's method computes the threshold from the saliency histogram
        # and ignores the numeric threshold argument.
        _, mask = cv2.threshold(saliency, 100, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
        foreground = (mask > 0).astype(np.uint8)
        if not foreground.any():
            raise UnusableForeground(f"U2-Net/Otsu produced an empty foreground: {path}")
        return foreground


def draw_mask(foreground, minimum, maximum, seed, max_attempts, *, rng=None, record=None):
    """Sample a Perlin anomaly mask subject to foreground and area constraints.

    Args:
        foreground: Binary ``(height, width)`` array with values 0 and 1. Its
            dimensions must be divisible by 4 for every sampled noise frequency.
        minimum: Strict lower bound on each component's fraction of image area.
        maximum: Strict upper bound on each component's fraction of image area,
            also used as an inclusive upper bound on their combined area.
        seed: Seed for the sample-local NumPy generator.
        max_attempts: Candidate limit per normal image. None uses the default limit.
        rng: Optional generator continued across backgrounds for this sample.
        record: If supplied, store the successful fallback threshold, cell
            counts and pixel offset in this sample's manifest entry.

    Returns:
        tuple[numpy.ndarray, int]: Nonempty ``uint8`` mask with the foreground's
        shape and values 0 or 255, followed by the one-based successful attempt
        count. The final mask contains between one and six connected components.

    Raises:
        UnusableForeground: No connected foreground region is large enough.
        PerlinSamplingError: No candidate passes the filters within the limit.
    """
    import cv2
    import numpy as np

    if rng is None:
        rng = np.random.default_rng(seed)
    if max_attempts is None:
        max_attempts = PERLIN_MAX_ATTEMPTS
    image_area = foreground.size
    # Intersecting noise with the foreground can split a component, but can
    # never join two disconnected regions or increase their area.
    smallest = max(1, math.floor(minimum * image_area) + 1)
    if smallest >= maximum * image_area:
        raise ValueError("The requested area interval contains no valid pixel count.")
    stats = cv2.connectedComponentsWithStats(np.asarray(foreground, dtype=np.uint8), connectivity=8)[2]
    if len(stats) < 2 or stats[1:, cv2.CC_STAT_AREA].max() < smallest:
        raise UnusableForeground(f"No foreground component covers at least {smallest} pixels.")
    for attempt in range(1, max_attempts + 1):
        if attempt <= PERLIN_FIXED_ATTEMPTS:
            # Sample the cell count independently on each axis with a fixed grid origin.
            frequencies = tuple(2 ** int(rng.integers(0, 3)) for _ in range(2))
            threshold = PERLIN_THRESHOLD
            perlin_noise = perlin(foreground.shape, frequencies, rng)
        else:
            if attempt == PERLIN_FIXED_ATTEMPTS + 1:
                print(f"[Perlin] seed={seed}: varying threshold, grid size and offset", flush=True)
            # Each axis can use up to eight cells when its size permits it.
            # Shift only the noise grid so the foreground stays aligned.
            frequencies = tuple(
                2 ** int(rng.integers(0, 4 if size % 8 == 0 else 3))
                for size in foreground.shape
            )
            threshold = rng.uniform(*PERLIN_FALLBACK_RANGE)
            offset = tuple(
                int(rng.integers(0, size // cells))
                for size, cells in zip(foreground.shape, frequencies)
            )
            perlin_noise = perlin(foreground.shape, frequencies, rng, offset=offset)

        # Intersect the thresholded Perlin field with the foreground.
        candidate = ((perlin_noise > threshold) * foreground).astype(np.uint8)
        count, labels = cv2.connectedComponents(candidate, connectivity=8)
        # OpenCV includes background label 0. Reject overly fragmented initial
        # candidates before applying the individual component-area constraints.
        if not 1 <= count - 1 <= 6:
            continue
        valid = []
        for label in range(1, count):
            area = int((labels == label).sum())
            if minimum * image_area < area < maximum * image_area:
                valid.append((area, label))
        if not 1 <= len(valid) <= 6:
            continue
        if sum(area for area, _ in valid) > maximum * image_area:
            # Keep larger components first. Their total area can equal the cap.
            kept, total = [], 0
            for area, label in sorted(valid, reverse=True):
                if total + area <= maximum * image_area:
                    kept.append((area, label))
                    total += area
            valid = kept
        if 1 <= len(valid) <= 6:
            if record is not None and attempt > PERLIN_FIXED_ATTEMPTS:
                record["perlin_threshold"] = float(threshold)
                record["perlin_frequency"] = list(frequencies)
                record["perlin_offset"] = list(offset)
            return (
                np.isin(labels, [label for _, label in valid]).astype(np.uint8) * 255,
                attempt,
            )
    raise PerlinSamplingError(
        f"No valid Perlin mask after {max_attempts} attempts "
        f"(seed={seed}, area interval=({minimum:.6f}, {maximum:.6f}), "
        f"foreground ratio={float(foreground.mean()):.6f})."
    )


# ----------------------
# Training mask contours
# ----------------------
def stuck_together_templates(train):
    """Extract nonempty training outlines for contour sampling."""
    if train["product"] != "pipe_fryum" or "stuck_together" not in train["anomaly_names"]:
        return []

    import numpy as np
    from PIL import Image

    templates = []
    for record in train["records"]:
        if record["anomaly"] != "stuck_together":
            continue
        path = record["mask_path"]
        with Image.open(path) as image:
            mask = image.convert("L")
            box = mask.getbbox()
            if box is None:
                continue
            pixels = np.asarray(mask.crop(box)) > 0

        # Scan each nonempty row in both directions to get [left, right).
        # Normalizing by the cropped width makes offsets resolution independent.
        # Filling between the outer edges later closes any interior holes.
        rows = pixels[pixels.any(axis=1)]
        width = rows.shape[1]
        left = rows.argmax(axis=1)
        right = width - rows[:, ::-1].argmax(axis=1)
        edges = np.column_stack((left, right)) / width
        templates.append((path, edges))
    if not templates:
        raise ValueError("No nonempty stuck_together mask in the training split")
    return templates


def sample_stuck_together_template(templates, seed):
    """Choose a training outline with probability 0.01, otherwise use Perlin."""
    if not templates:
        return None
    import numpy as np

    # Sample the mask source from a separate random stream.
    rng = np.random.default_rng([seed, 1])
    if rng.random() < STUCK_TOGETHER_PROBABILITY:
        return templates[int(rng.integers(len(templates)))]
    return None


def compact_silhouette(edges, resolution, rng):
    """Turn a pair of offset pieces into a solid, compact anomaly silhouette.

    Each row of edges holds two normalized horizontal coordinates. Work in
    a unit square centered at the origin, then rasterize the outline and
    scale its white pixel count to the requested fraction of the full image.
    """
    import numpy as np
    from PIL import Image, ImageDraw, ImageFilter

    # Trim 6-12% of the rows at each end to remove narrow, tilted tips.
    # Center the two sides independently at -0.5 and +0.5. Retaining 16-26%
    # of each side's deviation from its median preserves a small step at the joint.
    trim = int(len(edges) * rng.uniform(0.06, 0.12))
    edges = edges[trim : len(edges) - trim]
    offsets = edges - np.median(edges, axis=0)
    x = np.array([-0.5, 0.5]) + offsets * rng.uniform(0.16, 0.26)
    y = np.linspace(-0.5, 0.5, len(edges))[:, None]
    # A horizontal shear and optional reflection vary the direction of the offset.
    x += y * rng.uniform(-0.07, 0.07)
    if rng.integers(2):
        x = -x
    # Interpolate the edge slope from top to bottom. At y = -0.5 only
    # the top slope contributes, and at y = +0.5 only the bottom one does.
    top = rng.uniform(0.05, 0.14)
    bottom = rng.uniform(-0.04, 0.04)
    y = y + x * ((0.5 - y) * top + (0.5 + y) * bottom)
    # Trace one side down and the other back up to form a closed polygon.
    # Leave space for the shear, smooth the boundary and restore binary pixels.
    sides = np.stack((x, y), axis=-1)
    contour = np.concatenate((sides[:, 0], sides[::-1, 1]))
    points = np.rint((0.5 + 0.55 * contour) * resolution).astype(int)
    canvas = Image.new("L", (resolution, resolution))
    ImageDraw.Draw(canvas).polygon([tuple(point) for point in points.tolist()], fill=255)
    canvas = canvas.filter(ImageFilter.GaussianBlur(resolution * 0.005))
    canvas = canvas.point(lambda v: 255 if v >= 128 else 0)
    canvas = canvas.crop(canvas.getbbox())

    # For A white pixels and a target of T pixels, scaling both axes by
    # sqrt(T / A) gives area T. Multiplying one axis by the aspect factor and
    # dividing the other by it preserves this area before pixel rounding.
    # Leave 0.2 percentage points at each end for the integer output dimensions.
    lower, upper = STUCK_TOGETHER_AREA
    target = rng.uniform(lower + 0.002, upper - 0.002) * resolution**2
    scale = math.sqrt(target / canvas.histogram()[255])
    aspect = rng.uniform(0.96, 1.04)
    size = (round(canvas.width * scale * aspect), round(canvas.height * scale / aspect))
    return np.asarray(canvas.resize(size, Image.Resampling.NEAREST))


def place_stuck_together(foreground, edges, seed, minimum, maximum):
    """Anchor the complete joined silhouette on a normal object without clipping it."""
    import numpy as np

    rng = np.random.default_rng(seed)
    mask = compact_silhouette(edges, foreground.shape[0], rng)
    height, width = mask.shape
    area = np.count_nonzero(mask) / foreground.size
    if not minimum < area < maximum:
        raise ValueError(f"Joined mask area {area:.6f} outside ({minimum}, {maximum})")

    # Try up to 32 foreground pixels as centers and maximize the number of
    # overlapping pixels. Clamp the bounding box to the image, then paste the
    # entire silhouette so that the joined pieces can extend beyond the object.
    ys, xs = np.nonzero(foreground)
    best_overlap = 0
    for i in rng.choice(len(ys), size=min(32, len(ys)), replace=False):
        y = min(max(0, ys[i] - height // 2), foreground.shape[0] - height)
        x = min(max(0, xs[i] - width // 2), foreground.shape[1] - width)
        overlap = np.count_nonzero(mask & foreground[y:y + height, x:x + width])
        if overlap > best_overlap:
            best_overlap, top, left = overlap, y, x
    if not best_overlap:
        raise ValueError("Cannot place the joined mask on the normal foreground")
    result = np.zeros_like(foreground, dtype=np.uint8)
    result[top:top + height, left:left + width] = mask
    return result


# ----------------------
# Normal image and mask pairing
# ----------------------
def normal_images(directory):
    """List normal image paths in sorted order."""
    directory = Path(directory)
    if not directory.is_dir():
        raise FileNotFoundError(f"Normal-image directory does not exist: {directory}")
    normals = sorted(
        path.resolve()
        for path in directory.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )
    if not normals:
        raise ValueError(f"No normal images found: {directory}")
    return normals


def shuffled_normal_order(size, count):
    """Sample normal image indices without replacement within each round."""
    if size < 1:
        raise ValueError("At least one normal image is required.")
    rng = np.random.default_rng()
    order = []
    while len(order) < count:
        indices = rng.permutation(size).tolist()
        # Swap a repeated index at the round boundary.
        if size > 1 and order and indices[0] == order[-1]:
            j = int(rng.integers(1, size))
            indices[0], indices[j] = indices[j], indices[0]
        order.extend(indices[:count - len(order)])
    return order


def normal_orders(previous, anomalies, size, count):
    """Load or initialize image indices for each anomaly type."""
    orders = dict((previous or {}).get("normal_orders", {}))
    existing = {row["anomaly"] for row in (previous or {}).get("records", [])}
    for anomaly in anomalies:
        if anomaly not in orders:
            if anomaly in existing:
                raise ValueError(f"Missing background order for {anomaly} in the mask manifest.")
            orders[anomaly] = shuffled_normal_order(size, count)
            continue
        order = orders[anomaly]
        if not isinstance(order, list) or len(order) != count or any(
            type(i) is not int or not 0 <= i < size for i in order
        ):
            raise ValueError(f"Invalid background order for {anomaly} in the mask manifest.")
        for start in range(0, count, size):
            indices = order[start:start + size]
            if len(set(indices)) != len(indices):
                raise ValueError(f"Duplicate background in a sampling round for {anomaly}.")
    return orders


def sample_perlin_pair(backgrounds, predict, record, max_attempts):
    """Sample a Perlin mask and record the image used for the successful draw."""
    import numpy as np

    seed = record["seed"]
    rng = np.random.default_rng(seed)
    sample = f'{record["anomaly"]}/{record["id"]}'
    attempts = 0
    for offset, path in enumerate(backgrounds):
        try:
            mask, used = draw_mask(
                predict(path), record["area_ratio_min"], record["area_ratio_max"],
                seed, max_attempts, rng=rng, record=record,
            )
        except (UnusableForeground, PerlinSamplingError) as error:
            if isinstance(error, PerlinSamplingError):
                attempts += max_attempts
            print(f"[Perlin] {sample} on {path}: {error}", flush=True)
            continue
        if offset:
            record["normal_offset"] = offset
            record["normal_image"] = str(path)
            print(f"[Perlin] {sample} paired with {path}", flush=True)
        return mask, attempts + used
    raise PerlinSamplingError(
        f"{sample}: no valid Perlin mask after {attempts} candidates on "
        f"{len(backgrounds)} normal images (seed={seed})."
    )


def generate_masks(args):
    """Generate anomaly masks and update the product manifest.

    Args:
        args: Dataset paths, anomaly types, foreground model and sampling settings.

    Returns:
        dict: Sampling settings and image-mask pairs with their sample IDs,
        seeds, area bounds and attempt counts.

    Raises:
        FileNotFoundError: A required manifest, image directory, real training
            mask, or U2-Net checkpoint is missing.
        ValueError: Configuration, training records, existing generation
            settings, saved mask pixels, or recorded provenance are inconsistent.
        RuntimeError: Perlin sampling exhausts the configured retry limit.
    """
    train = read_manifest(args.train_manifest, args)
    anomalies = list(args.selected_anomalies)
    if not anomalies:
        raise ValueError("No anomaly type selected")
    if len(anomalies) != len(set(anomalies)) or not set(anomalies).issubset(
        train["anomaly_names"]
    ):
        raise ValueError(
            "Selected anomaly names are duplicated or absent from the training manifest"
        )
    resolution, count = int(args.resolution), int(args.num_images)
    repeats = getattr(args, "normal_repeats", None)
    if repeats is not None and (type(repeats) is not int or repeats < 1):
        raise ValueError("normal_repeats must be null or a positive integer.")
    max_attempts = args.mask_max_attempts
    if max_attempts is None:
        max_attempts = PERLIN_MAX_ATTEMPTS
    if resolution <= 0 or resolution % 4 or min(count, max_attempts) <= 0:
        raise ValueError(
            "resolution must be a positive multiple of 4; counts and retries must be positive"
        )
    normals = normal_images(args.normal_data_dir)
    weights = Path(args.u2net_path).expanduser().resolve()
    if not weights.is_file():
        raise FileNotFoundError(f"U2-Net checkpoint does not exist: {weights}")

    # Estimate area bounds from the full training split before selecting anomaly types.
    priors = area_priors(args.product, training_area_ratios(train))
    templates = stuck_together_templates(train)

    # Shared sampling parameters for the product.
    settings = {
        "default_sampler": "perlin",
        "resolution": resolution,
        "num_images": count,
        "seed": int(args.seed),
        "normal_repeats": repeats,
        "max_attempts": max_attempts,
        "u2net_path": str(weights),
        "foreground": "U2NET + Otsu",
        "perlin_frequency_exponents": [0, 1, 2],
        "perlin_threshold": PERLIN_THRESHOLD,
        "component_range": [1, 6],
        "area_source": "training_manifest.records",
        "area_priors": {name: list(bounds) for name, bounds in priors.items()},
        "seed_derivation": (
            "sha256(base_seed:product:anomaly:sample_index), first 4 bytes little-endian"
        ),
    }
    if repeats is None:
        normals = list(dict.fromkeys(normals))
        settings["normal_selection"] = "shuffle_without_replacement_per_anomaly"
        settings["normal_paths_sha256"] = hashlib.sha256(
            b"\0".join(str(path).encode("utf-8") for path in normals)
        ).hexdigest()
    else:
        settings["normal_selection"] = "sorted normal files[(sample_index // normal_repeats) % file_count]"
    if templates:
        settings["stuck_together"] = {
            "method": "training_contour",
            "probability": STUCK_TOGETHER_PROBABILITY,
            "target_area": list(STUCK_TOGETHER_AREA),
            "training_masks": [path for path, _ in templates],
        }
    manifest_path = Path(args.mask_manifest)
    previous = read_manifest(manifest_path, args) if manifest_path.is_file() else None
    # The retry limit applies to new samples.
    previous_settings = (previous or {}).get("generation_settings", {})
    if previous is not None and dict(previous_settings, max_attempts=max_attempts) != settings:
        raise ValueError(
            f"Sampling settings or normal image paths differ from {manifest_path}. "
            "Use a new --output_root for a new mask set."
        )
    records_by_key = {}
    for record in (previous or {}).get("records", []):
        key = (record["anomaly"], record["id"])
        if key in records_by_key:
            raise ValueError(f"Duplicate record in existing mask manifest: {key}")
        if "template_mask" not in record and "max_attempts" not in record:
            # Earlier records have a shared retry limit but no per-sample value.
            record = dict(
                record, max_attempts=None,
                manifest_max_attempts=previous_settings.get("max_attempts"),
            )
        records_by_key[key] = record
    result = {
        "version": 1,
        "dataset": args.dataset,
        "product": args.product,
        "generation_settings": settings,
        "records": list(records_by_key.values()),
    }
    if repeats is None:
        orders = normal_orders(previous, train["anomaly_names"], len(normals), count)
        result["normal_orders"] = orders

    predictor = None

    # Cache binary foregrounds at one bit per pixel.
    @lru_cache(maxsize=1024)
    def packed_foreground(path):
        return np.packbits(predictor(path))

    def foreground_predictor(path):
        return np.unpackbits(packed_foreground(path), count=resolution**2).reshape(resolution, resolution)

    for index in range(count):
        for anomaly in anomalies:
            start = orders[anomaly][index] if repeats is None else index // repeats
            backgrounds = list(dict.fromkeys(
                normals[(start + offset) % len(normals)] for offset in range(MAX_NORMAL_IMAGES)
            ))
            sample_id = f"{index:03d}"
            seed = sample_seed(args.seed, args.product, anomaly, index)
            output = (Path(args.mask_output_dir) / anomaly / f"{sample_id}.png").resolve()
            minimum, maximum = priors[anomaly]
            expected = {
                "id": sample_id,
                "anomaly": anomaly,
                "normal_image": str(backgrounds[0]),
                "mask_path": str(output),
                "seed": seed,
                "area_ratio_min": minimum,
                "area_ratio_max": maximum,
            }
            template = None
            if anomaly == "stuck_together":
                template = sample_stuck_together_template(templates, seed)
            if template is not None:
                expected["template_mask"] = template[0]
            previous_record = records_by_key.get((anomaly, sample_id))
            if output.exists():
                offset = (previous_record or {}).get("normal_offset", 0)
                if type(offset) is not int or not 0 <= offset < len(backgrounds) or (offset and template is not None):
                    raise ValueError(f"Invalid normal-image offset for {output}")
                expected["normal_image"] = str(backgrounds[offset])
                # Validate the saved pair and binary mask before reuse.
                if (
                    previous_record is None
                    or ("template_mask" in previous_record) != (template is not None)
                    or any(previous_record.get(k) != v for k, v in expected.items())
                ):
                    raise ValueError(f"Mask already exists without matching provenance: {output}")
                with Image.open(output) as image:
                    array = np.asarray(image.convert("L"))
                if (
                    array.shape != (resolution, resolution)
                    or not array.any()
                    or not np.isin(array, [0, 255]).all()
                ):
                    raise ValueError(f"Existing mask has invalid shape or pixels: {output}")
                continue

            if predictor is None:
                predictor = ForegroundPredictor(weights, args.device, resolution)

            # Use the foreground to place a contour or restrict Perlin noise.
            if template is not None:
                anomaly_mask = place_stuck_together(
                    foreground_predictor(backgrounds[0]), template[1], seed, minimum, maximum
                )
                attempts = 1
            else:
                expected["max_attempts"] = max_attempts
                anomaly_mask, attempts = sample_perlin_pair(
                    backgrounds, foreground_predictor, expected, max_attempts
                )

            # Save each completed pair.
            output.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(anomaly_mask).save(output)
            expected["attempts"] = attempts
            records_by_key[(anomaly, sample_id)] = expected
            result["records"] = sorted(
                records_by_key.values(), key=lambda r: (r["anomaly"], r["id"])
            )
            write_manifest(manifest_path, result)
        if index % 50 == 0 or index == count - 1:
            print(f"[{args.product}] masks: {index + 1}/{count} per anomaly", flush=True)
    return result
