"""Load UniScale settings, resolve product paths and validate stage inputs."""

import json
import math
import os
import re
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]


# ----------------------
# Experiment configuration
# ----------------------
def config_path(path):
    """Resolve a configuration path relative to the working directory or project root."""
    path = Path(path).expanduser()
    if not path.is_file():
        path = PROJECT_ROOT / path
    return path.resolve()


def load_yaml(path):
    """Load a YAML or JSON configuration file."""
    text = config_path(path).read_text(encoding="utf-8-sig")
    try:
        cfg = json.loads(text)
    except json.JSONDecodeError:
        try:
            import yaml
        except ImportError as error:
            raise RuntimeError("Install PyYAML from requirements.txt to read the experiment config.") from error
        cfg = yaml.safe_load(text)
    if not isinstance(cfg, dict):
        raise ValueError(f"Expected a YAML mapping in {path}.")
    if "training" in cfg and "datasets" not in cfg["training"]:
        return grouped_config(cfg)
    return cfg


def section_args(section):
    """Map dataset, model and optimizer groups to the argument names used by the models."""
    settings = dict(section)
    datasets = dict(settings.pop("datasets", {}))
    batch_size = datasets.pop("batch_size", {})
    models = dict(settings.pop("models", {}))
    prompt = models.pop("prompt", {})
    optimizer = settings.pop("optimizer", {})

    settings.update(datasets)
    if isinstance(batch_size, dict):
        settings.update(batch_size)
    else:
        settings["batch_size"] = batch_size
    settings.update(models)
    settings.update(prompt)
    settings.update(optimizer)
    if "anomaly_token_num" in settings:
        settings["tokens_per_anomaly"] = settings.pop("anomaly_token_num")
    return settings


def shared_args(cfg):
    """Read the paths and defaults common to the three generation stages."""
    settings = dict(cfg.get("paths", {}))
    settings.update(cfg.get("shared", {}))
    # The model directories belong to the shared project layout.
    for stage, key in (("training", "pretrained_model_name_or_path"), ("mask_generation", "u2net_path")):
        model = cfg.get(stage, {}).get("models", {})
        if key in model:
            settings[key] = model[key]
    return settings


def grouped_config(cfg):
    """Convert a flat experiment file to the same groups used in uniscale.yaml."""
    shared = shared_args(cfg)
    train = dict(cfg["training"])
    masks = dict(cfg.get("mask_generation", {}))
    inference = dict(cfg.get("inference", {}))

    def group(values, names):
        return {name: values.pop(name) for name in names if name in values}

    datasets = group(train, ("resolution", "train_fraction", "rotation", "dataloader_num_workers"))
    datasets.setdefault("resolution", shared.get("resolution"))
    datasets["batch_size"] = group(train, ("gen_train_batch_size",))
    models = group(train, ("pretrained_model_name_or_path", "lpips_model_path", "lpips_backbone_path"))
    for name in ("pretrained_model_name_or_path", "lpips_model_path", "lpips_backbone_path"):
        models.setdefault(name, shared.get(name))
    models["prompt"] = group(train, ("initializer_token",))
    models["prompt"]["anomaly_token_num"] = train.pop("tokens_per_anomaly", shared.get("tokens_per_anomaly"))
    optimizer = group(train, (
        "encoder_learning_rate", "lr_scheduler", "lr_warmup_steps", "gradient_accumulation_steps",
        "adam_beta1", "adam_beta2", "adam_weight_decay", "adam_epsilon", "lr_num_cycles",
        "lr_power", "use_8bit_adam",
    ))
    train.update(datasets=datasets, models=models, optimizer=optimizer)
    masks["datasets"] = group(masks, ("num_images", "normal_repeats"))
    masks["models"] = {"u2net_path": masks.pop("u2net_path", shared.get("u2net_path"))}
    inference["models"] = group(inference, (
        "initial_inference_steps", "refinement_inference_steps", "guidance_scale", "negative_prompt", "t_start",
    ))
    cfg.update(training=train, mask_generation=masks, inference=inference)
    return cfg


def stage_defaults(cfg, stage):
    """Carry over optional input paths and checkpoint settings shared by multiple stages."""
    defaults = shared_args(cfg)
    if stage == "mask_generation":
        train = section_args(cfg["training"])
        for key in ("instance_data_dir", "mask_dir", "normal_data_dir", "normal_root"):
            if key in train:
                defaults[key] = train[key]
    elif stage == "inference":
        train = cfg["training"]
        for key in ("output_dir", "gen_train_steps", "checkpointing_steps"):
            if key in train:
                defaults[key] = train[key]
        masks = section_args(cfg["mask_generation"])
        for key in ("normal_data_dir", "normal_root", "mask_manifest", "mask_output_dir"):
            if key in masks:
                defaults[key] = masks[key]
        if "output_dir" in masks:
            defaults["mask_output_dir"] = masks["output_dir"]

    # Accept direct directories as well as paths derived from the dataset and output roots.
    options = section_args(cfg[stage])
    if "output_dir" in options and stage != "training":
        target = "mask_output_dir" if stage == "mask_generation" else "image_output_dir"
        options[target] = options.pop("output_dir")
    for key in (
        "data_root", "normal_root", "instance_data_dir", "mask_dir", "normal_data_dir",
        "output_root", "output_dir", "mask_output_dir", "image_output_dir",
        "train_manifest", "mask_manifest", "generation_manifest", "checkpoint_dir",
        "gen_train_steps", "checkpointing_steps", "initial_padding", "alpha",
        "device", "seed", "lr_warmupup_steps", "pretrained_model_name_or_path", "u2net_path",
    ):
        if key in options:
            defaults[key] = options[key]
    return defaults


# ----------------------
# Product catalog and resource paths
# ----------------------
def resolve_path(value):
    """Expand a resource path and anchor relative paths to the project root.

    Unix absolute paths and Windows drive paths are returned without adding the
    project root. ``None`` is preserved for optional resources. User-home and
    environment-variable expansion use the host operating system's rules.
    """
    if value is None:
        return None
    value = os.path.expandvars(os.path.expanduser(str(value)))
    if value.startswith("/") or re.match(r"^[A-Za-z]:[\\/]", value):
        return value
    return str((PROJECT_ROOT / value).resolve())


def load_catalog(dataset="visa"):
    """Read the ordered mapping from products to their anomaly names.

    Catalog order determines the token mapping shared by training and inference.
    The parser skips blank lines and comments.

    Args:
        dataset: Dataset suffix in ``configs/product-anomaly-<dataset>.txt``.

    Returns:
        Dictionary mapping each product to an ordered list of anomaly names.

    Raises:
        ValueError: The catalog is missing or contains duplicate products/anomalies.
    """
    path = PROJECT_ROOT / "configs" / ("product-anomaly-" + dataset + ".txt")
    if not path.is_file():
        raise ValueError(f"Missing product and anomaly catalog for {dataset}: {path}")
    catalog = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        product, names = line.split(":", 1)
        anomalies = [name.strip() for name in names.split(",") if name.strip()]
        if product.strip() in catalog or len(anomalies) != len(set(anomalies)):
            raise ValueError("Duplicate product/anomaly in %s" % path)
        catalog[product.strip()] = anomalies
    return catalog


# ----------------------
# Stage settings and prompt mapping
# ----------------------
def parse_experiment(stage, argv=None):
    """Resolve the same arguments as an example when called from a Python script."""
    if stage == "train":
        from examples.UniScale_main import get_args, load_args
    elif stage == "masks":
        from examples.UniScale_mask import get_args, load_args
    elif stage == "infer":
        from examples.UniScale_infer import get_args_infer as get_args, load_args
    else:
        raise ValueError(f"Unknown experiment stage: {stage}")

    args = get_args(argv)
    return load_args(load_yaml(args.config), args)


def resolve_experiment(cfg, args, stage, settings):
    """Apply command-line settings before deriving product prompts, steps and paths."""
    dataset = args.dataset or cfg.get("dataset", "visa")
    catalog = load_catalog(dataset)
    if args.product not in catalog:
        raise ValueError(
            "Unknown product %r; choose from %s" % (args.product, ", ".join(catalog))
        )

    # None means omitted. Explicit False and zero are valid overrides.
    for key, value in vars(args).items():
        if key not in ("config", "dataset", "product", "selected_anomalies") and value is not None:
            settings[key] = value

    for key in [
        "data_root",
        "normal_root",
        "pretrained_model_name_or_path",
        "output_root",
        "u2net_path",
        "lpips_model_path",
        "lpips_backbone_path",
    ]:
        settings[key] = resolve_path(settings.get(key))

    if stage == "infer":
        # These parameters belong to mask generation.
        settings.pop("u2net_path", None)
        settings.pop("seed", None)

    # Assign tokens in catalog order, including types outside the selected subset.
    anomaly_names = catalog[args.product]
    selected = args.selected_anomalies or list(anomaly_names)
    if len(set(selected)) != len(selected) or any(name not in anomaly_names for name in selected):
        raise ValueError("Selected anomalies must be unique entries in the product catalog.")
    if stage == "train" and selected != anomaly_names:
        raise ValueError(
            "Training uses all anomaly types of one product. Omit --anomaly for training."
        )
    token_count = int(settings["tokens_per_anomaly"])
    if token_count < 1:
        raise ValueError("tokens_per_anomaly must be positive.")
    prompt_mapping = {
        name: " ".join("sks%d" % (i * token_count + j + 1) for j in range(token_count))
        for i, name in enumerate(anomaly_names)
    }

    # The number of anomaly types determines the default checkpoint interval.
    if stage in ("train", "infer"):
        total_steps = len(anomaly_names) * int(settings["steps_per_anomaly"])
        settings.setdefault("gen_train_steps", total_steps + int(settings["extra_train_steps"]))
        settings.setdefault("checkpointing_steps", total_steps)
    validate_settings(settings, stage)

    settings.update(
        project_root=str(PROJECT_ROOT),
        config_path=str(config_path(args.config)),
        stage=stage,
        dataset=dataset,
        product=args.product,
        anomaly_names=list(anomaly_names),
        anomalies_explicit=bool(args.selected_anomalies),
        selected_anomalies=selected,
        prompt_mapping=prompt_mapping,
        placeholder_tokens=[token for prompt in prompt_mapping.values() for token in prompt.split()],
    )
    resolve_directories(settings)
    del args.config
    vars(args).update(settings)
    return args


def validate_settings(settings, stage):
    """Check dimensions, sample counts and the training schedule before loading models."""
    if stage in ("train", "masks", "infer") and settings["resolution"] != 512:
        raise ValueError("UniScale requires resolution=512 for the crop and latent grids.")
    if stage in ("train", "masks") and not 0 < settings["train_fraction"] <= 1:
        raise ValueError("train_fraction must be in (0,1].")
    if stage != "train" and settings["num_images"] < 1:
        raise ValueError("num_images must be positive.")
    if stage in ("train", "infer"):
        if not math.isfinite(settings["alpha"]) or settings["alpha"] <= 1:
            raise ValueError("alpha must be finite and greater than one.")
        if not math.isfinite(settings["initial_padding"]) or settings["initial_padding"] < 0:
            raise ValueError("initial_padding must be finite and nonnegative.")
        if stage == "train" or not settings.get("checkpoint_dir"):
            if settings["gen_train_steps"] < 1 or settings["checkpointing_steps"] < 1:
                raise ValueError("Training steps and checkpoint intervals must be positive.")
            if settings["gen_train_steps"] < settings["checkpointing_steps"]:
                raise ValueError("Training must reach the first checkpoint interval.")
    if stage == "train":
        if "lr_warmupup_steps" in settings:
            raise ValueError("Use lr_warmup_steps instead of lr_warmupup_steps.")
        if not math.isfinite(settings["csp_weight"]) or settings["csp_weight"] <= 0:
            raise ValueError("Cross-Scale Perception requires a positive csp_weight.")
        if settings["gen_train_batch_size"] < 1 or settings["gradient_accumulation_steps"] < 1:
            raise ValueError("Batch size and gradient accumulation steps must be positive.")
        if settings["dataloader_num_workers"] < 0:
            raise ValueError("dataloader_num_workers must be nonnegative.")
    repeats = settings.get("normal_repeats")
    if stage in ("masks", "infer") and repeats is not None and (type(repeats) is not int or repeats < 1):
        raise ValueError("normal_repeats must be null or a positive integer.")
    if stage == "masks":
        limit = settings.get("mask_max_attempts")
        if limit is not None and limit < 1:
            raise ValueError("mask_max_attempts must be positive when set.")


def resolve_directories(settings):
    """Use explicit directories first, then derive missing paths from the project layout."""
    product = settings["product"]
    dataset = settings["dataset"]
    data = Path(settings["data_root"]) / product
    normal_root = settings["normal_root"]
    normal_dir = Path(normal_root) / product / "good" if normal_root else data / "train" / "good"
    output = Path(settings["output_root"])
    dataset_product = Path(dataset) / product
    manifest_dir = output / "manifests" / dataset_product

    defaults = {
        "instance_data_dir": data / "test",
        "mask_dir": data / "ground_truth",
        "normal_data_dir": normal_dir,
        "output_dir": output / "checkpoints" / dataset_product,
        "mask_output_dir": output / "masks" / dataset_product,
        "image_output_dir": output / "images" / dataset_product,
        "train_manifest": manifest_dir / "training.json",
        "mask_manifest": manifest_dir / "masks.json",
        "generation_manifest": manifest_dir / "generated.json",
    }
    for key, default in defaults.items():
        settings[key] = resolve_path(settings.get(key)) or str(default)

    # The default checkpoint step is the last scheduled save at or before the final training step.
    if settings.get("checkpoint_dir"):
        settings["checkpoint_dir"] = resolve_path(settings["checkpoint_dir"])
    elif settings["stage"] in ("train", "infer"):
        interval = settings["checkpointing_steps"]
        last_step = settings["gen_train_steps"] // interval * interval
        checkpoint = Path(settings["output_dir"]) / f"generation-checkpoint-{last_step}"
        settings["checkpoint_dir"] = str(checkpoint)


# ----------------------
# Experiment plans and manifests
# ----------------------
def print_plan(args):
    """Print all resolved namespace fields as readable JSON without writing files."""
    print(json.dumps(vars(args), ensure_ascii=False, indent=2))


def write_json(path, payload):
    """Write UTF-8 JSON to a sibling temporary file, then replace the destination.

    Parent directories are created as needed. Non-ASCII text is preserved, and
    the serialized file uses two-space indentation and a final newline.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    with temp.open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    os.replace(str(temp), str(path))


def resolve_file_path(value, manifest_directory):
    """Resolve an image or mask path relative to its input manifest."""
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = manifest_directory / path
    path = path.resolve()
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


def read_manifest(path):
    """Load a JSON manifest and check its top-level mapping and record list.

    Dataset identity, individual record fields, and stage-specific constraints
    are validated by the caller. UTF-8 files with a BOM are accepted.

    Raises:
        ValueError: The payload is not a mapping containing a ``records`` list.
    """
    with Path(path).open("r", encoding="utf-8-sig") as handle:
        result = json.load(handle)
    if not isinstance(result, dict) or not isinstance(result.get("records"), list):
        raise ValueError("Invalid manifest: %s" % path)
    return result


def validate_product_checkpoint(checkpoint_dir, prompt_mapping):
    """Use catalog tokens for checkpoints saved without a prompt map."""
    checkpoint = Path(checkpoint_dir)
    for name in ("unet", "text_encoder", "tokenizer"):
        if not (checkpoint / name).is_dir():
            raise FileNotFoundError("Missing trained checkpoint component: %s" % (checkpoint / name))
    path = checkpoint / "prompt_mapping.json"
    if path.is_file():
        saved = json.loads(path.read_text(encoding="utf-8-sig"))
        if isinstance(saved, dict):
            saved = saved.get("prompt_mapping", saved)
        if saved != prompt_mapping:
            raise ValueError("Checkpoint prompt_mapping.json differs from the product's token mapping.")


def inference_pairs(args):
    """Load image-mask pairs from a manifest or consecutive numbered groups."""
    path = Path(args.mask_manifest)
    if path.is_file():
        manifest = read_manifest(path)
        if getattr(args, "mask_directory_explicit", False):
            root = Path(args.mask_output_dir)
            for row in manifest["records"]:
                if row["anomaly"] in args.selected_anomalies:
                    expected = root / row["anomaly"] / (str(row["id"]) + ".png")
                    if expected.resolve() != resolve_file_path(row["mask_path"], path.parent):
                        raise ValueError(f"Mask directory and manifest disagree for {expected}. Specify the matching --mask_manifest.")
    else:
        if getattr(args, "normal_repeats", None) is None or getattr(args, "mask_manifest_explicit", False):
            raise FileNotFoundError(
                f"Missing mask manifest: {path}. Supply --mask_manifest with the saved background pairs."
            )
        from models.mask_generation import normal_images

        root = Path(args.mask_output_dir)
        if not root.is_dir():
            raise FileNotFoundError(f"Missing mask manifest {args.mask_manifest} and mask directory {root}.")
        normals = normal_images(args.normal_data_dir)
        records = []
        for anomaly in args.selected_anomalies:
            folder = root / anomaly
            if not folder.is_dir():
                continue
            masks = [p for p in folder.glob("*.png") if p.stem.isdecimal() and p.is_file()]
            for path in sorted(masks, key=lambda p: int(p.stem))[:args.num_images]:
                index = int(path.stem)
                normal = normals[(index // args.normal_repeats) % len(normals)]
                records.append({
                    "anomaly": anomaly, "id": path.stem,
                    "mask_path": str(path.absolute()), "normal_image": str(normal),
                })
        manifest = {"version": 1, "dataset": args.dataset, "product": args.product, "records": records}

    if not getattr(args, "anomalies_explicit", True):
        available = {row["anomaly"] for row in manifest["records"]}
        selected = [name for name in args.selected_anomalies if name in available]
        if not selected:
            raise ValueError("No masks found for the selected product's anomaly types.")
        if selected != args.selected_anomalies:
            missing = [name for name in args.selected_anomalies if name not in available]
            print("Skipping anomaly types without masks:", ", ".join(missing))
            args.selected_anomalies = selected
    return manifest


def preserve_previous(path, destination=None):
    """Keep an earlier result on reruns without overwriting previous backups."""
    path = Path(path)
    if not path.exists():
        return
    destination = destination or path.with_name(path.name + ".previous")
    destination.parent.mkdir(parents=True, exist_ok=True)
    previous = destination
    index = 1
    while previous.exists():
        previous = destination.with_name(f"{destination.stem}.{index}{destination.suffix}")
        index += 1
    path.rename(previous)


# ----------------------
# Stage preparation and input validation
# ----------------------
def prepare_stage(args):
    """Check inputs and prepare training pairs. Exit after a requested preview or input check."""
    if args.dry_run:
        print_plan(args)
        raise SystemExit(0)

    validate_stage(args)
    if args.validate_inputs:
        raise SystemExit(0)

    print_plan(args)
    if args.stage in ("train", "masks"):
        from datasets.uniscale_dataset import prepare_training_manifest

        # Both stages use the same image-mask pairs to learn tokens and estimate mask areas.
        prepare_training_manifest(args)


def validate_stage(args):
    """Check the selected stage's data, component paths, and explicit weight files.

    Training and mask generation validate the training pairs. Inference checks
    the checkpoint and the normal image associated with each mask.

    Args:
        args: Resolved experiment namespace, including ``stage`` and stage paths.

    Raises:
        FileNotFoundError: A required directory, record file, or weight is absent.
        ValueError: Pairing, product identity, or requested sample counts disagree.
    """
    if args.stage in ("train", "masks"):
        from datasets.uniscale_dataset import image_files, prepare_training_manifest

        manifest = prepare_training_manifest(args, write=False)
        print("Training split:", json.dumps(manifest["counts"], ensure_ascii=False))
    if args.stage in ("train", "infer"):
        model = Path(args.pretrained_model_name_or_path)
        components = ["vae", "scheduler"]
        if args.stage == "train":
            components.extend(["tokenizer", "text_encoder", "unet"])
        for name in components:
            if not (model / name).is_dir():
                raise FileNotFoundError("Missing Stable Diffusion component: %s" % (model / name))
    if args.stage == "masks":
        if not image_files(args.normal_data_dir):
            raise ValueError("No normal images available.")
        if not Path(args.u2net_path).is_file():
            raise FileNotFoundError("U2Net weights not found: %s" % args.u2net_path)
    if args.stage == "infer":
        validate_product_checkpoint(args.checkpoint_dir, args.prompt_mapping)
        manifest = inference_pairs(args)
        validate_records(args, manifest, ("normal_image", "mask_path"))
    if args.stage == "train":
        validate_weights(args, ("lpips_model_path", "lpips_backbone_path"))
    print("Input validation passed.")


def validate_weights(args, weight_fields):
    """Check explicitly configured weight paths without loading the models."""
    for field in weight_fields:
        value = getattr(args, field, None)
        if value is not None and not Path(value).is_file():
            raise FileNotFoundError(
                "Configured %s weights do not exist: %s" % (field, value)
            )


def validate_records(args, manifest, fields, *, exact_count=False):
    """Validate selected samples, their required files, and per-anomaly counts.

    Args:
        args: Namespace identifying the product, selected anomalies, stage, and
            requested ``num_images`` per anomaly.
        manifest: Manifest whose ``records`` contain anomaly names and sample IDs.
        fields: Record keys whose values must point to existing files.
        exact_count: Require exactly the requested number of samples per anomaly.

    Raises:
        ValueError: Product identity differs, a selected sample ID repeats, or
            sample counts do not meet the requested limits.
        FileNotFoundError: A selected record references a missing file.
    """
    if manifest.get("dataset") != args.dataset or manifest.get("product") != args.product:
        raise ValueError("Manifest dataset/product does not match the selected experiment.")
    selected = set(args.selected_anomalies)
    seen = set()
    counts = {name: 0 for name in selected}
    for record in manifest["records"]:
        if record.get("anomaly") not in selected:
            continue
        key = (record["anomaly"], str(record["id"]))
        if key in seen:
            raise ValueError("Duplicate manifest sample: %s" % (key,))
        seen.add(key)
        counts[record["anomaly"]] += 1
        for field in fields:
            if args.stage == "infer":
                resolve_file_path(record[field], Path(args.mask_manifest).parent)
            elif not Path(record[field]).is_file():
                raise FileNotFoundError(record[field])
    if any(count < args.num_images for count in counts.values()):
        raise ValueError("Not enough paired records for requested num_images: %s" % counts)
    if exact_count and any(count != args.num_images for count in counts.values()):
        raise ValueError(
            "Expected exactly num_images paired records per selected anomaly: %s"
            % counts
        )
