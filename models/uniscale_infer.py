"""Generation-then-Fusion Denoising (GFD) for UniScale inference."""

import hashlib
import json
import re
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from datasets.crop import multi_scale_crop
from models.modules._inference_attention import AttentionStore, register_attention_control
from utils.load_config import (
    inference_pairs, preserve_previous, resolve_file_path, validate_product_checkpoint, write_json,
)
from utils.geometry import relative_box


def load_json(path):
    with Path(path).open("r", encoding="utf-8-sig") as handle:
        return json.load(handle)


def model_fingerprint(root, components):
    """Hash the relative paths and file contents of the components used for inference."""
    fingerprint = hashlib.sha256()
    for component in sorted(components):
        for path in sorted((root / component).rglob("*")):
            if not path.is_file():
                continue
            content = hashlib.sha256()
            with path.open("rb") as stream:
                for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                    content.update(chunk)
            fingerprint.update(path.relative_to(root).as_posix().encode("utf-8") + b"\0")
            fingerprint.update(content.digest())
    return fingerprint.hexdigest()


def sample_from_unet(output):
    """Extract the prediction tensor from supported U-Net output containers."""
    if isinstance(output, (tuple, list)):
        return output[0]
    if hasattr(output, "sample"):
        return output.sample
    if isinstance(output, dict) and "sample" in output:
        return output["sample"]
    raise TypeError(f"Unsupported U-Net result: {type(output).__name__}")


def check_local_backend(module):
    expected = Path(__file__).resolve().parents[1] / "diffusers"
    actual = Path(module.__file__).resolve().parent
    if actual != expected:
        raise ImportError(
            f"UniScale inference requires its bundled diffusers at {expected}. Loaded {actual}. "
            "Start the stage through examples/UniScale_infer.py in a fresh process."
        )
    return expected


def preprocess_mask(mask, height, width, device):
    """Map the binary anomaly mask to all four channels of the VAE latent grid."""
    array = np.asarray(mask.convert("L"), dtype=np.float32)
    tensor = torch.from_numpy((array >= 0.5).astype(np.float32))
    tensor = tensor.unsqueeze(0).unsqueeze(0).repeat(1, 4, 1, 1).to(device)
    return F.interpolate(tensor, size=(height, width), mode="nearest")


def paste_image(generated, next_image, next_mask, box):
    """Transfer the generated anomaly into the next larger normal crop.

    The projected box locates the entire previous crop. The target mask
    selects only the anomaly pixels, preserving the new crop's background.
    """
    x1, y1, _, y2 = map(int, box)
    side = y2 - y1
    original = np.asarray(next_image, dtype=np.float32) / 255.0
    pasted = original.copy()
    # Truncating projected edges can change the width by one pixel. Anchor
    # the square patch at the upper left and use its projected height.
    patch = np.asarray(generated.resize((side, side)), dtype=np.float32) / 255.0
    target = pasted[y1:y2, x1:x1 + side]
    target[:] = patch[:target.shape[0], :target.shape[1]]
    mask = np.asarray(next_mask, dtype=np.float32)[..., None] / 255.0
    composite = mask * pasted + (1.0 - mask) * original
    return Image.fromarray((composite * 255.0).astype(np.uint8))


class UniScaleInfer:
    """Load one product checkpoint and generate selected anomaly image pairs."""

    def __init__(self, args):
        self.args = args
        self.device = torch.device(args.device)
        self.output_dir = Path(args.image_output_dir).expanduser().resolve()

        # ----------------------
        # Dataset and mask settings
        # ----------------------
        self.resolution = int(args.resolution)
        self.selected_anomalies = list(args.selected_anomalies)
        self.manifest_path = Path(args.mask_manifest).expanduser().resolve()
        self.generation_manifest = Path(args.generation_manifest).expanduser().resolve()

        # ----------------------
        # Model and prompt settings
        # ----------------------
        self.checkpoint_dir = Path(args.checkpoint_dir).expanduser().resolve()
        self.base_model_dir = Path(args.pretrained_model_name_or_path).expanduser().resolve()
        self.prompt_mapping = dict(args.prompt_mapping)

        # ----------------------
        # Generation and refinement settings
        # ----------------------
        self.initial_inference_steps = args.initial_inference_steps
        self.refinement_inference_steps = args.refinement_inference_steps
        self.guidance_scale = args.guidance_scale
        self.t_start = args.t_start

        self.validate_settings()
        self.records = self.load_records()
        self.validate_checkpoint()
        self.vae = self.tokenizer = self.text_encoder = self.unet = self.scheduler = None

    def validate_settings(self):
        args = self.args
        if self.resolution != 512:
            raise ValueError("UniScale inference requires resolution=512.")
        if float(args.alpha) <= 1:
            raise ValueError("alpha must exceed one so crop scales advance.")
        if float(args.initial_padding) < 0:
            raise ValueError("initial_padding must be nonnegative.")
        if int(args.num_images) < 1:
            raise ValueError("num_images must be positive for each selected anomaly.")
        anomalies = self.selected_anomalies
        if not anomalies or len(set(anomalies)) != len(anomalies):
            raise ValueError("selected_anomalies must be a nonempty list without duplicates.")
        for anomaly in anomalies:
            if not isinstance(anomaly, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", anomaly):
                raise ValueError(f"Invalid anomaly directory name: {anomaly!r}")
            if anomaly not in self.prompt_mapping:
                raise ValueError(f"Missing training prompt mapping for anomaly {anomaly!r}.")
        for field in ("initial_inference_steps", "refinement_inference_steps"):
            if not 1 <= int(getattr(self, field)) <= 1000:
                raise ValueError(f"{field} must lie between 1 and 1000.")
        if not 0 <= int(self.t_start) < 1000:
            raise ValueError("t_start must lie between 0 and 999 for the SD1.4 experiment.")
        if self.generation_manifest == self.manifest_path:
            raise ValueError("Generation manifest must not overwrite the input mask manifest.")

    def load_records(self):
        """Pair each normal image and mask, then seed diffusion by image number."""
        manifest = inference_pairs(self.args)
        self.selected_anomalies = list(self.args.selected_anomalies)
        if manifest.get("version") != 1:
            raise ValueError("Unsupported mask manifest version; expected version=1.")
        for field in ("dataset", "product"):
            if manifest.get(field) != getattr(self.args, field):
                raise ValueError(f"Mask manifest {field} does not match the inference configuration.")
        source_records = manifest.get("records")
        if not isinstance(source_records, list):
            raise ValueError("Mask manifest records must be a list.")
        self.mask_generation_settings = manifest.get("generation_settings")
        orders = manifest.get("normal_orders")
        self.normal_order_sha256 = None
        if orders is not None:
            data = json.dumps(orders, sort_keys=True, separators=(",", ":")).encode("utf-8")
            self.normal_order_sha256 = hashlib.sha256(data).hexdigest()
        grouped = {anomaly: [] for anomaly in self.selected_anomalies}
        seen = set()
        for source in source_records:
            if not isinstance(source, dict):
                raise ValueError("Every mask manifest record must be an object.")
            anomaly = source.get("anomaly")
            if anomaly not in grouped:
                continue
            identifier = source.get("id")
            if not isinstance(identifier, str) or not re.fullmatch(
                r"[A-Za-z0-9][A-Za-z0-9_-]*", identifier
            ):
                raise ValueError(f"Unsafe or missing sample id in mask manifest: {identifier!r}")
            key = (anomaly, identifier)
            if key in seen:
                raise ValueError(f"Duplicate mask manifest sample: {key}")
            seen.add(key)
            record = dict(source)
            # Numeric IDs seed diffusion. The mask seed is stored separately.
            if identifier.isdecimal():
                if "seed" in source:
                    record["mask_seed"] = source["seed"]
                record["seed"] = int(identifier)
            elif "seed" not in record:
                record["seed"] = len(grouped[anomaly])
            if not isinstance(record["seed"], int) or isinstance(record["seed"], bool) or record["seed"] < 0:
                raise ValueError(f"Invalid diffusion seed for sample {key}.")
            for field in ("normal_image", "mask_path"):
                if not isinstance(source.get(field), str) or not source[field]:
                    raise ValueError(f"Manifest sample {key} has no {field}.")
                record[field] = str(resolve_file_path(source[field], self.manifest_path.parent))
            grouped[anomaly].append(record)
        records = []
        count = self.args.num_images
        for anomaly in self.selected_anomalies:
            if len(grouped[anomaly]) < count:
                raise ValueError(
                    f"{anomaly}: requested {count} images, "
                    f"but manifest contains only {len(grouped[anomaly])} pairs."
                )
            records.extend(grouped[anomaly][:count])
        return records

    def validate_checkpoint(self):
        """Check the learned token mapping and local model components."""
        validate_product_checkpoint(self.checkpoint_dir, self.prompt_mapping)
        for component in ("vae", "scheduler"):
            if not (self.base_model_dir / component).is_dir():
                raise FileNotFoundError(self.base_model_dir / component)

    def load_models(self):
        """Load the base VAE and scheduler alongside the product checkpoint."""
        import diffusers

        check_local_backend(diffusers)
        from diffusers import AutoencoderKL, DDIMScheduler, UNet2DConditionModel
        from transformers import CLIPTextModel, CLIPTokenizer

        base = str(self.base_model_dir)
        self.vae = AutoencoderKL.from_pretrained(
            base, subfolder="vae", local_files_only=True
        ).to(self.device).eval()
        self.scheduler = DDIMScheduler.from_pretrained(
            base, subfolder="scheduler", local_files_only=True
        )

        checkpoint = str(self.checkpoint_dir)
        self.tokenizer = CLIPTokenizer.from_pretrained(
            checkpoint, subfolder="tokenizer", local_files_only=True
        )
        self.text_encoder = CLIPTextModel.from_pretrained(
            checkpoint, subfolder="text_encoder", local_files_only=True
        ).to(self.device).eval()
        self.unet = UNet2DConditionModel.from_pretrained(
            checkpoint, subfolder="unet", local_files_only=True
        ).to(self.device).eval()

        vocabulary = self.tokenizer.get_vocab()
        for anomaly in self.selected_anomalies:
            tokens = self.prompt_mapping[anomaly].split()
            missing = [token for token in tokens if token not in vocabulary]
            if missing:
                raise ValueError(f"Checkpoint tokenizer lacks tokens for {anomaly}: {missing}")

    def autocast(self):
        return torch.autocast("cuda") if self.device.type == "cuda" else nullcontext()

    @torch.no_grad()
    def get_text_embeds(self, prompt):
        """Batch the negative embedding before the anomaly embedding for guidance."""
        max_length = self.tokenizer.model_max_length
        positive = self.tokenizer(
            prompt, padding="max_length", max_length=max_length, truncation=True, return_tensors="pt"
        )
        negative = self.tokenizer(
            self.args.negative_prompt, padding="max_length", max_length=max_length, return_tensors="pt"
        )
        text = self.text_encoder(positive.input_ids.to(self.device))[0]
        unconditional = self.text_encoder(negative.input_ids.to(self.device))[0]
        return torch.cat([unconditional, text])

    @torch.no_grad()
    def denoise(self, timestep, latent, text_embeddings, num_steps):
        """Take one DDIM step with classifier-free guidance."""
        self.scheduler.set_timesteps(num_steps)
        with self.autocast():
            model_input = torch.cat([latent] * 2)
            prediction = sample_from_unet(
                self.unet(model_input, timestep, encoder_hidden_states=text_embeddings)
            )
            unconditional, conditional = prediction.chunk(2)
            prediction = unconditional + float(self.guidance_scale) * (conditional - unconditional)
            return self.scheduler.step(prediction, timestep, latent)["prev_sample"]

    @torch.no_grad()
    def blended_diffusion(self, image, mask, prompt, num_steps):
        """Apply Blended Diffusion to one crop in either generation or fusion.

        Generation starts from a normal crop. Fusion takes a crop that
        already contains the anomaly from the previous step.
        """
        array = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
        sample = torch.from_numpy(array.copy()).permute(2, 0, 1).unsqueeze(0).to(self.device)
        crop_latent = self.vae.encode(2 * sample - 1).latent_dist.sample() * 0.18215
        noise = torch.randn(
            (1, self.unet.config.in_channels, self.resolution // 8, self.resolution // 8),
            device=self.device,
        )
        start = torch.tensor([int(self.t_start)], device=self.device)
        latent = self.scheduler.add_noise(crop_latent.clone(), noise, start)

        controller = AttentionStore()
        register_attention_control(self.unet, controller)
        text_embeddings = self.get_text_embeds(prompt)
        self.scheduler.set_timesteps(num_steps)
        timesteps = [step for step in self.scheduler.timesteps if step <= self.t_start]
        if not timesteps:
            raise ValueError("The selected t_start and inference steps produce no denoising steps.")

        # Keep the guided prediction inside the anomaly mask. Outside it, restore
        # the input crop at each noise level using the same noise sample.
        latent_mask = preprocess_mask(mask, self.resolution // 8, self.resolution // 8, self.device)
        with self.autocast():
            for timestep in timesteps:
                denoised_latent = self.denoise(timestep, latent, text_embeddings, num_steps)
                noisy_crop_latent = self.scheduler.add_noise(crop_latent, noise, timestep)
                latent = latent_mask * denoised_latent + (1 - latent_mask) * noisy_crop_latent

        image_tensor = self.vae.decode((1 / 0.18215) * latent).sample
        # The VAE may return both the reconstructed image and decoder features.
        if isinstance(image_tensor, (tuple, list)):
            image_tensor = image_tensor[0]
        image_tensor = (image_tensor / 2 + 0.5).clamp(0, 1)
        pixels = image_tensor[0].detach().cpu().permute(1, 2, 0).numpy()
        return Image.fromarray((pixels * 255).astype(np.uint8))

    generate = blended_diffusion

    def build_generation_manifest(self):
        """Record the checkpoint and sampling settings shared by all generated pairs."""
        args = self.args
        experiment = self.checkpoint_dir / "experiment.json"
        return {
            "version": 1,
            "dataset": args.dataset,
            "product": args.product,
            "mask_manifest": str(self.manifest_path) if self.manifest_path.is_file() else None,
            "checkpoint_dir": str(self.checkpoint_dir),
            "checkpoint_sha256": model_fingerprint(self.checkpoint_dir, ("unet", "text_encoder", "tokenizer")),
            "pretrained_model_name_or_path": str(self.base_model_dir),
            "base_model_sha256": model_fingerprint(self.base_model_dir, ("vae", "scheduler")),
            "image_output_dir": str(self.output_dir),
            "backend_dir": str(Path(__file__).resolve().parents[1] / "diffusers"),
            "pipeline": "Generation-then-Fusion Denoising",
            "checkpoint_experiment": load_json(experiment) if experiment.is_file() else None,
            "mask_generation_settings": self.mask_generation_settings,
            "normal_order_sha256": self.normal_order_sha256,
            "prompt_mapping": self.prompt_mapping,
            "settings": {
                "resolution": args.resolution,
                "alpha": args.alpha,
                "initial_padding": args.initial_padding,
                "guidance_scale": self.guidance_scale,
                "initial_inference_steps": self.initial_inference_steps,
                "refinement_inference_steps": self.refinement_inference_steps,
                "t_start": self.t_start,
                "negative_prompt": args.negative_prompt,
            },
            "records": [],
        }

    def output_paths(self, record):
        directory = self.output_dir / record["anomaly"]
        name = f"{record['id']}.png"
        return directory / "image" / name, directory / "mask" / name

    def build_generation_record(self, record):
        image_path, mask_path = self.output_paths(record)
        result = dict(record)
        result.update(
            input_mask_path=record["mask_path"],
            image_path=str(image_path),
            mask_path=str(mask_path),
            prompt=self.prompt_mapping[record["anomaly"]],
        )
        return result

    def prepare_generation_manifest(self):
        """Group results by model fingerprints, sampling settings and input pairs."""
        manifest = self.build_generation_manifest()
        records_by_key = {}
        self.archive_manifest = False
        if self.generation_manifest.is_file():
            previous = load_json(self.generation_manifest)
            if not isinstance(previous, dict):
                raise ValueError("Existing generation manifest must contain an object.")
            for field in ("dataset", "product"):
                if previous.get(field) != manifest[field]:
                    raise ValueError(f"Existing generation manifest has different {field}.")
            # Start a new manifest when the run metadata changes.
            if any(previous.get(k) != v for k, v in manifest.items() if k != "records"):
                print(
                    f"Model fingerprints or settings changed. Starting a new manifest at {self.generation_manifest}. "
                    "Files outside the selected subset stay in place. Use the manifest to identify the current pairs.",
                    flush=True,
                )
                self.archive_manifest = True
                return manifest, records_by_key
            previous_records = previous.get("records")
            if not isinstance(previous_records, list):
                raise ValueError("Existing generation manifest records must be a list.")
            for record in previous_records:
                if (
                    not isinstance(record, dict)
                    or not isinstance(record.get("anomaly"), str)
                    or not isinstance(record.get("id"), str)
                ):
                    raise ValueError("Existing generation manifest has a malformed sample record.")
                key = (record["anomaly"], record["id"])
                if key in records_by_key:
                    raise ValueError(f"Duplicate sample in existing generation manifest: {key}")
                anomaly = record["anomaly"]
                if (
                    anomaly not in self.prompt_mapping
                    or record.get("prompt") != self.prompt_mapping[anomaly]
                ):
                    raise ValueError(
                        f"Existing generation record has a different anomaly/token mapping: {key}"
                    )
                image_path, mask_path = self.output_paths(record)
                if (
                    record.get("image_path") != str(image_path)
                    or record.get("mask_path") != str(mask_path)
                ):
                    raise ValueError(f"Existing generation record uses different output paths: {key}")
                if image_path.is_file() and mask_path.is_file():
                    records_by_key[key] = record

        # Exclude records whose image or mask metadata has changed.
        for record in self.records:
            key = (record["anomaly"], record["id"])
            previous_record = records_by_key.get(key)
            expected = self.build_generation_record(record)
            if previous_record is not None and any(
                previous_record.get(field) != value for field, value in expected.items()
            ):
                del records_by_key[key]
        manifest["records"] = sorted(
            records_by_key.values(), key=lambda row: (row["anomaly"], row["id"])
        )
        return manifest, records_by_key

    def upsert_generation_record(self, manifest, records_by_key, result):
        if self.archive_manifest:
            preserve_previous(self.generation_manifest)
            self.archive_manifest = False
        records_by_key[(result["anomaly"], result["id"])] = result
        manifest["records"] = sorted(
            records_by_key.values(), key=lambda row: (row["anomaly"], row["id"])
        )
        write_json(self.generation_manifest, manifest)

    def main(self):
        """Run GFD for each normal image and its paired anomaly mask."""
        manifest, records_by_key = self.prepare_generation_manifest()
        self.load_models()
        size = (self.resolution, self.resolution)

        for index, record in enumerate(self.records):
            seed = record["seed"]
            torch.manual_seed(seed)
            if self.device.type == "cuda":
                with torch.cuda.device(self.device):
                    torch.cuda.manual_seed(seed)

            # ----------------------
            # GFD Stage 1. Data Preparation
            # ----------------------
            with Image.open(record["normal_image"]) as source:
                normal = source.convert("RGB").resize(size)
            with Image.open(record["mask_path"]) as source:
                mask = source.convert("L").resize(size, Image.Resampling.NEAREST)
                mask = Image.fromarray((np.asarray(mask) > 0).astype(np.uint8) * 255)
            crops = multi_scale_crop(
                normal, mask, alpha=self.args.alpha, initial_padding=self.args.initial_padding
            )
            if not crops:
                raise ValueError(f"Crop returned no scales for {record['anomaly']}/{record['id']}.")

            # Resize all crops to the model resolution, keeping the boxes in
            # full-image coordinates for projection between adjacent scales.
            resized_crops = [
                {
                    "crop_img": entry["crop_img"].resize(size, Image.Resampling.LANCZOS),
                    "crop_mask": entry["crop_mask"].resize(size, Image.Resampling.NEAREST),
                    "box": tuple(map(int, entry["box"])),
                }
                for entry in crops
            ]
            if resized_crops[-1]["box"] != (0, 0, self.resolution, self.resolution):
                raise ValueError("The final crop scale must cover the full image.")

            # ----------------------
            # GFD Stage 2. Anomaly Generation
            # ----------------------
            # Use the learned prompt for both generation and refinement.
            prompt = self.prompt_mapping[record["anomaly"]]
            for scale_index, current_crop in enumerate(resized_crops):
                num_steps = (
                    self.initial_inference_steps
                    if scale_index == 0
                    else self.refinement_inference_steps
                )
                anomaly_image = self.blended_diffusion(
                    current_crop["crop_img"], current_crop["crop_mask"], prompt, num_steps
                )

                # ----------------------
                # GFD Stage 3. Progressive Anomaly Fusion
                # ----------------------
                # The projected box accounts for shifts near image boundaries.
                # The next iteration fuses the pasted anomaly with its new context.
                if scale_index + 1 < len(resized_crops):
                    next_crop = resized_crops[scale_index + 1]
                    paste_box = relative_box(
                        current_crop["box"], next_crop["box"], size=self.resolution
                    )
                    next_crop["crop_img"] = paste_image(
                        anomaly_image, next_crop["crop_img"], next_crop["crop_mask"], paste_box
                    )

            image_path, mask_path = self.output_paths(record)
            image_path.parent.mkdir(parents=True, exist_ok=True)
            mask_path.parent.mkdir(parents=True, exist_ok=True)
            if (record["anomaly"], record["id"]) not in records_by_key:
                # Archive previous pairs in a sibling directory.
                backup = self.output_dir.with_name(self.output_dir.name + ".previous")
                for path in (image_path, mask_path):
                    preserve_previous(path, backup / path.relative_to(self.output_dir))
            anomaly_image.save(image_path)
            mask.save(mask_path)
            result = self.build_generation_record(record)
            result["boxes"] = [list(current_crop["box"]) for current_crop in resized_crops]
            self.upsert_generation_record(manifest, records_by_key, result)
            print(
                f"[{index + 1}/{len(self.records)}] {record['anomaly']}/{record['id']} "
                f"seed={seed} scales={len(resized_crops)}",
                flush=True,
            )
        return manifest
