"""Error-Suppressed Multi-Scale Training (EMT) for UniScale.

Joint-Scale (JS) loss trains the same anomaly token embeddings across all scales.
Cross-Scale Perception (CSP) loss encourages the anomaly to look consistent
when the same region is reconstructed at two adjacent scales.
"""

import logging
import math
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

import diffusers
from accelerate import Accelerator
from accelerate.logging import get_logger
from accelerate.utils import ProjectConfiguration, set_seed
from diffusers import DDPMScheduler
from diffusers.optimization import get_scheduler
from transformers import AutoTokenizer, PretrainedConfig

from datasets.uniscale_dataset import UniScaleTrainDataset, collate_fn
from models.loss.csp import build_perceptual_model, cross_scale_perception_loss
from models.modules._autoencoder_kl import AutoencoderKL
from models.modules._training_attention import register_training_attention
from models.modules._unet_2d_condition import UNet2DConditionModel
from utils.load_config import preserve_previous, write_json


logger = get_logger(__name__)


def joint_scale_loss(prediction, target, mask):
    """Compute the Joint-Scale (JS) loss on the latent grid.

    Resize each crop mask before selecting positive locations. Average the
    squared noise errors across all selected positions and latent channels.
    Crops with larger masked regions contribute more terms.
    """
    if prediction.shape != target.shape:
        raise ValueError("Denoising prediction and target shapes differ.")
    if mask.ndim != 4 or mask.shape[0] != prediction.shape[0] or mask.shape[1] != 1:
        raise ValueError("Denoising masks must have shape [N, 1, H, W].")
    latent_mask = F.interpolate(
        mask.float(), size=prediction.shape[-2:], mode="bilinear", align_corners=False
    ) > 0
    # A small anomaly can disappear on the latent grid at one scale. The
    # remaining positive locations across the batch still supervise JS.
    if not bool(latent_mask.any()):
        raise ValueError("No positive anomaly pixels in the entire batch at latent resolution.")
    latent_mask = latent_mask.expand_as(prediction)
    return F.mse_loss(prediction.float()[latent_mask], target.float()[latent_mask], reduction="mean")


masked_denoising_loss = joint_scale_loss


def json_value(value):
    """Convert nested paths in the training configuration to JSON strings."""
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(key): json_value(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [json_value(item) for item in value]
    return value


class UniScale:
    """Learn and save the text embeddings for one product's anomaly types."""

    def __init__(self, args):
        self.args = args
        self.output_dir = Path(args.output_dir)
        self.logging_dir = self.output_dir / args.logging_dir

        # ----------------------
        # Dataset and model settings
        # ----------------------
        self.train_batch_size = args.gen_train_batch_size
        self.dataloader_num_workers = args.dataloader_num_workers
        self.pretrained_model_name_or_path = args.pretrained_model_name_or_path
        self.placeholder_tokens = args.placeholder_tokens
        self.prompt_mapping = args.prompt_mapping
        self.initializer_token = args.initializer_token

        # ----------------------
        # Training and checkpoint settings
        # ----------------------
        self.gradient_accumulation_steps = args.gradient_accumulation_steps
        self.max_train_steps = args.gen_train_steps
        self.checkpointing_steps = args.checkpointing_steps
        self.offset_noise = args.offset_noise
        self.csp_weight = args.csp_weight

    def validate_configuration(self):
        """Check the bundled backend, training inputs and anomaly token mapping."""
        args = self.args
        expected_backend = Path(args.project_root).resolve() / "diffusers"
        actual_backend = Path(diffusers.__file__).resolve().parent
        if actual_backend != expected_backend:
            raise RuntimeError(
                f"UniScale requires its bundled diffusers at {expected_backend}. "
                f"Loaded {actual_backend}. "
                "Launch examples/UniScale_main.py from this project."
            )
        if args.resolution != 512:
            raise ValueError("UniScale training requires resolution=512.")
        if args.alpha <= 1 or self.csp_weight <= 0:
            raise ValueError("UniScale training requires alpha > 1 and csp_weight > 0.")
        if min(
            self.max_train_steps,
            self.checkpointing_steps,
            self.train_batch_size,
            self.gradient_accumulation_steps,
        ) < 1:
            raise ValueError(
                "Training steps, checkpoint interval, batch size, and accumulation must be positive."
            )
        if not Path(args.train_manifest).is_file():
            raise FileNotFoundError(f"Training manifest does not exist: {args.train_manifest}")
        tokens = self.placeholder_tokens
        if not tokens or len(set(tokens)) != len(tokens):
            raise ValueError("placeholder_tokens must be a nonempty list of distinct tokens.")
        if set(self.prompt_mapping) != set(args.anomaly_names):
            raise ValueError("Prompt mapping and anomaly names must describe the same classes.")

    def import_model_class_from_model_name_or_path(self, pretrained_model_name_or_path, revision=None):
        """Select the text encoder class recorded in the pretrained model config."""
        config = PretrainedConfig.from_pretrained(
            pretrained_model_name_or_path, subfolder="text_encoder", revision=revision
        )
        model_class = config.architectures[0]
        if model_class == "CLIPTextModel":
            from transformers import CLIPTextModel

            return CLIPTextModel
        if model_class == "RobertaSeriesModelWithTransformation":
            from diffusers.pipelines.alt_diffusion.modeling_roberta_series import (
                RobertaSeriesModelWithTransformation,
            )

            return RobertaSeriesModelWithTransformation
        if model_class == "T5EncoderModel":
            from transformers import T5EncoderModel

            return T5EncoderModel
        raise ValueError(f"{model_class} is not supported.")

    def encode_prompt(self, text_encoder, input_ids, attention_mask, text_encoder_use_attention_mask=False):
        """Encode the anomaly tokens for every crop in the batch."""
        text_input_ids = input_ids.to(text_encoder.device)
        if text_encoder_use_attention_mask:
            attention_mask = attention_mask.to(text_encoder.device)
        else:
            attention_mask = None
        return text_encoder(text_input_ids, attention_mask=attention_mask)[0]

    def initialize_embeddings(self, tokenizer, text_encoder):
        """Initialize each anomaly token from the same word for textual inversion."""
        initializer_ids = tokenizer.encode(self.initializer_token, add_special_tokens=False)
        if len(initializer_ids) != 1:
            raise ValueError("initializer_token must encode to exactly one token.")
        count = tokenizer.add_tokens(self.placeholder_tokens)
        if count != len(self.placeholder_tokens):
            raise ValueError("The base tokenizer already contains one or more placeholder tokens.")
        text_encoder.resize_token_embeddings(len(tokenizer))
        token_ids = tokenizer.convert_tokens_to_ids(self.placeholder_tokens)
        with torch.no_grad():
            embeddings = text_encoder.get_input_embeddings().weight
            initializer = embeddings[initializer_ids[0]].clone()
            for token_id in token_ids:
                embeddings[token_id] = initializer
        # Train the full input embedding table while keeping the transformer frozen.
        text_encoder.requires_grad_(False)
        text_encoder.get_input_embeddings().requires_grad_(True)

    def create_optimizer(self, text_encoder):
        """Set up AdamW for the text encoder's trainable token embeddings."""
        args = self.args
        if args.use_8bit_adam:
            try:
                import bitsandbytes as bnb
            except ImportError as error:
                raise ImportError("use_8bit_adam requires bitsandbytes.") from error
            optimizer_class = bnb.optim.AdamW8bit
        else:
            optimizer_class = torch.optim.AdamW
        return optimizer_class(
            text_encoder.parameters(),
            lr=args.encoder_learning_rate,
            betas=(args.adam_beta1, args.adam_beta2),
            weight_decay=args.adam_weight_decay,
            eps=args.adam_epsilon,
        )

    def save_checkpoint(self, accelerator, tokenizer, global_step):
        """Save model state, tokenizer and the prompt mapping used at inference."""
        save_path = self.output_dir / f"generation-checkpoint-{global_step}"
        if save_path.exists():
            preserve_previous(save_path)
        accelerator.save_state(str(save_path))
        tokenizer.save_pretrained(str(save_path / "tokenizer"))
        write_json(save_path / "prompt_mapping.json", self.prompt_mapping)
        metadata = json_value(vars(self.args))
        metadata["saved_global_step"] = global_step
        metadata["embedding_update_scope"] = "entire_token_embedding_table"
        metadata["js_reduction"] = "mean_over_positive_mask_elements"
        metadata["csp_alignment"] = "mask_based_recrop_with_per_scale_masks"
        write_json(save_path / "experiment.json", metadata)
        logger.info("Saved training checkpoint to %s", save_path)

    def main(self):
        """Train anomaly embeddings with the joint-scale and cross-scale losses."""
        self.validate_configuration()
        args = self.args

        # ----------------------
        # Accelerator and logging
        # ----------------------
        logging.basicConfig(
            level=logging.INFO, format="%(asctime)s - %(levelname)s - %(name)s - %(message)s"
        )
        project_configuration = ProjectConfiguration(
            project_dir=str(self.output_dir), logging_dir=str(self.logging_dir)
        )
        accelerator = Accelerator(
            gradient_accumulation_steps=self.gradient_accumulation_steps,
            mixed_precision=args.mixed_precision,
            log_with=None if args.report_to in (None, "none") else args.report_to,
            project_config=project_configuration,
        )
        if args.seed is not None:
            set_seed(args.seed)
        if accelerator.is_main_process:
            self.output_dir.mkdir(parents=True, exist_ok=True)
        logger.info("%s", accelerator.state, main_process_only=False)

        # ----------------------
        # Stable Diffusion and anomaly token embeddings
        # ----------------------
        model_path = self.pretrained_model_name_or_path
        tokenizer = AutoTokenizer.from_pretrained(model_path, subfolder="tokenizer", use_fast=False)
        text_encoder_class = self.import_model_class_from_model_name_or_path(model_path)
        scheduler = DDPMScheduler.from_pretrained(model_path, subfolder="scheduler")
        if scheduler.config.prediction_type != "epsilon":
            raise ValueError("UniScale training requires SD 1.4 epsilon prediction.")
        text_encoder = text_encoder_class.from_pretrained(model_path, subfolder="text_encoder")
        unet = UNet2DConditionModel.from_pretrained(model_path, subfolder="unet")
        vae = AutoencoderKL.from_pretrained(model_path, subfolder="vae")

        # Both losses update the text embeddings through the frozen U-Net.
        self.initialize_embeddings(tokenizer, text_encoder)
        unet.requires_grad_(False).eval()
        vae.requires_grad_(False).eval()
        unet.to(accelerator.device, dtype=torch.float32)
        vae.to(accelerator.device, dtype=torch.float32)

        # ----------------------
        # Optimizer and data loader
        # ----------------------
        optimizer = self.create_optimizer(text_encoder)
        learning_rate_scheduler = get_scheduler(
            args.lr_scheduler,
            optimizer=optimizer,
            num_warmup_steps=args.lr_warmup_steps * accelerator.num_processes,
            num_training_steps=self.max_train_steps * accelerator.num_processes,
            num_cycles=args.lr_num_cycles,
            power=args.lr_power,
        )
        # Multi-Scale Cropping for EMT
        # UniScaleTrainDataset.__getitem__ calls training_crops in datasets/crop.py
        # to crop the image and mask together, from the anomaly to the full image.
        dataset = UniScaleTrainDataset(args, tokenizer)
        if not len(dataset):
            raise ValueError("The training manifest contains no usable image/mask pairs.")
        if dataset.prompt_mapping != self.prompt_mapping:
            raise ValueError("Dataset prompt mapping differs from the checkpoint mapping.")
        # The batch size counts original images. collate_fn stacks their crops
        # in scale order for JS and keeps each image's scale count for CSP.
        loader = DataLoader(
            dataset,
            batch_size=self.train_batch_size,
            shuffle=True,
            collate_fn=collate_fn,
            num_workers=self.dataloader_num_workers,
        )

        def save_model_hook(models, weights, output_dir):
            """Save the U-Net and text encoder in the format expected by UniScaleInfer."""
            for model in models:
                raw_model = accelerator.unwrap_model(model)
                if isinstance(raw_model, type(accelerator.unwrap_model(unet))):
                    raw_model.save_pretrained(str(Path(output_dir) / "unet"))
                elif isinstance(raw_model, type(accelerator.unwrap_model(text_encoder))):
                    raw_model.save_pretrained(str(Path(output_dir) / "text_encoder"))
                else:
                    raise TypeError(f"Unexpected model in training checkpoint: {type(raw_model)}")
                weights.pop()

        accelerator.register_save_state_pre_hook(save_model_hook)
        unet, text_encoder, optimizer, loader, learning_rate_scheduler = accelerator.prepare(
            unet, text_encoder, optimizer, loader, learning_rate_scheduler
        )
        register_training_attention(accelerator.unwrap_model(unet))
        perceptual_model = build_perceptual_model(
            accelerator.device, args.lpips_model_path, args.lpips_backbone_path
        )
        if args.report_to not in (None, "none"):
            tracker_config = {
                key: value for key, value in vars(args).items()
                if isinstance(value, (str, int, float, bool))
            }
            accelerator.init_trackers("uniscale", config=tracker_config)

        # ----------------------
        # Error-Suppressed Multi-Scale Training (EMT)
        # ----------------------
        updates_per_epoch = math.ceil(len(loader) / self.gradient_accumulation_steps)
        epochs = math.ceil(self.max_train_steps / updates_per_epoch)
        global_step = 0
        progress = tqdm(
            total=self.max_train_steps, disable=not accelerator.is_local_main_process, desc="Training"
        )
        logger.info(
            "Training %s/%s with %d images, batch size %d and %d updates.",
            args.dataset, args.product, len(dataset), self.train_batch_size, self.max_train_steps,
        )

        def decode_image(latent):
            """Decode a predicted clean latent while retaining the CSP gradient."""
            decoded = vae.decode(latent).sample
            # VAE decoding returns (image, intermediate_features).
            return decoded[0] if isinstance(decoded, (tuple, list)) else decoded

        for _ in range(epochs):
            text_encoder.train()
            for batch in loader:
                with accelerator.accumulate(text_encoder):
                    # 1. Encode each image's crops in the order used by CSP.
                    crop_images = batch["pixel_values"].to(accelerator.device, dtype=torch.float32)
                    crop_masks = batch["mask"].to(accelerator.device, dtype=torch.float32)
                    with torch.no_grad():
                        clean_latents = (
                            vae.encode(crop_images).latent_dist.sample() * vae.config.scaling_factor
                        )

                    # 2. Sample noise and a diffusion timestep independently for each crop.
                    noise = torch.randn_like(clean_latents)
                    if self.offset_noise:
                        noise = noise + 0.1 * torch.randn(
                            clean_latents.shape[0], clean_latents.shape[1], 1, 1,
                            device=clean_latents.device, dtype=clean_latents.dtype,
                        )
                    timesteps = torch.randint(
                        0, scheduler.config.num_train_timesteps,
                        (clean_latents.shape[0],), device=clean_latents.device,
                    ).long()
                    noisy_latents = scheduler.add_noise(clean_latents, noise, timesteps)

                    # 3. Condition every scale on the same anomaly token embeddings e.
                    prompt_embeddings = self.encode_prompt(
                        text_encoder, batch["input_ids"], batch["attention_mask"],
                        text_encoder_use_attention_mask=False,
                    )
                    predicted_noise, _, _, _ = unet(
                        noisy_latents, timesteps, prompt_embeddings, class_labels=None
                    )

                    # 4. Joint-Scale (JS) loss supervises noise prediction inside each anomaly.
                    js_loss = joint_scale_loss(predicted_noise, noise, crop_masks)

                    # 5. Reuse the noise prediction to estimate z_{i,0} for every crop.
                    predicted_clean_latents = scheduler.step(
                        predicted_noise, timesteps, noisy_latents
                    )["pred_original_sample"]
                    decode_latents = (1 / 0.18215) * predicted_clean_latents
                    # Checkpoint each VAE decode to save memory during backpropagation.
                    reconstructions = []
                    for index in range(predicted_clean_latents.shape[0]):
                        decoded_crop = checkpoint(
                            decode_image,
                            decode_latents[index:index + 1],
                            use_reentrant=False,
                        )
                        reconstructions.append((decoded_crop / 2 + 0.5).clamp(0, 1))

                    # 6. Cross-Scale Perception (CSP) uses batch["length"] to pair
                    # adjacent scales from the same image. The crop widths in
                    # batch["box"] determine the alignment size for each pair.
                    reconstructed_crops = torch.cat(reconstructions, dim=0)
                    csp_loss = cross_scale_perception_loss(
                        reconstructed_crops, crop_masks, batch["box"], batch["length"], perceptual_model,
                        alpha=args.alpha,
                    )

                    # 7. JS averages errors over all masked latent elements in the batch.
                    # The coefficient lambda (csp_weight) multiplies the sum of CSP
                    # distances over adjacent scales of each image.
                    loss = js_loss + self.csp_weight * csp_loss
                    if not bool(torch.isfinite(loss)):
                        raise FloatingPointError("UniScale JS+CSP loss is not finite.")
                    accelerator.backward(loss)
                    optimizer.step()
                    learning_rate_scheduler.step()
                    optimizer.zero_grad(set_to_none=False)

                if accelerator.sync_gradients:
                    global_step += 1
                    progress.update(1)
                    metrics = {
                        "loss": loss.detach().item(),
                        "js_loss": js_loss.detach().item(),
                        "csp_loss": csp_loss.detach().item(),
                        "learning_rate": learning_rate_scheduler.get_last_lr()[0],
                    }
                    progress.set_postfix(**metrics)
                    accelerator.log(metrics, step=global_step)
                    if global_step % self.checkpointing_steps == 0:
                        accelerator.wait_for_everyone()
                        if accelerator.is_main_process:
                            self.save_checkpoint(accelerator, tokenizer, global_step)
                        accelerator.wait_for_everyone()
                if global_step >= self.max_train_steps:
                    break
            if global_step >= self.max_train_steps:
                break

        progress.close()
        accelerator.wait_for_everyone()
        accelerator.end_training()
