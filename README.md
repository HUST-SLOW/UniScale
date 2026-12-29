# ✨UniScale✨

**This is an official PyTorch implementation for "UniScale: Arbitrary-Scale Industrial Anomaly Generation" (ECCV 2026).**

Authors:
[Shilei Zeng](https://github.com/ShileiZeng)<sup>\*</sup> | Linxin Guan<sup>\*</sup> | [Xurui Li](https://github.com/xrli-U) | Yaohan Tang | [Yu Zhou](https://github.com/zhouyu-hust)

Institution: School of Electronic Information and Communications, Huazhong University of Science and Technology

### 🧐 [Springer](https://link.springer.com/chapter/10.1007/978-3-032-37092-1_4) | [arXiv](https://arxiv.org/abs/2608.07864)

<a name="all_catalogue"></a>

## 📖 Catalogue

* <a href='#abstract'>1. Abstract</a>
* <a href='#environment-setup'>2. Environment setup</a>
* <a href='#data-and-pretrained-models'>3. Data and pretrained models</a>
  * <a href='#data-datasets'>Datasets</a>
  * <a href='#data-models'>Pretrained models</a>
* <a href='#run-uniscale'>4. Run UniScale</a>
  * <a href='#sh_train_generation'>Train the generation model</a>
  * <a href='#sh_generate_masks'>Generate anomaly masks</a>
  * <a href='#sh_infer'>Inference</a>
* <a href='#downstream-segmentation-tasks'>5. Downstream segmentation tasks</a>
* <a href='#results-of-anomaly-image-generation'>6. Results of anomaly image generation</a>
* <a href='#results-of-downstream-anomaly-detection-and-segmentation'>7. Results of downstream anomaly detection and segmentation</a>
* <a href='#citation'>8. Citation</a>
* <a href='#acknowledgements'>9. Acknowledgements</a>
* <a href='#license'>10. License</a>

<a name="abstract"></a>

## 👇 Abstract <a href='#all_catalogue'>[Back to Catalogue]</a>

Industrial anomaly inspection faces a major challenge due to the lack of real-world anomaly samples. While generative models are used to create anomaly data, existing methods still struggle when handling small-scale anomalies. This failure occurs because extreme downsampling in diffusion models causes the information of small anomalies to be lost in the latent space. To address this, we introduce UniScale, a unified training and inference framework for high-fidelity industrial anomaly generation across arbitrary scales. During training, we introduce an Error-Suppressed Multi-Scale Training (EMT) strategy, which enables the model to learn the rich location-aware textures of anomalies, while suppressing upsampling-induced interpolation errors in texture acquisition, ensuring the model is capable of learning small-scale anomalies, while remaining effective for regular scale anomalies. For inference, we propose Generation-then-Fusion Denoising. It decouples anomaly generation from background integration, preventing small anomalies from being overwhelmed. Extensive experiments demonstrate that our method outperforms state-of-the-art competitors in both anomaly generation quality and downstream detection performance. It achieves a relative IS(a) improvement of 45.86% (from 1.81 to 2.64) on VisA and 37.70% (from 1.22 to 1.68) on MVTec AD 2, while also improving pixel-level IoU by 4.22 percentage points on VisA and pixel-level AUROC by 6.55 percentage points on MVTec AD 2. 

![Error-Suppressed Multi-Scale Training](assets/pipeline_train.png)

![Generation-then-Fusion Denoising](assets/pipeline_infer.png)

<a name="environment-setup"></a>

## 🎯 Environment setup <a href='#all_catalogue'>[Back to Catalogue]</a>

### Environment

- Linux with an NVIDIA GPU
- Python 3.9
- CUDA 11.8
- PyTorch 2.2.1

Clone the repository and enter the project directory.

```bash
git clone https://github.com/HUST-SLOW/UniScale.git
cd UniScale
```

Create and activate the Conda environment.

```bash
conda create --name uniscale python=3.9
conda activate uniscale
```

Install PyTorch for CUDA 11.8 and the remaining dependencies.

```bash
pip install torch==2.2.1 torchvision==0.17.1 --index-url https://download.pytorch.org/whl/cu118
pip install -r requirements.txt
```

For other CUDA builds, see the [PyTorch installation instructions](https://pytorch.org/get-started/previous-versions/#v221).

UniScale loads the modified [Diffusers](diffusers/) package included in this repository. The training script uses the [provided Accelerate configuration](configs/accelerate_config.yaml) by default.

<a name="data-and-pretrained-models"></a>

## 👇 Data and pretrained models <a href='#all_catalogue'>[Back to Catalogue]</a>

<a name="data-datasets"></a>

### Datasets

Organize images and masks by product and anomaly type under `data/`. The [VisA split provided by SeaS](https://huggingface.co/datasets/HUST-SLOW/SeaS/tree/main/VisA_type) follows this organization:

```text
data/visa/
├── capsules/
│   ├── train/good/
│   ├── test/
│   │   ├── bubble/
│   │   └── combined/
│   └── ground_truth/
│       ├── bubble/
│       └── combined/
├── candle/
└── ...
```

By default, training uses the first one-third of the images in each anomaly type, sorted by numeric filename order. Each training image needs a binary mask named `<image_stem>_mask.png` or `<image_stem>.png`.

<a name="data-models"></a>

### Pretrained models

**[Stable Diffusion v1.4](https://huggingface.co/CompVis/stable-diffusion-v1-4)**

Run the following command from the repository root to download the model in Diffusers format.

```bash
huggingface-cli download CompVis/stable-diffusion-v1-4 --local-dir model_hub/stable-diffusion-v1-4
```

**[U²-Net](https://github.com/xuebinqin/U-2-Net)**

Download the full [u2net.pth](https://drive.google.com/file/d/1ao1ovG1Qtx4b7EoskHXmi2E9rp5CHLcZ/view?usp=sharing) checkpoint for foreground extraction and save it as `model_hub/u2net/u2net.pth`.

Organize both models under `model_hub/` as shown below.

```text
model_hub/
├── stable-diffusion-v1-4/
│   ├── feature_extractor/
│   ├── safety_checker/
│   ├── scheduler/
│   ├── text_encoder/
│   ├── tokenizer/
│   ├── unet/
│   ├── vae/
│   └── model_index.json
└── u2net/
    └── u2net.pth
```

The CSP loss also uses AlexNet and LPIPS weights. LPIPS calibration weights are included in the `lpips` package; AlexNet weights are loaded from the torchvision cache or downloaded automatically. For offline training, set `LPIPS_BACKBONE_PATH` to the local AlexNet weights.

<a name="run-uniscale"></a>

## 💎 Run UniScale <a href='#all_catalogue'>[Back to Catalogue]</a>

Run the three stages below in order. Each script processes the 12 products in its `products` list sequentially on the selected GPU. To run a subset, keep the same products in all three lists. To run a single product, set `PRODUCT` once before running the commands, for example `export PRODUCT=capsules`.

<a name="sh_train_generation"></a>

### Train the generation model

```bash
bash scripts/train_generation.sh
```

Training learns one model per product across all its anomaly types. `train_generation.sh` maps the environment variables in parentheses to the Python arguments below. Explicit settings override the YAML defaults.

- `--config` (`EXPERIMENT_CONFIG`) — Training configuration (default [configs/uniscale.yaml](configs/uniscale.yaml), `training` section).
- `--dataset` (`DATASET`) — Product and anomaly catalog (default `visa`).
- `--data_root` (`DATA_ROOT`) — Anomaly images and ground-truth masks (default `data/visa`).
- `--output_root` (`OUTPUT_ROOT`) — Output directory (default `outputs`).
- `--pretrained_model_name_or_path` (`MODEL_ROOT`) — Pretrained Stable Diffusion directory.
- `--gen_train_steps` (`TRAIN_STEPS`) — Number of optimizer updates, overriding the default schedule.
- `--checkpointing_steps` (`CHECKPOINT_STEPS`) — Number of updates between checkpoints.
- `--lpips_backbone_path` (`LPIPS_BACKBONE_PATH`) — Local AlexNet weights for CSP (optional).
- `--lpips_model_path` (`LPIPS_MODEL_PATH`) — Local LPIPS calibration weights for CSP (optional).
- `--seed` (`TRAIN_SEED`) — Training seed (unset by default).

**Runtime** defaults to GPU `0` (`CUDA_VISIBLE_DEVICES`) and `python` (`PYTHON_BIN`). Set `ACCELERATE_CONFIG` and `MAIN_PROCESS_PORT` to change the Accelerate configuration and port.

**Checkpoints** are saved in `<OUTPUT_ROOT>/checkpoints/<dataset>/<product>/generation-checkpoint-<step>/`. Each run starts from the base model. An existing checkpoint at the same step is renamed with a `.previous` suffix.

**Logs** are saved by default in `<OUTPUT_ROOT>/logs/train_generation/<dataset>/` (`LOG_DIR`).

Append `--dry-run` to preview the schedule or `--validate-inputs` to check training inputs.

<a name="sh_generate_masks"></a>

### Generate anomaly masks

```bash
bash scripts/generate_masks.sh
```

U²-Net extracts the foreground from normal images. UniScale samples Perlin masks within the foreground using area bounds estimated from the training masks. `generate_masks.sh` maps the environment variables in parentheses to the Python arguments below.

- `--config` (`EXPERIMENT_CONFIG`) — Mask configuration (default [configs/uniscale.yaml](configs/uniscale.yaml), `mask_generation` section).
- `--dataset` (`DATASET`) — Product and anomaly catalog (default `visa`).
- `--data_root` (`DATA_ROOT`) — Dataset directory with `train/good/` and `ground_truth/` under each product (default `data/visa`).
- `--normal_root` (`NORMAL_ROOT`) — Separate directory containing `<product>/good/` (optional).
- `--output_root` (`OUTPUT_ROOT`) — Same output directory as training (default `outputs`).
- `--u2net_path` (`U2NET_PATH`) — Foreground model weights (default `model_hub/u2net/u2net.pth`).
- `--num_images` (`NUM_IMAGES`) — Masks per anomaly type (default `1000`).
- `--anomaly` (`ANOMALY`) — One anomaly type for a single product (default all types).
- `--seed` (`SEED`) — Seed for mask shape and placement.

**Runtime** defaults to GPU `0` (`CUDA_VISIBLE_DEVICES`) and `python` (`PYTHON_BIN`).

**Masks** are saved in `<OUTPUT_ROOT>/masks/<dataset>/<product>/`. Each mask is paired with its normal image in `<OUTPUT_ROOT>/manifests/<dataset>/<product>/masks.json`.

**Logs** are saved by default in `<OUTPUT_ROOT>/logs/generate_masks/<dataset>/` (`LOG_DIR`).

Append `--dry-run` to preview the mask settings or `--validate-inputs` to check the data and U²-Net weights.

<a name="sh_infer"></a>

### Inference

```bash
bash scripts/infer.sh
```

Inference uses the checkpoint and mask manifest for each product. `infer.sh` maps the environment variables in parentheses to the Python arguments below.

- `--config` (`EXPERIMENT_CONFIG`) — Inference configuration (default [configs/uniscale.yaml](configs/uniscale.yaml), `inference` section).
- `--dataset` (`DATASET`) — Product and anomaly catalog (default `visa`).
- `--data_root` (`DATA_ROOT`) — Dataset directory (default `data/visa`).
- `--normal_root` (`NORMAL_ROOT`) — Separate normal image directory (optional).
- `--output_root` (`OUTPUT_ROOT`) — Root directory for checkpoints, mask manifests and results (default `outputs`).
- `--pretrained_model_name_or_path` (`MODEL_ROOT`) — Stable Diffusion directory for the VAE and scheduler.
- `--checkpoint_dir` (`CHECKPOINT_DIR`) — Specific checkpoint for a single product (optional).
- `--mask_manifest` (`MASK_MANIFEST`) — Path to a single product's `masks.json` (optional).
- `--mask_output_dir` (`MASK_OUTPUT_DIR`) — Directory containing the masks listed in the manifest (optional).
- `--guidance_scale` (`GUIDANCE_SCALE`) — Classifier-free guidance strength (default `7.5`).
- `--num_images` (`NUM_IMAGES`) — Image-mask pairs per anomaly type.
- `--anomaly` (`ANOMALY`) — One anomaly type for a single product (default all types).

**Runtime** defaults to GPU `0` (`CUDA_VISIBLE_DEVICES`) and `python` (`PYTHON_BIN`).

Inference uses `TRAIN_STEPS` and `CHECKPOINT_STEPS` to locate the last scheduled checkpoint. The numeric mask ID sets the diffusion seed.

**Image-mask pairs** are saved in `image/` and `mask/` under `<OUTPUT_ROOT>/images/<dataset>/<product>/<anomaly>/`. The manifest `generated.json` lists the pairs, model fingerprints and sampling settings for the current run.

**Logs** are saved by default in `<OUTPUT_ROOT>/logs/infer/<dataset>/` (`LOG_DIR`).

Append `--dry-run` to preview the sampling settings or `--validate-inputs` to check the checkpoint and mask manifest.

<a name="downstream-segmentation-tasks"></a>

## 🧐 Downstream segmentation tasks <a href='#all_catalogue'>[Back to Catalogue]</a>

We use BiSeNet V2 to evaluate how well generated anomalies support downstream detection and segmentation. For each dataset, we train a single model across all product categories using 1,000 generated image-mask pairs per anomaly type and all normal training images. We evaluate the model on held-out real images. A BiSeNet V2 implementation is available in [MMSegmentation](https://github.com/open-mmlab/mmsegmentation). The generated image-mask pairs and model checkpoints are available [here](https://huggingface.co/datasets/HUST-SLOW/Uniscale).

<a name="results-of-anomaly-image-generation"></a>

## 🎖️ Results of anomaly image generation <a href='#all_catalogue'>[Back to Catalogue]</a>

We compare UniScale with five anomaly generation methods on VisA and MVTec AD 2. Compared with SeaS, UniScale increases IS(a) from 1.81 to 2.64 on VisA and from 1.22 to 1.68 on MVTec AD 2.

<table>
  <thead>
    <tr><th rowspan="2">Method</th><th colspan="4">VisA</th><th colspan="4">MVTec AD 2</th></tr>
    <tr><th>IS</th><th>IC-LPIPS</th><th>IS(a)</th><th>IC-LPIPS(a)</th><th>IS</th><th>IC-LPIPS</th><th>IS(a)</th><th>IC-LPIPS(a)</th></tr>
  </thead>
  <tbody>
    <tr><th scope="row">Crop&amp;Paste</th><td>1.24</td><td>0.22</td><td>—</td><td>—</td><td>1.37</td><td>0.26</td><td>—</td><td>—</td></tr>
    <tr><th scope="row">DFMGAN</th><td>1.25</td><td>0.25</td><td>1.38</td><td>0.05</td><td>1.39</td><td>0.29</td><td>1.04</td><td>0.05</td></tr>
    <tr><th scope="row">AnomalyDiffusion</th><td>1.26</td><td>0.25</td><td>1.33</td><td>0.04</td><td>1.40</td><td>0.31</td><td>1.02</td><td>0.04</td></tr>
    <tr><th scope="row">DualAnoDiff</th><td>1.26</td><td>0.25</td><td>1.80</td><td>0.06</td><td>1.46</td><td>0.31</td><td>1.19</td><td>0.05</td></tr>
    <tr><th scope="row">SeaS</th><td>1.27</td><td><strong>0.26</strong></td><td>1.81</td><td>0.06</td><td>1.42</td><td>0.32</td><td>1.22</td><td>0.05</td></tr>
    <tr><th scope="row">UniScale</th><td><strong>1.34</strong></td><td><strong>0.26</strong></td><td><strong>2.64</strong></td><td><strong>0.09</strong></td><td><strong>1.60</strong></td><td><strong>0.33</strong></td><td><strong>1.68</strong></td><td><strong>0.06</strong></td></tr>
  </tbody>
</table>

![Generated anomaly images compared with real samples and baseline methods on VisA and MVTec AD 2](assets/generation_results.png)

<a name="results-of-downstream-anomaly-detection-and-segmentation"></a>

## 🎖️ Results of downstream anomaly detection and segmentation <a href='#all_catalogue'>[Back to Catalogue]</a>

The table reports image-level (I) detection and pixel-level (P) segmentation results in percent. F1-max is the best F1 score across thresholds. Higher values are better in all columns.

| Dataset | Generator | I-AUROC | I-AP | I-F1-max | P-AUROC | P-AP | P-F1-max | IoU |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| VisA | DFMGAN | 63.07 | 62.63 | 66.48 | 75.91 | 9.17 | 15.00 | 9.66 |
|  | AnomalyDiffusion | 76.11 | 77.74 | 73.13 | 89.29 | 34.16 | 37.93 | 15.93 |
|  | DualAnoDiff | 78.06 | 77.92 | 74.76 | 92.06 | 27.12 | 31.94 | 21.48 |
|  | SeaS | 85.61 | 86.64 | 80.49 | 96.03 | 42.80 | 45.41 | 25.93 |
|  | UniScale | **88.15** | **88.54** | **82.01** | **97.28** | **42.91** | **47.03** | **30.15** |
| MVTec AD 2 | DFMGAN | 58.01 | 61.22 | 68.91 | 56.31 | 10.12 | 11.53 | 8.22 |
|  | AnomalyDiffusion | 61.11 | 63.65 | 71.15 | 59.36 | 13.20 | 15.33 | 9.59 |
|  | DualAnoDiff | 63.51 | 69.71 | 74.79 | 64.51 | 14.62 | 16.11 | 11.38 |
|  | SeaS | 64.22 | 70.10 | 75.65 | 71.12 | 16.54 | 18.14 | 12.37 |
|  | UniScale | **66.26** | **72.33** | **76.81** | **77.67** | **20.34** | **24.48** | **16.06** |

![Qualitative comparison of segmentation predictions with ground-truth anomaly masks](assets/segmentation_results.png)

<a name="citation"></a>

## Citation <a href='#all_catalogue'>[Back to Catalogue]</a>

If you find UniScale useful in your research, please cite our paper.

```bibtex
@inproceedings{zeng2026uniscale,
  title={UniScale: Arbitrary-Scale Industrial Anomaly Generation},
  author={Zeng, Shilei and Guan, Linxin and Li, Xurui and Tang, Yaohan and Zhou, Yu},
  booktitle={European Conference on Computer Vision},
  pages={58--75},
  year={2026},
  organization={Springer}
}
```

<a name="acknowledgements"></a>

## Acknowledgements <a href='#all_catalogue'>[Back to Catalogue]</a>

We thank [SeaS](https://github.com/HUST-SLOW/SeaS), [Stable Diffusion](https://github.com/CompVis/stable-diffusion), [Diffusers](https://github.com/huggingface/diffusers), and [U²-Net](https://github.com/xuebinqin/U-2-Net) for their code and pretrained models.

<a name="license"></a>

## License <a href='#all_catalogue'>[Back to Catalogue]</a>

UniScale is released under the **MIT License**, and is fully open for academic research and also allow free commercial usage. To apply for a commercial license, please contact yuzhou@hust.edu.cn.
