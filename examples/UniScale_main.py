import argparse
import os
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utils.load_config import load_yaml, prepare_stage, resolve_experiment, stage_defaults

def get_args(argv=None):
    parser = argparse.ArgumentParser(description='UniScale')
    parser.add_argument('--config', type=str, default='./configs/uniscale.yaml', help='config file path')
    # ----------------------
    # dataset setting
    # ----------------------
    parser.add_argument('--instance_data_dir', type=str, default=None, help="Directory of anomaly images grouped by anomaly type.")
    parser.add_argument('--mask_dir', type=str, default=None, help="Directory of ground-truth masks paired with the anomaly images.")
    parser.add_argument('--normal_data_dir', type=str, default=None, help="Directory of normal images for the mask generation stage.")
    parser.add_argument('--resolution', type=int, default=None, help="Spatial resolution of the image and mask grids (512).")
    parser.add_argument('--rotation', action=argparse.BooleanOptionalAction, default=None, help="Apply the same random rotation and flip to each image and its mask.")
    parser.add_argument('--center_crop', action=argparse.BooleanOptionalAction, default=None, help="Use a center crop instead of a random crop after resizing the shorter side.")
    parser.add_argument('--dataloader_num_workers', type=int, default=None, help="Number of data loading workers. Use 0 for the main process.")
    parser.add_argument('--gen_train_batch_size', type=int, default=None, help="Number of source images per device in each training batch.")
    parser.add_argument('--train_fraction', type=float, default=None, help="Fraction of paired samples selected from each anomaly type.")
    parser.add_argument('--dataset', type=str, default=None, help="Dataset name used to select the product catalog.")
    parser.add_argument('--product', type=str, default='capsules', help="Product to train.")
    parser.add_argument('--anomaly', action='append', dest='selected_anomalies', help="If specified, list all anomaly types in catalog order for joint training.")
    parser.add_argument('--data_root', '--data-root', type=str, default=None, help="Dataset root containing the product folders.")
    parser.add_argument('--normal_root', '--normal-root', type=str, default=None, help="Root of the normal-image folders in the shared dataset layout.")
    # ----------------------
    # models setting
    # ----------------------
    parser.add_argument('--pretrained_model_name_or_path', '--model-root', type=str, default=None, help="Directory of the pretrained Stable Diffusion model.")
    parser.add_argument('--anomaly_token_num', '--tokens_per_anomaly', type=int, dest='tokens_per_anomaly', default=None, help="Number of learned tokens assigned to each anomaly type.")
    parser.add_argument('--initializer_token', type=str, default=None, help="Token used to initialize the anomaly embeddings.")
    parser.add_argument('--lpips_backbone_path', '--lpips-backbone-path', type=str, default=None, help="Optional AlexNet weights for Cross-Scale Perception.")
    parser.add_argument('--lpips_model_path', '--lpips-model-path', type=str, default=None, help="Optional LPIPS calibration weights for Cross-Scale Perception.")
    parser.add_argument('--csp_weight', type=float, default=None, help="Weight of the Cross-Scale Perception loss.")
    # ----------------------
    # optimizer hyperparameters
    # ----------------------
    parser.add_argument('--encoder_learning_rate', type=float, default=None, help="Learning rate for the anomaly token embeddings.")
    parser.add_argument('--lr_scheduler', type=str, default=None, help="Learning rate schedule.")
    parser.add_argument('--lr_warmup_steps', type=int, default=None, help="Number of warmup steps.")
    parser.add_argument('--gradient_accumulation_steps', type=int, default=None, help="Number of batches accumulated per optimizer update.")
    parser.add_argument('--adam_beta1', type=float, default=None, help="AdamW decay rate for the first moment.")
    parser.add_argument('--adam_beta2', type=float, default=None, help="AdamW decay rate for the second moment.")
    parser.add_argument('--adam_weight_decay', type=float, default=None, help="AdamW weight decay.")
    parser.add_argument('--adam_epsilon', type=float, default=None, help="Epsilon used by AdamW.")
    parser.add_argument('--lr_num_cycles', type=int, default=None, help="Number of cycles for a scheduler with restarts.")
    parser.add_argument('--lr_power', type=float, default=None, help="Exponent of the polynomial learning rate schedule.")
    parser.add_argument('--use_8bit_adam', action=argparse.BooleanOptionalAction, default=None, help="Use the 8-bit AdamW optimizer from bitsandbytes.")
    # ----------------------
    # steps & checkpointing
    # ----------------------
    parser.add_argument('--gen_train_steps', '--gen-train-steps', type=int, default=None, help="Total number of optimizer updates for this product.")
    parser.add_argument('--checkpointing_steps', '--checkpointing-steps', type=int, default=None, help="Number of optimizer updates between saved checkpoints.")
    parser.add_argument('--steps_per_anomaly', type=int, default=None, help="Number of optimizer updates allocated to each anomaly type.")
    parser.add_argument('--extra_train_steps', type=int, default=None, help="Additional updates after the product training schedule.")
    # ----------------------
    # training setting
    # ----------------------
    parser.add_argument('--output_dir', type=str, default=None, help="Directory for the selected product's training checkpoints.")
    parser.add_argument('--output_root', '--output-root', type=str, default=None, help="Root directory for checkpoints, masks, generated images and manifests.")
    parser.add_argument('--offset_noise', action=argparse.BooleanOptionalAction, default=None, help="Add a channel-wise noise offset during training.")
    parser.add_argument('--mixed_precision', type=str, choices=('no', 'fp16', 'bf16'), default=None, help="Mixed precision mode used by Accelerate.")
    parser.add_argument('--logging_dir', type=str, default=None, help="Log directory relative to the training output directory.")
    parser.add_argument('--report_to', type=str, default=None, help="Training log backend. Use none to disable logging.")
    parser.add_argument('--alpha', type=float, default=None, help="Scale factor for successive crops.")
    parser.add_argument('--initial_padding', type=float, default=None, help="Padding applied when constructing the first crop.")
    parser.add_argument('--seed', type=int, default=None, help="Optional random seed for training. Leave unset to use a different seed on each run.")
    parser.add_argument('--dry_run', '--dry-run', action='store_true', help="Print the resolved settings without loading models or writing files.")
    parser.add_argument('--validate_inputs', '--validate-inputs', action='store_true', help="Check input paths and data pairing, then exit.")
    args = parser.parse_args(argv)
    return args

def load_args(cfg, args):
    """ Load args from the config file """
    cli = args
    args = argparse.Namespace(**stage_defaults(cfg, 'training'))
    cfg_train=cfg['training']
    # ----------------------
    # datasets settings
    # ----------------------
    args.resolution=cfg_train['datasets']['resolution']
    args.train_fraction=cfg_train['datasets']['train_fraction']
    args.rotation=cfg_train['datasets']['rotation']
    args.center_crop=cfg_train['datasets'].get('center_crop', False)
    args.dataloader_num_workers=cfg_train['datasets']['dataloader_num_workers']
    args.gen_train_batch_size=cfg_train['datasets']['batch_size']['gen_train_batch_size']
    # ----------------------
    # model settings
    # ----------------------
    args.pretrained_model_name_or_path=cfg_train['models']['pretrained_model_name_or_path']
    args.tokens_per_anomaly=cfg_train['models']['prompt']['anomaly_token_num']
    args.initializer_token=cfg_train['models']['prompt']['initializer_token']
    args.lpips_backbone_path=cfg_train['models'].get('lpips_backbone_path')
    args.lpips_model_path=cfg_train['models'].get('lpips_model_path')
    args.csp_weight=cfg_train['csp_weight']
    # ----------------------
    # optimizer hyperparameters
    # ----------------------
    args.encoder_learning_rate=cfg_train['optimizer']['encoder_learning_rate']
    args.lr_scheduler=cfg_train['optimizer']['lr_scheduler']
    args.lr_warmup_steps=cfg_train['optimizer']['lr_warmup_steps']
    args.gradient_accumulation_steps=cfg_train['optimizer']['gradient_accumulation_steps']
    args.adam_beta1=cfg_train['optimizer']['adam_beta1']
    args.adam_beta2=cfg_train['optimizer']['adam_beta2']
    args.adam_weight_decay=cfg_train['optimizer']['adam_weight_decay']
    args.adam_epsilon=cfg_train['optimizer']['adam_epsilon']
    args.lr_num_cycles=cfg_train['optimizer']['lr_num_cycles']
    args.lr_power=cfg_train['optimizer']['lr_power']
    args.use_8bit_adam=cfg_train['optimizer']['use_8bit_adam']
    # ----------------------
    # steps & checkpointing
    # ----------------------
    args.steps_per_anomaly=cfg_train['steps_per_anomaly']
    args.extra_train_steps=cfg_train['extra_train_steps']
    # ----------------------
    # training setting
    # ----------------------
    # Training and mask sampling use separate seeds.
    args.seed=cfg_train.get('seed')
    args.mixed_precision=cfg_train['mixed_precision']
    args.offset_noise=cfg_train['offset_noise']
    args.report_to=cfg_train['report_to']
    args.logging_dir=cfg_train['logging_dir']

    args = resolve_experiment(cfg, cli, 'train', vars(args))
    args.adam_epsilon = float(args.adam_epsilon)
    return args

if __name__ == "__main__":
    os.environ["ACCELERATE_FORCE_NUM_PROCESSES"] = "1"
    args = get_args()
    cfg = load_yaml(args.config)
    args = load_args(cfg, args)
    prepare_stage(args)
    from models.uniscale import UniScale
    model = UniScale(args)
    model.main()
