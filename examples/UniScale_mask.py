import argparse
import os
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utils.load_config import load_yaml, prepare_stage, resolve_experiment, stage_defaults

def get_args(argv=None):
    parser = argparse.ArgumentParser(description='UniScale_mask')
    parser.add_argument('--config', type=str, default='./configs/uniscale.yaml', help='config file path')
    # ----------------------
    # dataset setting
    # ----------------------
    parser.add_argument('--instance_data_dir', type=str, default=None, help="Directory of anomaly images grouped by anomaly type.")
    parser.add_argument('--mask_dir', type=str, default=None, help="Directory of ground-truth masks paired with the anomaly images.")
    parser.add_argument('--normal_data_dir', type=str, default=None, help="Directory of normal images for the selected product.")
    parser.add_argument('--resolution', type=int, default=None, help="Spatial resolution of the image and mask grids (512).")
    parser.add_argument('--train_fraction', type=float, default=None, help="Fraction of paired samples selected from each anomaly type.")
    parser.add_argument('--dataset', type=str, default=None, help="Dataset name used to select the product catalog.")
    parser.add_argument('--product', type=str, default='capsules', help="Product to sample masks for.")
    parser.add_argument('--anomaly', type=str, action='append', dest='selected_anomalies', default=None, help="Repeat to select several anomaly types. By default all types are used.")
    parser.add_argument('--data_root', '--data-root', type=str, default=None, help="Dataset root containing the product folders.")
    parser.add_argument('--normal_root', '--normal-root', type=str, default=None, help="Root containing a <product>/good directory for each product.")
    # ----------------------
    # models setting
    # ----------------------
    parser.add_argument('--u2net_path', '--u2net-path', type=str, default=None, help="Path to the U²-Net weights used for foreground extraction.")
    parser.add_argument('--anomaly_token_num', '--tokens_per_anomaly', type=int, dest='tokens_per_anomaly', default=None, help="Number of learned tokens assigned to each anomaly type.")
    # ----------------------
    # mask generation setting
    # ----------------------
    parser.add_argument('--output_dir', type=str, dest='mask_output_dir', default=None, help="Directory for the selected product's generated masks.")
    parser.add_argument('--output_root', '--output-root', type=str, default=None, help="Root directory for checkpoints, masks, generated images and manifests.")
    parser.add_argument('--num_images', '--num-images', type=int, default=None, help="Number of masks to sample per anomaly type.")
    parser.add_argument('--normal_repeats', type=int, default=None, help="Optional number of consecutive masks per normal image.")
    parser.add_argument('--mask_max_attempts', type=int, default=None, help="Maximum Perlin sampling attempts per normal image.")
    parser.add_argument('--seed', type=int, default=None, help="Seed for mask shape and placement.")
    parser.add_argument('--device', type=str, default=None, help="Device used for foreground extraction.")
    parser.add_argument('--dry_run', '--dry-run', action='store_true', help="Print the resolved settings without loading models or writing files.")
    parser.add_argument('--validate_inputs', '--validate-inputs', action='store_true', help="Check input paths and data pairing, then exit.")
    args = parser.parse_args(argv)
    return args

def load_args(cfg, args):
    """ Load args from the config file """
    cli = args
    args = argparse.Namespace(**stage_defaults(cfg, 'mask_generation'))
    cfg_train=cfg['training']
    cfg_mask=cfg['mask_generation']
    # ----------------------
    # datasets settings
    # ----------------------
    args.resolution=cfg_mask['datasets'].get('resolution', cfg_train['datasets']['resolution'])
    args.train_fraction=cfg_mask['datasets'].get('train_fraction', cfg_train['datasets']['train_fraction'])
    args.num_images=cfg_mask['datasets']['num_images']
    args.normal_repeats=cfg_mask['datasets'].get('normal_repeats')
    # ----------------------
    # model settings
    # ----------------------
    cfg_prompt=cfg_mask['models'].get('prompt', cfg_train['models']['prompt'])
    args.tokens_per_anomaly=cfg_prompt['anomaly_token_num']
    args.u2net_path=cfg_mask['models']['u2net_path']
    # ----------------------
    # mask generation settings
    # ----------------------
    args.mask_max_attempts=cfg_mask.get('mask_max_attempts')

    args = resolve_experiment(cfg, cli, 'masks', vars(args))
    return args

if __name__ == "__main__":
    os.environ["ACCELERATE_FORCE_NUM_PROCESSES"] = "1"
    args = get_args()
    cfg = load_yaml(args.config)
    args = load_args(cfg, args)
    prepare_stage(args)
    from models.mask_generation import generate_masks
    generate_masks(args)
