import argparse
import os
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utils.load_config import load_yaml, prepare_stage, resolve_experiment, stage_defaults

def get_args_infer(argv=None):
    parser = argparse.ArgumentParser(description='UniScale_infer')
    parser.add_argument('--config', type=str, default='./configs/uniscale.yaml', help='config file path')
    parser.add_argument('--output_dir', type=str, dest='image_output_dir', default=None, help='Directory for the generated images and masks of the selected product.')
    parser.add_argument('--output_root', '--output-root', type=str, default=None, help='Root directory for checkpoints, masks, generated images and manifests.')
    # ----------------------
    # datasets settings
    # ----------------------
    parser.add_argument('--dataset', type=str, default=None, help='Dataset name used to select the product catalog.')
    parser.add_argument('--product', type=str, default='capsules', help='Product to generate images for.')
    parser.add_argument('--anomaly', type=str, action='append', dest='selected_anomalies', default=None, help='Repeat to select several anomaly types. By default all types are used.')
    parser.add_argument('--data_root', '--data-root', type=str, default=None, help='Dataset root containing the product folders.')
    parser.add_argument('--normal_root', '--normal-root', type=str, default=None, help='Root containing a <product>/good directory for each product.')
    parser.add_argument('--resolution', type=int, default=None, help='Spatial resolution of the image and mask grids (512).')
    parser.add_argument('--mask_manifest', type=str, default=None, help='JSON file pairing masks with normal images.')
    parser.add_argument('--mask_output_dir', type=str, default=None, help='Directory containing the masks listed in the product manifest.')
    parser.add_argument('--normal_repeats', type=int, default=None, help='Consecutive masks per normal image when no manifest is available.')
    # ----------------------
    # model settings
    # ----------------------
    parser.add_argument('--checkpoint_dir', '--checkpoint-dir', type=str, default=None, help='Use this product checkpoint instead of deriving it from the training schedule.')
    parser.add_argument('--pretrained_model_name_or_path', '--model-root', type=str, default=None, help='Directory of the base VAE and scheduler.')
    parser.add_argument('--anomaly_token_num', '--tokens_per_anomaly', type=int, dest='tokens_per_anomaly', default=None, help='Number of learned tokens assigned to each anomaly type.')
    parser.add_argument('--gen_train_steps', '--gen-train-steps', type=int, default=None, help='Total training steps used to compute the last scheduled checkpoint step.')
    parser.add_argument('--checkpointing_steps', '--checkpointing-steps', type=int, default=None, help='Number of optimizer updates between saved checkpoints.')
    parser.add_argument('--initial_inference_steps', type=int, default=None, help='Number of denoising steps for the initial generation.')
    parser.add_argument('--refinement_inference_steps', type=int, default=None, help='Number of denoising steps for each refinement.')
    parser.add_argument('--guidance_scale', '--guidance-scale', type=float, default=None, help='Classifier-free guidance scale.')
    # ----------------------
    # inference settings
    # ----------------------
    parser.add_argument('--num_images', '--num-images', type=int, default=None, help='Number of image-mask pairs to generate per anomaly type.')
    parser.add_argument('--t_start', type=int, default=None, help='Starting diffusion timestep for denoising.')
    parser.add_argument('--negative_prompt', type=str, default=None, help='Text used for the unconditional prompt.')
    parser.add_argument('--alpha', type=float, default=None, help='Scale factor for successive crops.')
    parser.add_argument('--initial_padding', type=float, default=None, help='Padding applied when constructing the first crop.')
    parser.add_argument('--device', type=str, default=None, help='Device used for image generation.')
    parser.add_argument('--dry_run', '--dry-run', action='store_true', help='Print the resolved settings without loading models or writing files.')
    parser.add_argument('--validate_inputs', '--validate-inputs', action='store_true', help='Check input paths and data pairing, then exit.')

    args = parser.parse_args(argv)
    return args


def load_args(cfg, args):
    """ Load args from the config file """
    cli = args
    args = argparse.Namespace(**stage_defaults(cfg, 'inference'))
    cfg_train=cfg['training']
    cfg_mask=cfg['mask_generation']
    cfg_inf=cfg['inference']
    # ----------------------
    # datasets settings
    # ----------------------
    cfg_data=cfg_inf.get('datasets', cfg_inf)
    args.resolution=cfg_data.get('resolution', cfg_train['datasets']['resolution'])
    args.num_images=cfg_data.get('num_images', cfg_mask['datasets']['num_images'])
    args.normal_repeats=cfg_data.get('normal_repeats', cfg_mask['datasets'].get('normal_repeats'))
    args.mask_directory_explicit=bool(cli.mask_output_dir or getattr(args, 'mask_output_dir', None))
    args.mask_manifest_explicit=bool(cli.mask_manifest or getattr(args, 'mask_manifest', None))
    # ----------------------
    # model settings
    # ----------------------
    args.pretrained_model_name_or_path=cfg_inf['models'].get('pretrained_model_name_or_path', args.pretrained_model_name_or_path)
    cfg_prompt=cfg_inf['models'].get('prompt', cfg_train['models']['prompt'])
    args.tokens_per_anomaly=cfg_prompt['anomaly_token_num']
    args.initial_inference_steps=cfg_inf['models']['initial_inference_steps']
    args.refinement_inference_steps=cfg_inf['models']['refinement_inference_steps']
    args.guidance_scale=cfg_inf['models']['guidance_scale']
    # ----------------------
    # steps & checkpointing
    # ----------------------
    args.steps_per_anomaly=cfg_inf.get('steps_per_anomaly', cfg_train['steps_per_anomaly'])
    args.extra_train_steps=cfg_inf.get('extra_train_steps', cfg_train['extra_train_steps'])
    # ----------------------
    # inference settings
    # ----------------------
    args.t_start=cfg_inf['models']['t_start']
    args.negative_prompt=cfg_inf['models']['negative_prompt']

    args = resolve_experiment(cfg, cli, 'infer', vars(args))
    return args


if __name__ == "__main__":
    os.environ["ACCELERATE_FORCE_NUM_PROCESSES"] = "1"
    args = get_args_infer()
    cfg = load_yaml(args.config)
    args = load_args(cfg, args)
    prepare_stage(args)
    from models.uniscale_infer import UniScaleInfer
    model = UniScaleInfer(args)
    model.main()
