import AnomalyCLIP_lib
import torch
import argparse
import torch.nn.functional as F
from prompt_ensemble import (
    AnomalyCLIP_PromptLearner,
    aggregate_prompt_text_features,
    encode_prompt_text_features,
)
from prompt_reweighting import build_prompt_banks, estimate_product_reliability_text_features
from perturbation_bank import build_perturbation_banks, estimate_perturbation_text_features
from loss import FocalLoss, BinaryDiceLoss
from utils import normalize
from dataset import Dataset
from logger import get_logger
from tqdm import tqdm

import os
import random
import numpy as np
from tabulate import tabulate
from utils import get_transform

def setup_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

from visualization import visualizer

from metrics import image_level_metrics, pixel_level_metrics
from tqdm import tqdm
from scipy.ndimage import gaussian_filter
def test(args):
    img_size = args.image_size
    features_list = args.features_list
    dataset_dir = args.data_path
    save_path = args.save_path
    dataset_name = args.dataset

    logger = get_logger(args.save_path)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    checkpoint = torch.load(args.checkpoint_path, map_location=device)

    prompt_mode = args.prompt_mode
    if prompt_mode == "auto":
        prompt_mode = checkpoint.get("prompt_mode", "single")
    logger.info("Using prompt_mode=%s", prompt_mode)

    AnomalyCLIP_parameters = {
        "Prompt_length": args.n_ctx,
        "learnabel_text_embedding_depth": args.depth,
        "learnabel_text_embedding_length": args.t_n_ctx,
        "prompt_mode": prompt_mode,
    }
    
    model, _ = AnomalyCLIP_lib.load("ViT-L/14@336px", device=device, design_details = AnomalyCLIP_parameters, download_root=args.clip_cache_path)
    model.eval()

    preprocess, target_transform = get_transform(args)
    test_data = Dataset(root=args.data_path, transform=preprocess, target_transform=target_transform, dataset_name = args.dataset)
    test_dataloader = torch.utils.data.DataLoader(test_data, batch_size=1, shuffle=False)
    obj_list = test_data.obj_list


    results = {}
    metrics = {}
    for obj in obj_list:
        results[obj] = {}
        results[obj]['gt_sp'] = []
        results[obj]['pr_sp'] = []
        results[obj]['imgs_masks'] = []
        results[obj]['anomaly_maps'] = []
        metrics[obj] = {}
        metrics[obj]['pixel-auroc'] = 0
        metrics[obj]['pixel-aupro'] = 0
        metrics[obj]['image-auroc'] = 0
        metrics[obj]['image-ap'] = 0

    prompt_learner = AnomalyCLIP_PromptLearner(model.to("cpu"), AnomalyCLIP_parameters)
    prompt_learner.load_state_dict(checkpoint["prompt_learner"])
    prompt_learner.to(device)
    model.to(device)
    model.visual.DAPM_replace(DPAM_layer = 20)

    prompt_text_features = encode_prompt_text_features(model, prompt_learner)
    text_features = aggregate_prompt_text_features(prompt_text_features)
    base_text_features = text_features.clone()

    class_text_features = None
    if args.enable_perturbation_bank:
        if args.enable_carprt:
            logger.info("Both --enable_perturbation_bank and --enable_carprt are set; perturbation bank overrides CARPRT.")
        perturbation_banks = build_perturbation_banks(
            clip_model=model,
            prompt_learner=prompt_learner,
            object_names=obj_list,
            base_text_features=base_text_features,
            candidate_types=args.perturb_candidate_types,
            alias_mode=args.perturb_alias_mode,
        )
        class_text_features, _ = estimate_perturbation_text_features(
            dataloader=test_dataloader,
            clip_model=model,
            perturbation_banks=perturbation_banks,
            base_text_features=base_text_features,
            features_list=features_list,
            feature_map_start=args.feature_map_layer[0],
            dpam_layer=20,
            pseudo_normal_ratio=args.perturb_pseudo_normal_ratio,
            pseudo_anomaly_ratio=args.perturb_pseudo_anomaly_ratio,
            patch_topk=args.perturb_patch_topk,
            temperature=args.perturb_temperature,
            normal_penalty_weight=args.perturb_normal_penalty,
            activation_penalty_weight=args.perturb_activation_penalty,
            normal_tail_penalty_weight=args.perturb_normal_tail_penalty,
            normal_tail_ratio=args.perturb_normal_tail_ratio,
            locality_weight=args.perturb_locality_weight,
            instability_penalty_weight=args.perturb_instability_penalty,
            min_corr=args.perturb_min_corr,
            min_gain=args.perturb_min_gain,
            base_min_sep=args.perturb_base_min_sep,
            base_min_zgap=args.perturb_base_min_zgap,
            logger=logger,
        )
    elif args.enable_carprt:
        prompt_banks = build_prompt_banks(
            clip_model=model,
            prompt_learner=prompt_learner,
            object_names=obj_list,
            shared_object_token=args.carprt_object_token,
        )
        class_text_features, _ = estimate_product_reliability_text_features(
            dataloader=test_dataloader,
            clip_model=model,
            prompt_banks=prompt_banks,
            features_list=features_list,
            feature_map_start=args.feature_map_layer[0],
            dpam_layer=20,
            pseudo_normal_ratio=args.carprt_pseudo_normal_ratio,
            lambda_normal=args.carprt_lambda_normal,
            lambda_abnormal=args.carprt_lambda_abnormal,
            tau_normal=args.carprt_tau_normal if args.carprt_tau_normal is not None else args.carprt_temp,
            tau_abnormal=args.carprt_tau_abnormal if args.carprt_tau_abnormal is not None else args.carprt_temp,
            patch_topk=args.carprt_patch_topk,
            logger=logger,
        )


    model.to(device)
    for idx, items in enumerate(tqdm(test_dataloader)):
        image = items['img'].to(device)
        cls_name = items['cls_name']
        cls_id = items['cls_id']
        gt_mask = items['img_mask']
        gt_mask[gt_mask > 0.5], gt_mask[gt_mask <= 0.5] = 1, 0
        results[cls_name[0]]['imgs_masks'].append(gt_mask)  # px
        results[cls_name[0]]['gt_sp'].extend(items['anomaly'].detach().cpu())

        with torch.no_grad():
            image_features, patch_features = model.encode_image(image, features_list, DPAM_layer = 20)
            image_features = image_features / image_features.norm(dim=-1, keepdim=True)

            current_text_features = base_text_features
            if class_text_features is not None:
                calibrated_text_features = class_text_features[cls_name[0]].unsqueeze(0)
                fused_normal = (
                    (1 - args.fusion_gamma_normal) * base_text_features[:, 0, :]
                    + args.fusion_gamma_normal * calibrated_text_features[:, 0, :]
                )
                fused_abnormal = (
                    (1 - args.fusion_gamma_abnormal) * base_text_features[:, 1, :]
                    + args.fusion_gamma_abnormal * calibrated_text_features[:, 1, :]
                )
                current_text_features = torch.stack([fused_normal, fused_abnormal], dim=1)
                current_text_features = current_text_features / current_text_features.norm(dim=-1, keepdim=True)

            text_probs = image_features @ current_text_features.permute(0, 2, 1)
            text_probs = (text_probs/0.07).softmax(-1)
            text_probs = text_probs[:, 0, 1]
            anomaly_map_list = []
            for idx, patch_feature in enumerate(patch_features):
                if idx >= args.feature_map_layer[0]:
                    patch_feature = patch_feature/ patch_feature.norm(dim = -1, keepdim = True)
                    similarity, _ = AnomalyCLIP_lib.compute_similarity(patch_feature, current_text_features[0])
                    similarity_map = AnomalyCLIP_lib.get_similarity_map(similarity[:, 1:, :], args.image_size)
                    anomaly_map = (similarity_map[...,1] + 1 - similarity_map[...,0])/2.0
                    # The following code is equivalent. 
                    # anomaly_map = similarity_map[...,1] 
                    anomaly_map_list.append(anomaly_map)

            anomaly_map = torch.stack(anomaly_map_list)
            
            anomaly_map = anomaly_map.sum(dim = 0)
            results[cls_name[0]]['pr_sp'].extend(text_probs.detach().cpu())
            anomaly_map = torch.stack([torch.from_numpy(gaussian_filter(i, sigma = args.sigma)) for i in anomaly_map.detach().cpu()], dim = 0 )
            results[cls_name[0]]['anomaly_maps'].append(anomaly_map)
            # visualizer(items['img_path'], anomaly_map.detach().cpu().numpy(), args.image_size, args.save_path, cls_name)

    table_ls = []
    image_auroc_list = []
    image_ap_list = []
    pixel_auroc_list = []
    pixel_aupro_list = []
    for obj_idx, obj in enumerate(tqdm(obj_list, desc="Computing metrics"), start=1):
        table = []
        table.append(obj)
        results[obj]['imgs_masks'] = torch.cat(results[obj]['imgs_masks'])
        results[obj]['anomaly_maps'] = torch.cat(results[obj]['anomaly_maps']).detach().cpu().numpy()
        logger.info("Computing metrics for %s (%d/%d)", obj, obj_idx, len(obj_list))
        if args.metrics == 'image-level':
            image_auroc = image_level_metrics(results, obj, "image-auroc")
            image_ap = image_level_metrics(results, obj, "image-ap")
            table.append(str(np.round(image_auroc * 100, decimals=1)))
            table.append(str(np.round(image_ap * 100, decimals=1)))
            image_auroc_list.append(image_auroc)
            image_ap_list.append(image_ap) 
        elif args.metrics == 'pixel-level':
            pixel_auroc = pixel_level_metrics(results, obj, "pixel-auroc")
            pixel_aupro = pixel_level_metrics(results, obj, "pixel-aupro", pro_max_step=args.pro_max_step)
            table.append(str(np.round(pixel_auroc * 100, decimals=1)))
            table.append(str(np.round(pixel_aupro * 100, decimals=1)))
            pixel_auroc_list.append(pixel_auroc)
            pixel_aupro_list.append(pixel_aupro)
        elif args.metrics == 'image-pixel-level':
            image_auroc = image_level_metrics(results, obj, "image-auroc")
            image_ap = image_level_metrics(results, obj, "image-ap")
            pixel_auroc = pixel_level_metrics(results, obj, "pixel-auroc")
            pixel_aupro = pixel_level_metrics(results, obj, "pixel-aupro", pro_max_step=args.pro_max_step)
            table.append(str(np.round(pixel_auroc * 100, decimals=1)))
            table.append(str(np.round(pixel_aupro * 100, decimals=1)))
            table.append(str(np.round(image_auroc * 100, decimals=1)))
            table.append(str(np.round(image_ap * 100, decimals=1)))
            image_auroc_list.append(image_auroc)
            image_ap_list.append(image_ap) 
            pixel_auroc_list.append(pixel_auroc)
            pixel_aupro_list.append(pixel_aupro)
        table_ls.append(table)

    if args.metrics == 'image-level':
        # logger
        table_ls.append(['mean', 
                        str(np.round(np.mean(image_auroc_list) * 100, decimals=1)),
                        str(np.round(np.mean(image_ap_list) * 100, decimals=1))])
        results = tabulate(table_ls, headers=['objects', 'image_auroc', 'image_ap'], tablefmt="pipe")
    elif args.metrics == 'pixel-level':
        # logger
        table_ls.append(['mean', str(np.round(np.mean(pixel_auroc_list) * 100, decimals=1)),
                        str(np.round(np.mean(pixel_aupro_list) * 100, decimals=1))
                       ])
        results = tabulate(table_ls, headers=['objects', 'pixel_auroc', 'pixel_aupro'], tablefmt="pipe")
    elif args.metrics == 'image-pixel-level':
        # logger
        table_ls.append(['mean', str(np.round(np.mean(pixel_auroc_list) * 100, decimals=1)),
                        str(np.round(np.mean(pixel_aupro_list) * 100, decimals=1)), 
                        str(np.round(np.mean(image_auroc_list) * 100, decimals=1)),
                        str(np.round(np.mean(image_ap_list) * 100, decimals=1))])
        results = tabulate(table_ls, headers=['objects', 'pixel_auroc', 'pixel_aupro', 'image_auroc', 'image_ap'], tablefmt="pipe")
    logger.info("\n%s", results)


if __name__ == '__main__':
    parser = argparse.ArgumentParser("AnomalyCLIP", add_help=True)
    # paths
    parser.add_argument("--data_path", type=str, default="./data/visa", help="path to test dataset")
    parser.add_argument("--save_path", type=str, default='./results/', help='path to save results')
    parser.add_argument("--checkpoint_path", type=str, default='./checkpoint/', help='path to checkpoint')
    parser.add_argument("--clip_cache_path", type=str, default=None, help='path to CLIP model cache')
    # model
    parser.add_argument("--dataset", type=str, default='mvtec')
    parser.add_argument("--features_list", type=int, nargs="+", default=[6, 12, 18, 24], help="features used")
    parser.add_argument("--image_size", type=int, default=518, help="image size")
    parser.add_argument("--depth", type=int, default=9, help="image size")
    parser.add_argument("--n_ctx", type=int, default=12, help="zero shot")
    parser.add_argument("--t_n_ctx", type=int, default=4, help="zero shot")
    parser.add_argument("--feature_map_layer", type=int,  nargs="+", default=[0, 1, 2, 3], help="zero shot")
    parser.add_argument("--metrics", type=str, default='image-pixel-level')
    parser.add_argument("--seed", type=int, default=111, help="random seed")
    parser.add_argument("--sigma", type=int, default=4, help="zero shot")
    parser.add_argument("--pro_max_step", type=int, default=200, help="number of thresholds used for PRO computation")
    parser.add_argument("--prompt_mode", type=str, default="auto", choices=["auto", "single", "multi"], help="prompt bank size used for inference; auto reads checkpoint metadata when available")
    parser.add_argument("--enable_carprt", action="store_true", help="enable class-aware prompt reweighting during inference")
    parser.add_argument("--carprt_temp", type=float, default=1.0, help="shared fallback temperature for prompt weights")
    parser.add_argument("--carprt_tau_normal", type=float, default=None, help="temperature for normal prompt weights")
    parser.add_argument("--carprt_tau_abnormal", type=float, default=None, help="temperature for abnormal prompt weights")
    parser.add_argument("--carprt_lambda_normal", type=float, default=0.3, help="stability penalty weight for normal prompt reliability")
    parser.add_argument("--carprt_lambda_abnormal", type=float, default=0.3, help="patch false-positive penalty weight for abnormal prompt reliability")
    parser.add_argument("--carprt_pseudo_normal_ratio", type=float, default=0.3, help="top-rho ratio or percentage used to mine pseudo-normal samples")
    parser.add_argument("--carprt_patch_topk", type=float, default=0.01, help="top-k patch ratio or count used in abnormal prompt reliability")
    parser.add_argument("--carprt_object_token", type=str, default=None, help="optional shared token for all products; default uses each cls_name")
    parser.add_argument("--carprt_logit_scale", type=float, default=0.07, help="deprecated; kept only for backward CLI compatibility")
    parser.add_argument("--fusion_gamma_normal", type=float, default=1.0, help="residual fusion weight for calibrated normal prototype")
    parser.add_argument("--fusion_gamma_abnormal", type=float, default=1.0, help="residual fusion weight for calibrated abnormal prototype")
    parser.add_argument("--enable_perturbation_bank", action="store_true", help="enable test-time abnormal prototype perturbation bank selection")
    parser.add_argument("--perturb_candidate_types", type=str, default=None, help="comma-separated perturbation candidates; base is always included; default: product_slot0,product_perslot,alias_slot0,anchors")
    parser.add_argument("--perturb_alias_mode", type=str, default="auto", choices=["auto", "none"], help="whether to use built-in class-name aliases for perturbation candidates")
    parser.add_argument("--perturb_pseudo_normal_ratio", type=float, default=0.3, help="lowest base-score ratio used as pseudo-normal samples")
    parser.add_argument("--perturb_pseudo_anomaly_ratio", type=float, default=0.1, help="highest base-score ratio used as pseudo-anomaly samples")
    parser.add_argument("--perturb_patch_topk", type=float, default=0.01, help="top-k patch ratio or count used in perturbation reliability")
    parser.add_argument("--perturb_temperature", type=float, default=0.07, help="temperature used to compute candidate image-level anomaly probabilities")
    parser.add_argument("--perturb_normal_penalty", type=float, default=1.0, help="penalty for increasing pseudo-normal image anomaly scores")
    parser.add_argument("--perturb_activation_penalty", type=float, default=0.5, help="penalty for increasing pseudo-normal patch activation")
    parser.add_argument("--perturb_normal_tail_penalty", type=float, default=1.0, help="penalty for increasing high-score pseudo-normal tail")
    parser.add_argument("--perturb_normal_tail_ratio", type=float, default=0.1, help="tail ratio used for pseudo-normal high-score penalties")
    parser.add_argument("--perturb_locality_weight", type=float, default=0.5, help="reward for increasing pseudo-anomaly topk-minus-mean patch locality")
    parser.add_argument("--perturb_instability_penalty", type=float, default=0.0, help="penalty for low correlation with base ranking")
    parser.add_argument("--perturb_min_corr", type=float, default=0.0, help="minimum base-ranking correlation before instability penalty applies")
    parser.add_argument("--perturb_min_gain", type=float, default=0.0, help="minimum reliability gain required to select a non-base perturbation")
    parser.add_argument("--perturb_base_min_sep", type=float, default=0.02, help="minimum base pseudo-anomaly minus pseudo-normal separation required to trust candidate selection")
    parser.add_argument("--perturb_base_min_zgap", type=float, default=0.0, help="minimum normalized base separation required to trust candidate selection")
    
    args = parser.parse_args()
    print(args)
    setup_seed(args.seed)
    test(args)
