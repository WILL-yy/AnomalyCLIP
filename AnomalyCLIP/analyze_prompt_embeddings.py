import argparse
import csv
import math
import os
import random
from types import SimpleNamespace

import numpy as np
import torch
from tqdm import tqdm

import AnomalyCLIP_lib
from dataset import Dataset
from prompt_ensemble import (
    AnomalyCLIP_PromptLearner,
    aggregate_prompt_text_features,
    encode_prompt_text_features,
)
from utils import get_transform


def setup_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def normalize_features(features):
    return features / features.norm(dim=-1, keepdim=True).clamp_min(1e-12)


def parse_named_path(raw, kind):
    if "=" not in raw:
        raise ValueError(f"{kind} must be formatted as name=/path/to/value, got: {raw}")
    name, path = raw.split("=", 1)
    name = name.strip()
    path = path.strip()
    if not name or not path:
        raise ValueError(f"{kind} must be formatted as name=/path/to/value, got: {raw}")
    return name, path


def write_csv(path, rows, fieldnames):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in fieldnames})


def scalar(value):
    if isinstance(value, torch.Tensor):
        value = value.detach().cpu().item()
    return float(value)


def pairwise_cosine_stats(features):
    if features.shape[0] < 2:
        return {
            "pairwise_mean": 1.0,
            "pairwise_min": 1.0,
            "pairwise_max": 1.0,
            "pairwise_std": 0.0,
        }
    features = normalize_features(features)
    sim = features @ features.t()
    mask = ~torch.eye(sim.shape[0], dtype=torch.bool, device=sim.device)
    values = sim[mask]
    return {
        "pairwise_mean": scalar(values.mean()),
        "pairwise_min": scalar(values.min()),
        "pairwise_max": scalar(values.max()),
        "pairwise_std": scalar(values.std(unbiased=False)),
    }


def mean_cos_to_proto(features, proto):
    return scalar((normalize_features(features) @ normalize_features(proto).unsqueeze(1)).mean())


def rank_auc(labels, scores):
    labels = np.asarray(labels).astype(np.int64)
    scores = np.asarray(scores).astype(np.float64)
    pos = labels == 1
    neg = labels == 0
    n_pos = int(pos.sum())
    n_neg = int(neg.sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")

    order = np.argsort(scores, kind="mergesort")
    sorted_scores = scores[order]
    ranks = np.empty(len(scores), dtype=np.float64)
    start = 0
    while start < len(scores):
        end = start + 1
        while end < len(scores) and sorted_scores[end] == sorted_scores[start]:
            end += 1
        avg_rank = (start + 1 + end) / 2.0
        ranks[order[start:end]] = avg_rank
        start = end

    rank_sum_pos = ranks[pos].sum()
    return float((rank_sum_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def quantile(values, q):
    if len(values) == 0:
        return float("nan")
    return float(np.quantile(np.asarray(values, dtype=np.float64), q))


def build_analysis_args(args, dataset_name, data_path):
    return SimpleNamespace(
        image_size=args.image_size,
        data_path=data_path,
        dataset=dataset_name,
    )


def load_checkpoint_model(args, ckpt_name, ckpt_path, device):
    checkpoint = torch.load(ckpt_path, map_location=device)
    prompt_mode = args.prompt_mode
    if prompt_mode == "auto":
        prompt_mode = checkpoint.get("prompt_mode", "single")

    design_details = {
        "Prompt_length": args.n_ctx,
        "learnabel_text_embedding_depth": args.depth,
        "learnabel_text_embedding_length": args.t_n_ctx,
        "prompt_mode": prompt_mode,
    }

    model, _ = AnomalyCLIP_lib.load(
        "ViT-L/14@336px",
        device=device,
        design_details=design_details,
        download_root=args.clip_cache_path,
    )
    model.eval()

    prompt_learner = AnomalyCLIP_PromptLearner(model.to("cpu"), design_details)
    prompt_learner.load_state_dict(checkpoint["prompt_learner"])
    prompt_learner.to(device)
    model.to(device)
    model.visual.DAPM_replace(DPAM_layer=args.dpam_layer)

    with torch.no_grad():
        prompt_text_features = encode_prompt_text_features(model, prompt_learner)
        text_features = aggregate_prompt_text_features(prompt_text_features)

    return {
        "name": ckpt_name,
        "path": ckpt_path,
        "checkpoint": checkpoint,
        "prompt_mode": prompt_mode,
        "model": model,
        "prompt_learner": prompt_learner,
        "prompt_text_features": prompt_text_features,
        "text_features": text_features,
    }


def summarize_text_space(ckpt_state):
    normal_features = ckpt_state["prompt_text_features"]["normal"][0].detach()
    abnormal_features = ckpt_state["prompt_text_features"]["abnormal"][0].detach()
    normal_proto = ckpt_state["text_features"][0, 0].detach()
    abnormal_proto = ckpt_state["text_features"][0, 1].detach()

    normal_pairwise = pairwise_cosine_stats(normal_features)
    abnormal_pairwise = pairwise_cosine_stats(abnormal_features)

    return {
        "ckpt": ckpt_state["name"],
        "ckpt_path": ckpt_state["path"],
        "prompt_mode": ckpt_state["prompt_mode"],
        "normal_prompt_count": normal_features.shape[0],
        "abnormal_prompt_count": abnormal_features.shape[0],
        "normal_abnormal_proto_cos": scalar(normal_proto @ abnormal_proto),
        "normal_pairwise_mean": normal_pairwise["pairwise_mean"],
        "normal_pairwise_min": normal_pairwise["pairwise_min"],
        "normal_pairwise_max": normal_pairwise["pairwise_max"],
        "normal_pairwise_std": normal_pairwise["pairwise_std"],
        "abnormal_pairwise_mean": abnormal_pairwise["pairwise_mean"],
        "abnormal_pairwise_min": abnormal_pairwise["pairwise_min"],
        "abnormal_pairwise_max": abnormal_pairwise["pairwise_max"],
        "abnormal_pairwise_std": abnormal_pairwise["pairwise_std"],
        "normal_mean_cos_to_proto": mean_cos_to_proto(normal_features, normal_proto),
        "abnormal_mean_cos_to_proto": mean_cos_to_proto(abnormal_features, abnormal_proto),
    }


def summarize_cross_checkpoint_text(ckpt_states):
    rows = []
    for i, left in enumerate(ckpt_states):
        for right in ckpt_states[i + 1 :]:
            left_normal = left["text_features"][0, 0].detach()
            left_abnormal = left["text_features"][0, 1].detach()
            right_normal = right["text_features"][0, 0].detach()
            right_abnormal = right["text_features"][0, 1].detach()
            rows.append(
                {
                    "left_ckpt": left["name"],
                    "right_ckpt": right["name"],
                    "normal_proto_cos": scalar(left_normal @ right_normal),
                    "abnormal_proto_cos": scalar(left_abnormal @ right_abnormal),
                    "left_normal_right_abnormal_cos": scalar(left_normal @ right_abnormal),
                    "left_abnormal_right_normal_cos": scalar(left_abnormal @ right_normal),
                }
            )
    return rows


def patch_map_summary(patch_features, text_features, feature_map_start):
    anomaly_values = []
    for layer_idx, patch_feature in enumerate(patch_features):
        if layer_idx < feature_map_start:
            continue
        patch_feature = normalize_features(patch_feature)
        similarity, _ = AnomalyCLIP_lib.compute_similarity(patch_feature, text_features[0])
        anomaly_score = (similarity[:, 1:, 1] + 1 - similarity[:, 1:, 0]) / 2.0
        anomaly_values.append(anomaly_score.reshape(-1))

    if not anomaly_values:
        return float("nan"), float("nan"), float("nan")

    values = torch.cat(anomaly_values, dim=0)
    topk_count = max(1, int(math.ceil(values.numel() * 0.01)))
    topk_mean = values.topk(topk_count).values.mean()
    return scalar(topk_mean), scalar(values.mean()), scalar(values.std(unbiased=False))


def collect_score_rows(args, ckpt_state, dataset_name, data_path, device):
    analysis_args = build_analysis_args(args, dataset_name, data_path)
    preprocess, target_transform = get_transform(analysis_args)
    dataset = Dataset(
        root=data_path,
        transform=preprocess,
        target_transform=target_transform,
        dataset_name=dataset_name,
    )
    dataloader = torch.utils.data.DataLoader(dataset, batch_size=1, shuffle=False)
    model = ckpt_state["model"]
    text_features = ckpt_state["text_features"].to(device)

    rows = []
    with torch.no_grad():
        progress = tqdm(
            dataloader,
            desc=f"Scoring {ckpt_state['name']} on {dataset_name}",
            leave=False,
        )
        for items in progress:
            image = items["img"].to(device)
            cls_name = items["cls_name"][0]
            label = int(items["anomaly"])
            image_path = items["img_path"][0] if isinstance(items["img_path"], list) else items["img_path"]

            image_features, patch_features = model.encode_image(
                image,
                args.features_list,
                DPAM_layer=args.dpam_layer,
            )
            image_features = normalize_features(image_features)
            logits = (image_features @ text_features.permute(0, 2, 1))[:, 0, :]
            probs = (logits / args.temperature).softmax(dim=-1)
            image_score = probs[:, 1]
            margin = logits[:, 1] - logits[:, 0]

            map_top1, map_mean, map_std = patch_map_summary(
                patch_features=patch_features,
                text_features=text_features,
                feature_map_start=args.feature_map_layer[0],
            )

            rows.append(
                {
                    "ckpt": ckpt_state["name"],
                    "target_dataset": dataset_name,
                    "class": cls_name,
                    "label": label,
                    "image_score": scalar(image_score),
                    "normal_logit": scalar(logits[:, 0]),
                    "abnormal_logit": scalar(logits[:, 1]),
                    "margin": scalar(margin),
                    "map_top1_mean": map_top1,
                    "map_mean": map_mean,
                    "map_std": map_std,
                    "img_path": image_path,
                }
            )
    return rows


def summarize_score_distribution(per_sample_rows):
    grouped = {}
    for row in per_sample_rows:
        key = (row["ckpt"], row["target_dataset"], row["class"])
        grouped.setdefault(key, []).append(row)

    summary_rows = []
    for (ckpt, target_dataset, cls_name), rows in grouped.items():
        labels = [row["label"] for row in rows]
        image_scores = [row["image_score"] for row in rows]
        margins = [row["margin"] for row in rows]
        map_scores = [row["map_top1_mean"] for row in rows]
        normal_scores = [score for label, score in zip(labels, image_scores) if label == 0]
        anomaly_scores = [score for label, score in zip(labels, image_scores) if label == 1]
        normal_margins = [score for label, score in zip(labels, margins) if label == 0]
        anomaly_margins = [score for label, score in zip(labels, margins) if label == 1]
        normal_maps = [score for label, score in zip(labels, map_scores) if label == 0]
        anomaly_maps = [score for label, score in zip(labels, map_scores) if label == 1]

        image_auc = rank_auc(labels, image_scores)
        map_auc = rank_auc(labels, map_scores)
        normal_p95 = quantile(normal_scores, 0.95)
        anomaly_p10 = quantile(anomaly_scores, 0.10)
        normal_margin_p95 = quantile(normal_margins, 0.95)
        anomaly_margin_p10 = quantile(anomaly_margins, 0.10)
        normal_map_p95 = quantile(normal_maps, 0.95)
        anomaly_map_p10 = quantile(anomaly_maps, 0.10)

        summary_rows.append(
            {
                "ckpt": ckpt,
                "target_dataset": target_dataset,
                "class": cls_name,
                "count": len(rows),
                "normal_count": len(normal_scores),
                "anomaly_count": len(anomaly_scores),
                "image_auroc": image_auc,
                "map_auroc": map_auc,
                "normal_mean": float(np.mean(normal_scores)) if normal_scores else float("nan"),
                "normal_std": float(np.std(normal_scores)) if normal_scores else float("nan"),
                "normal_p90": quantile(normal_scores, 0.90),
                "normal_p95": normal_p95,
                "anomaly_mean": float(np.mean(anomaly_scores)) if anomaly_scores else float("nan"),
                "anomaly_std": float(np.std(anomaly_scores)) if anomaly_scores else float("nan"),
                "anomaly_p10": anomaly_p10,
                "anomaly_p50": quantile(anomaly_scores, 0.50),
                "separation": (
                    float(np.mean(anomaly_scores) - np.mean(normal_scores))
                    if normal_scores and anomaly_scores
                    else float("nan")
                ),
                "tail_overlap": normal_p95 - anomaly_p10,
                "normal_margin_mean": float(np.mean(normal_margins)) if normal_margins else float("nan"),
                "anomaly_margin_mean": float(np.mean(anomaly_margins)) if anomaly_margins else float("nan"),
                "margin_tail_overlap": normal_margin_p95 - anomaly_margin_p10,
                "normal_map_p95": normal_map_p95,
                "anomaly_map_p10": anomaly_map_p10,
                "map_tail_overlap": normal_map_p95 - anomaly_map_p10,
            }
        )

    return sorted(summary_rows, key=lambda row: (row["ckpt"], row["target_dataset"], row["class"]))


def main(args):
    setup_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() and not args.cpu else "cpu"
    os.makedirs(args.output_dir, exist_ok=True)

    checkpoint_specs = [parse_named_path(item, "--checkpoint") for item in args.checkpoint]
    target_specs = [parse_named_path(item, "--target") for item in args.target]

    ckpt_states = []
    text_rows = []
    for ckpt_name, ckpt_path in checkpoint_specs:
        print(f"Loading checkpoint {ckpt_name}: {ckpt_path}")
        ckpt_state = load_checkpoint_model(args, ckpt_name, ckpt_path, device)
        ckpt_states.append(ckpt_state)
        text_rows.append(summarize_text_space(ckpt_state))

    write_csv(
        os.path.join(args.output_dir, "text_space_summary.csv"),
        text_rows,
        [
            "ckpt",
            "ckpt_path",
            "prompt_mode",
            "normal_prompt_count",
            "abnormal_prompt_count",
            "normal_abnormal_proto_cos",
            "normal_pairwise_mean",
            "normal_pairwise_min",
            "normal_pairwise_max",
            "normal_pairwise_std",
            "abnormal_pairwise_mean",
            "abnormal_pairwise_min",
            "abnormal_pairwise_max",
            "abnormal_pairwise_std",
            "normal_mean_cos_to_proto",
            "abnormal_mean_cos_to_proto",
        ],
    )

    cross_rows = summarize_cross_checkpoint_text(ckpt_states)
    write_csv(
        os.path.join(args.output_dir, "cross_checkpoint_text_cosine.csv"),
        cross_rows,
        [
            "left_ckpt",
            "right_ckpt",
            "normal_proto_cos",
            "abnormal_proto_cos",
            "left_normal_right_abnormal_cos",
            "left_abnormal_right_normal_cos",
        ],
    )

    if args.skip_scores:
        print(f"Wrote text-space summaries to {args.output_dir}")
        return

    per_sample_rows = []
    for ckpt_state in ckpt_states:
        for target_name, target_path in target_specs:
            per_sample_rows.extend(
                collect_score_rows(
                    args=args,
                    ckpt_state=ckpt_state,
                    dataset_name=target_name,
                    data_path=target_path,
                    device=device,
                )
            )

    write_csv(
        os.path.join(args.output_dir, "per_sample_scores.csv"),
        per_sample_rows,
        [
            "ckpt",
            "target_dataset",
            "class",
            "label",
            "image_score",
            "normal_logit",
            "abnormal_logit",
            "margin",
            "map_top1_mean",
            "map_mean",
            "map_std",
            "img_path",
        ],
    )

    score_summary_rows = summarize_score_distribution(per_sample_rows)
    write_csv(
        os.path.join(args.output_dir, "score_distribution_summary.csv"),
        score_summary_rows,
        [
            "ckpt",
            "target_dataset",
            "class",
            "count",
            "normal_count",
            "anomaly_count",
            "image_auroc",
            "map_auroc",
            "normal_mean",
            "normal_std",
            "normal_p90",
            "normal_p95",
            "anomaly_mean",
            "anomaly_std",
            "anomaly_p10",
            "anomaly_p50",
            "separation",
            "tail_overlap",
            "normal_margin_mean",
            "anomaly_margin_mean",
            "margin_tail_overlap",
            "normal_map_p95",
            "anomaly_map_p10",
            "map_tail_overlap",
        ],
    )
    print(f"Wrote analysis CSVs to {args.output_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser("Analyze AnomalyCLIP prompt embeddings and score distributions")
    parser.add_argument(
        "--checkpoint",
        action="append",
        required=True,
        help="named checkpoint, e.g. visa_trained=./checkpoints/.../epoch_15.pth",
    )
    parser.add_argument(
        "--target",
        action="append",
        required=True,
        help="named target dataset root, e.g. visa=../../dataset/visa",
    )
    parser.add_argument("--output_dir", type=str, default="./analysis/prompt_embedding_analysis")
    parser.add_argument("--clip_cache_path", type=str, default=None)
    parser.add_argument("--features_list", type=int, nargs="+", default=[24])
    parser.add_argument("--feature_map_layer", type=int, nargs="+", default=[0, 1, 2, 3])
    parser.add_argument("--image_size", type=int, default=518)
    parser.add_argument("--depth", type=int, default=9)
    parser.add_argument("--n_ctx", type=int, default=12)
    parser.add_argument("--t_n_ctx", type=int, default=4)
    parser.add_argument("--prompt_mode", type=str, default="auto", choices=["auto", "single", "multi"])
    parser.add_argument("--dpam_layer", type=int, default=20)
    parser.add_argument("--temperature", type=float, default=0.07)
    parser.add_argument("--seed", type=int, default=111)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--skip_scores", action="store_true", help="only write text-space summaries")
    args = parser.parse_args()
    main(args)
