import math

import torch
import torch.nn.functional as F
from tqdm import tqdm

from prompt_ensemble import tokenize


def _normalize_features(features):
    return features / features.norm(dim=-1, keepdim=True).clamp_min(1e-12)


def _normalize_ratio(value):
    if value > 1:
        value = value / 100.0
    return min(max(value, 0.0), 1.0)


def _resolve_topk_count(total_count, topk):
    if total_count <= 0:
        return 1
    if topk > 1:
        topk_count = int(round(topk))
    else:
        topk_count = int(math.ceil(total_count * max(topk, 0.0)))
    return max(1, min(total_count, topk_count))


def _sanitize_object_name(object_name):
    return object_name.replace("_", " ")


def _format_prompt_texts(prompt_templates, object_token, n_ctx):
    prompt_prefix = " ".join(["X"] * n_ctx)
    return [f"{prompt_prefix} {template.format(object_token)}." for template in prompt_templates]


def _encode_prompt_bank(clip_model, prompt_learner, prompt_templates, is_normal, object_token):
    dtype = clip_model.transformer.get_cast_dtype()
    device = prompt_learner.ctx_pos.device

    if is_normal:
        ctx = prompt_learner.ctx_pos[0, 0]
        n_ctx = prompt_learner.n_ctx_pos
    else:
        ctx = prompt_learner.ctx_neg[0, 0]
        n_ctx = prompt_learner.n_ctx_neg

    prompt_texts = _format_prompt_texts(prompt_templates, object_token, n_ctx)
    tokenized_prompts = torch.cat([tokenize(text) for text in prompt_texts]).to(device)

    with torch.no_grad():
        embeddings = clip_model.token_embedding(tokenized_prompts).type(dtype)

    prefix = embeddings[:, :1, :]
    suffix = embeddings[:, 1 + n_ctx:, :]
    learned_ctx = ctx.unsqueeze(0).expand(len(prompt_templates), -1, -1)
    prompts = torch.cat([prefix, learned_ctx, suffix], dim=1)

    text_features = clip_model.encode_text_learn(
        prompts,
        tokenized_prompts,
        prompt_learner.compound_prompts_text,
    ).float()

    return {
        "prompt_texts": prompt_texts,
        "text_features": _normalize_features(text_features),
    }


def build_prompt_bank(clip_model, prompt_learner, object_token):
    return {
        "normal": _encode_prompt_bank(
            clip_model=clip_model,
            prompt_learner=prompt_learner,
            prompt_templates=prompt_learner.state_normal_list,
            is_normal=True,
            object_token=object_token,
        ),
        "abnormal": _encode_prompt_bank(
            clip_model=clip_model,
            prompt_learner=prompt_learner,
            prompt_templates=prompt_learner.state_anomaly_list,
            is_normal=False,
            object_token=object_token,
        ),
        "object_token": object_token,
    }


def build_prompt_banks(clip_model, prompt_learner, object_names, shared_object_token=None):
    prompt_banks = {}
    for object_name in object_names:
        object_token = shared_object_token or _sanitize_object_name(object_name)
        prompt_banks[object_name] = build_prompt_bank(
            clip_model=clip_model,
            prompt_learner=prompt_learner,
            object_token=object_token,
        )
    return prompt_banks


def _compute_abnormal_topk_patch_response(
    patch_features,
    abnormal_bank,
    feature_map_start,
    patch_topk,
):
    patch_score_list = []
    for layer_idx, patch_feature in enumerate(patch_features):
        if layer_idx < feature_map_start:
            continue
        normalized_patch_feature = _normalize_features(patch_feature)
        patch_scores = normalized_patch_feature[:, 1:, :] @ abnormal_bank.t()
        patch_score_list.append(patch_scores.squeeze(0))

    if not patch_score_list:
        return torch.zeros(abnormal_bank.shape[0], device=abnormal_bank.device)

    patch_scores = torch.cat(patch_score_list, dim=0)
    topk_count = _resolve_topk_count(patch_scores.shape[0], patch_topk)
    return patch_scores.topk(topk_count, dim=0).values.mean(dim=0)


def _top_prompts(prompt_texts, weights, topk=3):
    topk = min(topk, len(prompt_texts))
    values, indices = torch.topk(weights, k=topk)
    return [(prompt_texts[idx], float(value)) for value, idx in zip(values.cpu(), indices.cpu())]


def _stack_sample_features(samples, key):
    return torch.stack([sample[key] for sample in samples], dim=0).float()


def estimate_product_reliability_text_features(
    dataloader,
    clip_model,
    prompt_banks,
    features_list,
    feature_map_start,
    dpam_layer,
    pseudo_normal_ratio=0.3,
    lambda_normal=0.0,
    lambda_abnormal=0.0,
    tau_normal=1.0,
    tau_abnormal=1.0,
    patch_topk=0.01,
    logger=None,
):
    if tau_normal <= 0 or tau_abnormal <= 0:
        raise ValueError("tau_normal and tau_abnormal must be positive.")

    pseudo_normal_ratio = _normalize_ratio(pseudo_normal_ratio)
    per_product_stats = {product_name: [] for product_name in prompt_banks}

    with torch.no_grad():
        progress = tqdm(dataloader, desc="Estimating prompt reliability", leave=False)
        for items in progress:
            image = items["img"].to(next(clip_model.parameters()).device)
            cls_name = items["cls_name"][0]
            prompt_bank = prompt_banks[cls_name]

            image_features, patch_features = clip_model.encode_image(image, features_list, DPAM_layer=dpam_layer)
            image_features = _normalize_features(image_features).squeeze(0)

            normal_bank = prompt_bank["normal"]["text_features"]
            abnormal_bank = prompt_bank["abnormal"]["text_features"]

            normal_scores = image_features @ normal_bank.t()
            abnormal_scores = image_features @ abnormal_bank.t()
            delta_score = normal_scores.mean() - abnormal_scores.mean()
            abnormal_patch_scores = _compute_abnormal_topk_patch_response(
                patch_features=patch_features,
                abnormal_bank=abnormal_bank,
                feature_map_start=feature_map_start,
                patch_topk=patch_topk,
            )

            per_product_stats[cls_name].append(
                {
                    "delta": float(delta_score.detach().cpu()),
                    "normal_scores": normal_scores.detach().cpu(),
                    "abnormal_scores": abnormal_scores.detach().cpu(),
                    "abnormal_patch_scores": abnormal_patch_scores.detach().cpu(),
                }
            )

    class_text_features = {}
    class_prompt_weights = {}

    for cls_name, samples in per_product_stats.items():
        if not samples:
            continue

        samples = sorted(samples, key=lambda sample: sample["delta"], reverse=True)
        pseudo_count = max(1, int(math.ceil(len(samples) * pseudo_normal_ratio)))
        pseudo_normal_samples = samples[:pseudo_count]

        normal_scores = _stack_sample_features(pseudo_normal_samples, "normal_scores")
        abnormal_scores = _stack_sample_features(pseudo_normal_samples, "abnormal_scores")
        abnormal_patch_scores = _stack_sample_features(pseudo_normal_samples, "abnormal_patch_scores")

        reliability_normal = normal_scores.mean(dim=0) - lambda_normal * normal_scores.std(dim=0, unbiased=False)
        reliability_abnormal = -abnormal_scores.mean(dim=0) - lambda_abnormal * abnormal_patch_scores.mean(dim=0)

        alpha_normal = F.softmax(reliability_normal / tau_normal, dim=0)
        alpha_abnormal = F.softmax(reliability_abnormal / tau_abnormal, dim=0)

        normal_bank = prompt_banks[cls_name]["normal"]["text_features"].cpu()
        abnormal_bank = prompt_banks[cls_name]["abnormal"]["text_features"].cpu()

        weighted_normal = _normalize_features(
            (alpha_normal.unsqueeze(1) * normal_bank).sum(dim=0, keepdim=True)
        ).squeeze(0)
        weighted_abnormal = _normalize_features(
            (alpha_abnormal.unsqueeze(1) * abnormal_bank).sum(dim=0, keepdim=True)
        ).squeeze(0)

        class_text_features[cls_name] = torch.stack([weighted_normal, weighted_abnormal], dim=0).to(
            prompt_banks[cls_name]["normal"]["text_features"].device
        )
        class_prompt_weights[cls_name] = {
            "normal": alpha_normal.to(prompt_banks[cls_name]["normal"]["text_features"].device),
            "abnormal": alpha_abnormal.to(prompt_banks[cls_name]["abnormal"]["text_features"].device),
            "reliability_normal": reliability_normal,
            "reliability_abnormal": reliability_abnormal,
            "pseudo_normal_count": pseudo_count,
            "total_count": len(samples),
        }

        if logger is not None:
            logger.info(
                "Reliability[%s] pseudo-normal samples: %d/%d",
                cls_name,
                pseudo_count,
                len(samples),
            )
            logger.info(
                "Reliability[%s] normal top prompts: %s",
                cls_name,
                _top_prompts(prompt_banks[cls_name]["normal"]["prompt_texts"], alpha_normal),
            )
            logger.info(
                "Reliability[%s] abnormal top prompts: %s",
                cls_name,
                _top_prompts(prompt_banks[cls_name]["abnormal"]["prompt_texts"], alpha_abnormal),
            )

    return class_text_features, class_prompt_weights
