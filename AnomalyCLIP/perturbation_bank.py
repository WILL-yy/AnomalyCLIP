import math

import torch
from tqdm import tqdm

from prompt_ensemble import tokenize


DEFAULT_ALIAS_MAP = {
    "pcb1": ["printed circuit board", "circuit board"],
    "pcb2": ["printed circuit board", "circuit board"],
    "pcb3": ["printed circuit board", "circuit board"],
    "pcb4": ["printed circuit board", "circuit board"],
    "chewinggum": ["chewing gum"],
    "macaroni1": ["macaroni"],
    "macaroni2": ["macaroni"],
    "pipe_fryum": ["pipe fryum", "fryum", "snack"],
    "capsules": ["capsule"],
    "metal_nut": ["metal nut"],
}

DEFAULT_ANCHOR_SPECS = [
    ("damaged", "damaged {}", 0),
    ("broken", "broken {}", 1),
    ("defect", "{} with defect", 3),
    ("missing_part", "{} with missing part", 3),
    ("contaminated", "contaminated {}", 0),
    ("deformed", "deformed {}", 1),
]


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


def _dedupe(items):
    result = []
    seen = set()
    for item in items:
        key = item.strip().lower()
        if key and key not in seen:
            seen.add(key)
            result.append(item)
    return result


def _parse_candidate_types(candidate_types):
    if candidate_types is None:
        return {
            "product_slot0",
            "product_perslot",
            "alias_slot0",
            "anchors",
        }
    if isinstance(candidate_types, str):
        candidate_types = candidate_types.split(",")
    return {item.strip() for item in candidate_types if item.strip()}


def _format_prompt_texts(prompt_templates, object_token, n_ctx):
    prompt_prefix = " ".join(["X"] * n_ctx)
    return [f"{prompt_prefix} {template.format(object_token)}." for template in prompt_templates]


def _get_ctx_vectors(prompt_learner, prompt_count, ctx_mode, ctx_indices=None):
    ctx_bank = prompt_learner.ctx_neg[0]
    if ctx_mode == "slot0":
        return ctx_bank[0].unsqueeze(0).expand(prompt_count, -1, -1)
    if ctx_mode == "per_slot":
        if ctx_indices is None:
            ctx_indices = list(range(prompt_count))
        max_idx = ctx_bank.shape[0] - 1
        ctx_indices = [min(max(int(idx), 0), max_idx) for idx in ctx_indices]
        return torch.stack([ctx_bank[idx] for idx in ctx_indices], dim=0)
    raise ValueError(f"Unsupported ctx_mode: {ctx_mode}")


def _encode_abnormal_prompts(
    clip_model,
    prompt_learner,
    prompt_templates,
    object_token,
    ctx_mode="slot0",
    ctx_indices=None,
):
    dtype = clip_model.transformer.get_cast_dtype()
    device = prompt_learner.ctx_neg.device
    n_ctx = prompt_learner.n_ctx_neg

    prompt_texts = _format_prompt_texts(prompt_templates, object_token, n_ctx)
    tokenized_prompts = torch.cat([tokenize(text) for text in prompt_texts]).to(device)

    with torch.no_grad():
        embeddings = clip_model.token_embedding(tokenized_prompts).type(dtype)

    prefix = embeddings[:, :1, :]
    suffix = embeddings[:, 1 + n_ctx :, :]
    learned_ctx = _get_ctx_vectors(
        prompt_learner=prompt_learner,
        prompt_count=len(prompt_templates),
        ctx_mode=ctx_mode,
        ctx_indices=ctx_indices,
    )
    prompts = torch.cat([prefix, learned_ctx, suffix], dim=1)

    text_features = clip_model.encode_text_learn(
        prompts,
        tokenized_prompts,
        prompt_learner.compound_prompts_text,
    ).float()
    return prompt_texts, _normalize_features(text_features)


def _aggregate_feature(text_features):
    return _normalize_features(text_features.mean(dim=0, keepdim=True)).squeeze(0)


def _candidate_from_prompts(
    clip_model,
    prompt_learner,
    name,
    prompt_templates,
    object_token,
    ctx_mode,
    ctx_indices=None,
):
    prompt_texts, text_features = _encode_abnormal_prompts(
        clip_model=clip_model,
        prompt_learner=prompt_learner,
        prompt_templates=prompt_templates,
        object_token=object_token,
        ctx_mode=ctx_mode,
        ctx_indices=ctx_indices,
    )
    return {
        "name": name,
        "object_token": object_token,
        "prompt_texts": prompt_texts,
        "feature": _aggregate_feature(text_features),
    }


def _object_tokens_for_class(cls_name, alias_mode):
    product_token = _sanitize_object_name(cls_name)
    tokens = [product_token]
    if alias_mode == "auto":
        tokens.extend(DEFAULT_ALIAS_MAP.get(cls_name, []))
    return _dedupe(tokens)


def build_perturbation_banks(
    clip_model,
    prompt_learner,
    object_names,
    base_text_features,
    candidate_types=None,
    alias_mode="auto",
):
    candidate_types = _parse_candidate_types(candidate_types)
    base_abnormal = _normalize_features(base_text_features[0, 1, :].detach()).to(prompt_learner.ctx_neg.device)
    banks = {}

    with torch.no_grad():
        for object_name in object_names:
            product_token = _sanitize_object_name(object_name)
            alias_tokens = [
                token for token in _object_tokens_for_class(object_name, alias_mode) if token != product_token
            ]
            candidates = []

            candidates.append(
                {
                    "name": "base_uniform",
                    "object_token": "object",
                    "prompt_texts": ["base uniform abnormal prototype"],
                    "feature": base_abnormal,
                }
            )

            if "product_slot0" in candidate_types:
                candidates.append(
                    _candidate_from_prompts(
                        clip_model=clip_model,
                        prompt_learner=prompt_learner,
                        name=f"product_slot0:{product_token}",
                        prompt_templates=prompt_learner.state_anomaly_list,
                        object_token=product_token,
                        ctx_mode="slot0",
                    )
                )

            if "product_perslot" in candidate_types:
                candidates.append(
                    _candidate_from_prompts(
                        clip_model=clip_model,
                        prompt_learner=prompt_learner,
                        name=f"product_perslot:{product_token}",
                        prompt_templates=prompt_learner.state_anomaly_list,
                        object_token=product_token,
                        ctx_mode="per_slot",
                        ctx_indices=list(range(len(prompt_learner.state_anomaly_list))),
                    )
                )

            if "object_slot0" in candidate_types:
                candidates.append(
                    _candidate_from_prompts(
                        clip_model=clip_model,
                        prompt_learner=prompt_learner,
                        name="object_slot0:object",
                        prompt_templates=prompt_learner.state_anomaly_list,
                        object_token="object",
                        ctx_mode="slot0",
                    )
                )

            if "object_perslot" in candidate_types:
                candidates.append(
                    _candidate_from_prompts(
                        clip_model=clip_model,
                        prompt_learner=prompt_learner,
                        name="object_perslot:object",
                        prompt_templates=prompt_learner.state_anomaly_list,
                        object_token="object",
                        ctx_mode="per_slot",
                        ctx_indices=list(range(len(prompt_learner.state_anomaly_list))),
                    )
                )

            if "alias_slot0" in candidate_types:
                for alias_token in alias_tokens:
                    candidates.append(
                        _candidate_from_prompts(
                            clip_model=clip_model,
                            prompt_learner=prompt_learner,
                            name=f"alias_slot0:{alias_token}",
                            prompt_templates=prompt_learner.state_anomaly_list,
                            object_token=alias_token,
                            ctx_mode="slot0",
                        )
                    )

            if "alias_perslot" in candidate_types:
                for alias_token in alias_tokens:
                    candidates.append(
                        _candidate_from_prompts(
                            clip_model=clip_model,
                            prompt_learner=prompt_learner,
                            name=f"alias_perslot:{alias_token}",
                            prompt_templates=prompt_learner.state_anomaly_list,
                            object_token=alias_token,
                            ctx_mode="per_slot",
                            ctx_indices=list(range(len(prompt_learner.state_anomaly_list))),
                        )
                    )

            if "anchors" in candidate_types:
                anchor_tokens = _dedupe([product_token] + alias_tokens)
                for token in anchor_tokens:
                    for anchor_name, template, ctx_idx in DEFAULT_ANCHOR_SPECS:
                        candidates.append(
                            _candidate_from_prompts(
                                clip_model=clip_model,
                                prompt_learner=prompt_learner,
                                name=f"anchor_{anchor_name}:{token}",
                                prompt_templates=[template],
                                object_token=token,
                                ctx_mode="per_slot",
                                ctx_indices=[ctx_idx],
                            )
                        )

            if not candidates:
                raise ValueError("Perturbation bank has no candidates. Check --perturb_candidate_types.")

            abnormal_features = torch.stack([candidate["feature"] for candidate in candidates], dim=0)
            banks[object_name] = {
                "candidates": candidates,
                "abnormal_features": _normalize_features(abnormal_features),
            }

    return banks


def _candidate_image_scores(image_feature, normal_feature, abnormal_features, temperature):
    normal_logits = (image_feature @ normal_feature).expand(abnormal_features.shape[0])
    abnormal_logits = abnormal_features @ image_feature
    logits = torch.stack([normal_logits, abnormal_logits], dim=1) / temperature
    return logits.softmax(dim=1)[:, 1]


def _candidate_patch_stats(
    patch_features,
    normal_feature,
    abnormal_features,
    feature_map_start,
    patch_topk,
):
    patch_maps = []
    for layer_idx, patch_feature in enumerate(patch_features):
        if layer_idx < feature_map_start:
            continue
        normalized_patch_feature = _normalize_features(patch_feature)
        patch_tokens = normalized_patch_feature[:, 1:, :].squeeze(0)
        normal_scores = patch_tokens @ normal_feature
        abnormal_scores = patch_tokens @ abnormal_features.t()
        anomaly_scores = (abnormal_scores + 1 - normal_scores.unsqueeze(1)) / 2.0
        patch_maps.append(anomaly_scores)

    if not patch_maps:
        zeros = torch.zeros(abnormal_features.shape[0], device=abnormal_features.device)
        return zeros, zeros

    patch_scores = torch.cat(patch_maps, dim=0)
    topk_count = _resolve_topk_count(patch_scores.shape[0], patch_topk)
    topk_mean = patch_scores.topk(topk_count, dim=0).values.mean(dim=0)
    global_mean = patch_scores.mean(dim=0)
    return topk_mean, global_mean


def _stack_sample_tensor(samples, key):
    return torch.stack([sample[key] for sample in samples], dim=0).float()


def _upper_quantile(values, tail_ratio):
    tail_ratio = _normalize_ratio(tail_ratio)
    quantile = 1.0 - tail_ratio
    quantile = min(max(quantile, 0.0), 1.0)
    return torch.quantile(values.float(), quantile)


def _pearson_corr(x, y):
    if x.numel() < 2:
        return torch.tensor(1.0)
    x = x.float()
    y = y.float()
    x = x - x.mean()
    y = y - y.mean()
    denom = x.norm() * y.norm()
    if float(denom) <= 1e-12:
        return torch.tensor(1.0)
    return (x @ y) / denom


def estimate_perturbation_text_features(
    dataloader,
    clip_model,
    perturbation_banks,
    base_text_features,
    features_list,
    feature_map_start,
    dpam_layer,
    pseudo_normal_ratio=0.3,
    pseudo_anomaly_ratio=0.1,
    patch_topk=0.01,
    temperature=0.07,
    normal_penalty_weight=1.0,
    activation_penalty_weight=0.5,
    normal_tail_penalty_weight=1.0,
    normal_tail_ratio=0.1,
    locality_weight=0.5,
    instability_penalty_weight=0.0,
    min_corr=0.0,
    min_gain=0.0,
    base_min_sep=0.02,
    base_min_zgap=0.0,
    logger=None,
):
    if temperature <= 0:
        raise ValueError("temperature must be positive.")

    pseudo_normal_ratio = _normalize_ratio(pseudo_normal_ratio)
    pseudo_anomaly_ratio = _normalize_ratio(pseudo_anomaly_ratio)
    device = next(clip_model.parameters()).device
    normal_feature = _normalize_features(base_text_features[0, 0, :]).to(device)
    per_product_stats = {product_name: [] for product_name in perturbation_banks}

    with torch.no_grad():
        progress = tqdm(dataloader, desc="Estimating perturbation reliability", leave=False)
        for items in progress:
            image = items["img"].to(device)
            cls_name = items["cls_name"][0]
            bank = perturbation_banks[cls_name]
            abnormal_features = bank["abnormal_features"].to(device)

            image_features, patch_features = clip_model.encode_image(image, features_list, DPAM_layer=dpam_layer)
            image_feature = _normalize_features(image_features).squeeze(0)

            image_scores = _candidate_image_scores(
                image_feature=image_feature,
                normal_feature=normal_feature,
                abnormal_features=abnormal_features,
                temperature=temperature,
            )
            patch_topk_scores, patch_mean_scores = _candidate_patch_stats(
                patch_features=patch_features,
                normal_feature=normal_feature,
                abnormal_features=abnormal_features,
                feature_map_start=feature_map_start,
                patch_topk=patch_topk,
            )

            per_product_stats[cls_name].append(
                {
                    "base_score": float(image_scores[0].detach().cpu()),
                    "image_scores": image_scores.detach().cpu(),
                    "patch_topk_scores": patch_topk_scores.detach().cpu(),
                    "patch_mean_scores": patch_mean_scores.detach().cpu(),
                }
            )

    class_text_features = {}
    class_perturbation_stats = {}

    for cls_name, samples in per_product_stats.items():
        if not samples:
            continue

        samples = sorted(samples, key=lambda sample: sample["base_score"])
        total_count = len(samples)
        pseudo_normal_count = max(1, int(math.ceil(total_count * pseudo_normal_ratio)))
        pseudo_anomaly_count = max(1, int(math.ceil(total_count * pseudo_anomaly_ratio)))
        pseudo_normal_samples = samples[:pseudo_normal_count]
        pseudo_anomaly_samples = samples[-pseudo_anomaly_count:]

        image_scores = _stack_sample_tensor(samples, "image_scores")
        normal_scores = _stack_sample_tensor(pseudo_normal_samples, "image_scores")
        anomaly_scores = _stack_sample_tensor(pseudo_anomaly_samples, "image_scores")
        normal_patch_topk = _stack_sample_tensor(pseudo_normal_samples, "patch_topk_scores")
        normal_patch_mean = _stack_sample_tensor(pseudo_normal_samples, "patch_mean_scores")
        anomaly_patch_topk = _stack_sample_tensor(pseudo_anomaly_samples, "patch_topk_scores")
        anomaly_patch_mean = _stack_sample_tensor(pseudo_anomaly_samples, "patch_mean_scores")
        base_scores = image_scores[:, 0]

        base_sep = anomaly_scores[:, 0].mean() - normal_scores[:, 0].mean()
        base_normal_mean = normal_scores[:, 0].mean()
        base_normal_tail = _upper_quantile(normal_scores[:, 0], normal_tail_ratio)
        base_patch_mean = normal_patch_mean[:, 0].mean()
        base_patch_tail = _upper_quantile(normal_patch_topk[:, 0], normal_tail_ratio)
        base_locality = (anomaly_patch_topk[:, 0] - anomaly_patch_mean[:, 0]).mean()
        base_spread = normal_scores[:, 0].std(unbiased=False) + anomaly_scores[:, 0].std(unbiased=False)
        base_zgap = base_sep / base_spread.clamp_min(1e-6)
        base_trusted = float(base_sep) >= base_min_sep and float(base_zgap) >= base_min_zgap

        candidate_records = []
        reliabilities = []
        for candidate_idx, candidate in enumerate(perturbation_banks[cls_name]["candidates"]):
            sep = anomaly_scores[:, candidate_idx].mean() - normal_scores[:, candidate_idx].mean()
            sep_gain = sep - base_sep
            normal_penalty = torch.clamp(normal_scores[:, candidate_idx].mean() - base_normal_mean, min=0.0)
            normal_tail_penalty = torch.clamp(
                _upper_quantile(normal_scores[:, candidate_idx], normal_tail_ratio) - base_normal_tail,
                min=0.0,
            )
            activation_penalty = torch.clamp(
                normal_patch_mean[:, candidate_idx].mean() - base_patch_mean,
                min=0.0,
            )
            patch_tail_penalty = torch.clamp(
                _upper_quantile(normal_patch_topk[:, candidate_idx], normal_tail_ratio) - base_patch_tail,
                min=0.0,
            )
            locality_gain = (
                (anomaly_patch_topk[:, candidate_idx] - anomaly_patch_mean[:, candidate_idx]).mean()
                - base_locality
            )
            corr = _pearson_corr(image_scores[:, candidate_idx], base_scores)
            instability_penalty = torch.clamp(torch.tensor(min_corr) - corr, min=0.0)
            reliability = (
                sep_gain
                - normal_penalty_weight * normal_penalty
                - normal_tail_penalty_weight * normal_tail_penalty
                - activation_penalty_weight * activation_penalty
                - activation_penalty_weight * patch_tail_penalty
                + locality_weight * locality_gain
                - instability_penalty_weight * instability_penalty
            )
            reliabilities.append(reliability)
            candidate_records.append(
                {
                    "idx": candidate_idx,
                    "name": candidate["name"],
                    "reliability": float(reliability),
                    "sep_gain": float(sep_gain),
                    "normal_penalty": float(normal_penalty),
                    "normal_tail_penalty": float(normal_tail_penalty),
                    "activation_penalty": float(activation_penalty),
                    "patch_tail_penalty": float(patch_tail_penalty),
                    "locality_gain": float(locality_gain),
                    "corr": float(corr),
                }
            )

        reliability_tensor = torch.stack(reliabilities)
        selected_idx = int(torch.argmax(reliability_tensor).item())
        if selected_idx != 0 and (not base_trusted or float(reliability_tensor[selected_idx]) < min_gain):
            selected_idx = 0

        selected_candidate = perturbation_banks[cls_name]["candidates"][selected_idx]
        selected_abnormal = perturbation_banks[cls_name]["abnormal_features"][selected_idx].to(device)
        class_text_features[cls_name] = torch.stack([normal_feature, selected_abnormal], dim=0)

        candidate_records = sorted(candidate_records, key=lambda item: item["reliability"], reverse=True)
        class_perturbation_stats[cls_name] = {
            "selected_idx": selected_idx,
            "selected_name": selected_candidate["name"],
            "pseudo_normal_count": pseudo_normal_count,
            "pseudo_anomaly_count": pseudo_anomaly_count,
            "total_count": total_count,
            "base_sep": float(base_sep),
            "base_zgap": float(base_zgap),
            "base_trusted": base_trusted,
            "candidates": candidate_records,
        }

        if logger is not None:
            top_records = [
                (
                    item["name"],
                    round(item["reliability"], 6),
                    round(item["sep_gain"], 6),
                    round(item["normal_penalty"], 6),
                    round(item["normal_tail_penalty"], 6),
                    round(item["activation_penalty"], 6),
                    round(item["patch_tail_penalty"], 6),
                    round(item["locality_gain"], 6),
                    round(item["corr"], 4),
                )
                for item in candidate_records[:5]
            ]
            logger.info(
                "Perturbation[%s] pseudo-normal samples: %d/%d, pseudo-anomaly samples: %d/%d",
                cls_name,
                pseudo_normal_count,
                total_count,
                pseudo_anomaly_count,
                total_count,
            )
            logger.info(
                "Perturbation[%s] base trust: trusted=%s, sep=%.6f, zgap=%.6f",
                cls_name,
                base_trusted,
                float(base_sep),
                float(base_zgap),
            )
            logger.info(
                "Perturbation[%s] selected: %s (idx=%d, reliability=%.6f)",
                cls_name,
                selected_candidate["name"],
                selected_idx,
                float(reliability_tensor[selected_idx]),
            )
            logger.info(
                "Perturbation[%s] top candidates: %s",
                cls_name,
                top_records,
            )

    return class_text_features, class_perturbation_stats
