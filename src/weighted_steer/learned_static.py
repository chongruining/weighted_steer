"""Fit one norm-matched direction on both TruthfulQA A/B option orders."""

from random import Random

import torch
from torch.nn import functional as F

from .benchmarks import BENCHMARKS, TRUTHFULQA_AB, TRUTHFULQA_LAYER, examples_from_rows, truthfulqa_binary_prompt
from .data import file_digest, read_rows, select
from .model import model_for_artifact
from .steering import load_directions, save_directions


STATIC_EPOCHS = 5
STATIC_LEARNING_RATE = 2e-3
STATIC_BATCH_SIZE = 8
VALIDATION_STRENGTHS = (0.0, 0.5, 1.0, 2.0)


def binary_training_split(data_file, seed, limit, bank_groups):
    spec = BENCHMARKS[TRUTHFULQA_AB]
    examples = examples_from_rows(TRUTHFULQA_AB, read_rows(data_file))
    selected = select(examples, seed, limit, bank_groups,
                      bucket_range=spec.bucket_range("train"), exact_group_split=spec.exact_group_split)
    groups = list(dict.fromkeys(example.group for example in selected))
    if len(groups) < 2:
        raise ValueError("TruthfulQA A/B requires at least two groups for the training and development split.")
    validation_groups = set(groups[-max(1, round(len(groups) / 4)):])
    return ([item for item in selected if item.group not in validation_groups],
            [item for item in selected if item.group in validation_groups])


def paired_prefixes(model, examples, seed):
    pairs = []
    for example in examples:
        prompts = [truthfulqa_binary_prompt(example, seed, swap=swap) for swap in (False, True)]
        pairs.append([(model.prompt_ids(prompt), correct) for prompt, correct in prompts])
    return pairs


def fit_learned_static(args, bank, caa_path, output, *, epochs, learning_rate, strength, beta):
    training, validation = binary_training_split(args.data_file, args.seed, args.limit, bank["sample_groups"])
    metadata = {
        **bank, "version": 1, "unit_norm": False, "pairs": len(training),
        "fit_groups": sorted(set(bank["sample_groups"]) | {example.group for example in training + validation}),
        "training_groups": sorted({example.group for example in training}),
        "validation_groups": sorted({example.group for example in validation}),
        "validation_pairs": len(validation),
        "caa": {"path": str(caa_path), "sha256": file_digest(caa_path)},
        "objective": {"name": "binary_learned_static", "option_order": "both", "beta": beta,
                      "epochs": epochs, "learning_rate": learning_rate, "train_strength": strength},
    }
    if output.exists():
        _, saved = load_directions(output)
        if any(saved.get(key) != value for key, value in metadata.items() if key != "caa") or (
            saved.get("caa", {}).get("sha256") != metadata["caa"]["sha256"]
        ):
            raise ValueError(f"{output} is incompatible with this fit. Choose a different --artifact-dir.")
        return saved

    anchor, _ = load_directions(caa_path)
    layer = TRUTHFULQA_LAYER
    model = model_for_artifact(args, bank)
    model.model.requires_grad_(False).eval()
    train = paired_prefixes(model, training, args.seed)
    dev = [prefix for pair in paired_prefixes(model, validation, args.seed) for prefix in pair]
    answer_tokens = [model.answer_ids(option) for option in ("A", "B")]
    if any(len(ids) != 1 for ids in answer_tokens) or answer_tokens[0] == answer_tokens[1]:
        raise ValueError("Learned static fitting requires distinct single-token A/B labels.")
    option_ids = [ids[0] for ids in answer_tokens]
    anchor = anchor[layer].to(model.device)
    reference_norm = anchor.norm()
    if not reference_norm.isfinite() or reference_norm.item() == 0:
        raise ValueError("Learned static fitting requires a finite nonzero CAA direction.")
    parameter = torch.nn.Parameter(F.normalize(anchor, dim=0))
    optimizer = torch.optim.AdamW([parameter], lr=learning_rate, weight_decay=0.0)
    rng = Random(args.seed)
    indices = list(range(len(train)))

    @torch.no_grad()
    def validate(direction, weight):
        margins = torch.cat([
            model.binary_preference_margins(dev[i:i + 32], option_ids, vectors={layer: direction}, strength=weight)
            for i in range(0, len(dev), 32)
        ])
        hits = margins.reshape(-1, 2).gt(0)
        return hits.all(dim=1).sum().item(), hits.sum().item(), round(margins.mean().item(), 4)

    baseline = validate(anchor, 0.0)
    best_rank, best = None, None
    for epoch in range(1, epochs + 1):
        rng.shuffle(indices)
        for i in range(0, len(indices), STATIC_BATCH_SIZE):
            batch = [prefix for index in indices[i:i + STATIC_BATCH_SIZE] for prefix in train[index]]
            optimizer.zero_grad(set_to_none=True)
            direction = F.normalize(parameter, dim=0) * reference_norm
            margins = model.binary_preference_margins(batch, option_ids, vectors={layer: direction}, strength=strength)
            F.softplus(-beta * margins).mean().backward()
            grad_norm = torch.nn.utils.clip_grad_norm_([parameter], 1.0)
            if not grad_norm.isfinite():
                raise ValueError(f"Non-finite learned static gradient in epoch {epoch}.")
            optimizer.step()

        direction = (F.normalize(parameter.detach(), dim=0) * reference_norm).cpu()
        scores = {weight: validate(direction, weight) if weight else baseline for weight in VALIDATION_STRENGTHS}
        weight = max(scores, key=lambda value: (*scores[value], -value))
        rank = (*scores[weight], -weight, -epoch)
        if best_rank is None or rank > best_rank:
            best_rank, best = rank, (direction, epoch, weight, scores[weight][0])
        print(f"  Epoch {epoch}/{epochs} · development {scores[weight][0]}/{len(validation)} "
              f"correct in both orders · strength {weight:g}", flush=True)

    direction, epoch, weight, correct = best
    metadata.update(selected_epoch=epoch, strength=weight, validation_both_correct=correct)
    save_directions(output, {layer: direction}, metadata)
    return metadata
