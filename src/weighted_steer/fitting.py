"""Fit static directions, sample banks and attention checkpoints."""

import torch

from .attention import SampleAttention, load_bank, save_artifact, save_bank, train_attention, validation_rank
from .benchmark_workflow import artifact_benchmark
from .benchmarks import BENCHMARKS, TRUTHFULQA_AB, contrast, custom_contrasts, examples_from_rows, truthfulqa_binary_pair
from .data import file_digest, load_rows, read_rows, select
from .model import CausalModel, model_for_artifact, model_metadata
from .steering import fit_directions, save_directions


VALIDATION_PATIENCE = 3


def attention_objective(args):
    objective = {"name": "reference_relative_preference", "beta": args.beta, "lambda_reg": args.lambda_reg,
                 "epsilon": args.reg_epsilon, "reference": "unsteered_model", "anchor": "static_caa"}
    if getattr(args, "hardest_negative", False):
        objective["negative_selection"] = "highest_unsteered_score"
    if args.benchmark == TRUTHFULQA_AB:
        objective.update(name="binary_label_preference", reference="none",
                         option_order=getattr(args, "option_order", "single"))
    return objective


def fit_data(args, *, excluded=(), reserve_training=False, attention_training=False, validation=False):
    if args.pairs_file is not None:
        if args.data_file is not None or args.dataset_revision is not None:
            raise ValueError("--pairs-file supplies the fit data by itself.")
        pairs = custom_contrasts(read_rows(args.pairs_file))
        source = {"path": str(args.pairs_file), "sha256": file_digest(args.pairs_file)}
        return select(pairs, args.seed, args.limit, excluded), args.target or "custom", source

    spec = BENCHMARKS.get(args.benchmark)
    if spec is None:
        raise ValueError(f"Unknown benchmark {args.benchmark!r}.")
    targets = spec.targets
    if not targets:
        raise ValueError(f"{args.benchmark} supplies evaluation prompts. Fit on {spec.fit_source} or use --pairs-file.")
    target = args.target or targets[0]
    if target not in targets:
        raise ValueError(f"{args.benchmark} targets: {', '.join(targets)}.")
    rows, source = load_rows(spec.source, "fit", args.data_file, args.dataset_revision)
    examples = examples_from_rows(args.benchmark, rows, phase="fit")
    phase = "fit"
    if reserve_training:
        phase = "bank"
    elif validation:
        phase = "validation"
    elif attention_training:
        phase = "train"
    reserve_fit_groups = reserve_training and spec.bank_percent is None
    limit = None if reserve_fit_groups or validation else args.limit
    examples = select(examples, args.seed, limit, excluded, bucket_range=spec.bucket_range(phase),
                      exact_group_split=spec.exact_group_split)
    if reserve_fit_groups:
        groups = list(dict.fromkeys(example.group for example in examples))
        bank_groups = set(groups[:(len(groups) + 1) // 2])
        examples = [example for example in examples if example.group in bank_groups][:args.limit]
    binary = args.benchmark == TRUTHFULQA_AB
    attention_seed = args.seed if binary or attention_training or validation else None
    pairs = [contrast(example, args.benchmark, target, attention_seed=attention_seed) for example in examples]
    return pairs, target, source


def fit_layers(model, args):
    count = len(model.decoder_layers())
    layers = sorted(set(args.layers if args.layers is not None else [count // 2]))
    if any(layer < 0 or layer >= count for layer in layers):
        raise ValueError(f"Layer indices must be between 0 and {count - 1}.")
    return layers


def fit_command(args):
    pairs, target, source = fit_data(args)
    if not pairs:
        raise ValueError("No fit examples remain. Check the file, split seed and safety labels.")

    model = CausalModel(args.model, args.revision, args.device, args.dtype, args.prompt_format)
    layers = fit_layers(model, args)
    vectors = fit_directions(model, pairs, layers, args.unit_norm)
    metadata = {
        "version": 1, **model_metadata(model), "benchmark": args.benchmark, "target": target,
        "dataset": source, "seed": args.seed, "pairs": len(pairs), "layers": layers,
        "unit_norm": args.unit_norm, "fit_groups": sorted({pair.group for pair in pairs}),
    }
    save_directions(args.output, vectors, metadata)
    return {"output": str(args.output), "pairs": len(pairs), "layers": layers, "target": target}


def fit_bank_command(args):
    pairs, target, source = fit_data(args, reserve_training=not args.all_fit_groups)
    if len(pairs) < 2:
        raise ValueError("The attention bank requires at least two reference pairs.")
    model = CausalModel(args.model, args.revision, args.device, args.dtype, args.prompt_format)
    layers = fit_layers(model, args)
    metadata = {**model_metadata(model), "benchmark": args.benchmark, "target": target, "dataset": source,
                "seed": args.seed, "layers": layers}
    if args.pairs_file is None and not args.all_fit_groups:
        spec = BENCHMARKS[args.benchmark]
        if spec.exact_group_split:
            metadata["group_split"] = spec.group_split_metadata()
    save_bank(args.output, model, pairs, layers, metadata)
    return {"output": str(args.output), "pairs": len(pairs), "layers": layers, "target": target}


def train_attention_command(args, *, binary_examples=None):
    if args.output.resolve() == args.bank.resolve() or args.output.parent.resolve() == args.bank.parent.resolve():
        raise ValueError("Store the attention checkpoint in a separate directory from the sample bank.")
    bank_digest = file_digest(args.bank)
    vectors, prior, metadata = load_bank(args.bank)
    if args.target is None and args.pairs_file is None and artifact_benchmark(metadata) == args.benchmark:
        args.target = metadata["target"]
    if binary_examples is None:
        pairs, target, source = fit_data(args, excluded=metadata["sample_groups"], attention_training=True)
    else:
        pairs = [truthfulqa_binary_pair(example, attention_seed=args.seed, swap=swap)
                 for example in binary_examples for swap in (False, True)]
        target, source = args.target, metadata["dataset"]
    if not pairs:
        raise ValueError("No attention training pairs remain after excluding sample-bank groups.")

    validation_pairs = []
    if binary_examples is None and args.pairs_file is None and BENCHMARKS[args.benchmark].validation_percent:
        validation_pairs, _, _ = fit_data(args, validation=True)
        if not validation_pairs:
            raise ValueError(f"{args.benchmark} has no validation pairs. Check the data and split seed.")

    hardest_negative = getattr(args, "hardest_negative", False)
    model = model_for_artifact(args, metadata, score_batch_size=16 if hardest_negative else 1)
    if max(vectors) >= len(model.decoder_layers()):
        raise ValueError("The sample bank refers to decoder layers absent from the model.")
    torch.manual_seed(args.seed)
    attention = SampleAttention(vectors, prior, args.attention_dim).to(model.device)
    binary = args.benchmark == TRUTHFULQA_AB
    objective = attention_objective(args)
    history = train_attention(model, attention, pairs, epochs=args.epochs, learning_rate=args.learning_rate,
                              strength=args.strength, seed=args.seed, beta=args.beta,
                              lambda_reg=args.lambda_reg, epsilon=args.reg_epsilon,
                              validation_pairs=validation_pairs, patience=VALIDATION_PATIENCE,
                              hardest_negative=hardest_negative, reference_relative=not binary,
                              select_by_accuracy=binary and bool(validation_pairs))
    losses = [epoch["loss"] for epoch in history]
    checkpoint = {
        "version": 1, **model_metadata(model), "bank": {"path": str(args.bank), "sha256": bank_digest},
        "training_benchmark": args.benchmark, "training_groups": sorted({pair.group for pair in pairs}),
        "training_dataset": source, "training_target": target, "seed": args.seed, "pairs": len(pairs),
        "attention_dim": args.attention_dim, "strength": args.strength, "learning_rate": args.learning_rate,
        "objective": objective, "loss_by_epoch": losses, "epoch_metrics": history,
    }
    if binary_examples is not None:
        checkpoint["fit_limit"] = args.limit
    if validation_pairs:
        best_index = min(range(len(history)), key=lambda index: validation_rank(history[index]))
        checkpoint.update(
            validation_groups=sorted({pair.group for pair in validation_pairs}),
            validation_pairs=len(validation_pairs),
            early_stopping={"max_epochs": args.epochs, "patience": VALIDATION_PATIENCE,
                            "epochs_run": len(history), "best_epoch": best_index + 1,
                            "best_validation_loss": history[best_index]["validation_loss"]},
        )
        if binary:
            checkpoint["early_stopping"]["best_validation_accuracy"] = history[best_index]["validation_accuracy"]
    save_artifact(args.output, "attention checkpoint", attention.state_dict(), checkpoint)
    return {"output": str(args.output), "pairs": len(pairs), "layers": list(attention.layers),
            "loss_by_epoch": losses, "epoch_metrics": history}
