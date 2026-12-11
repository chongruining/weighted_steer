"""Fit CAA, train Attention, or prepare both for local benchmarks."""

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from weighted_steer.attention import load_artifact, load_bank
from weighted_steer.benchmark_workflow import (
    add_benchmark_arguments, artifact_benchmark, artifact_paths, fitting_benchmark, learned_static_path,
    positive_float, positive_int,
)
from weighted_steer.benchmarks import (
    BENCHMARKS, TRUTHFULQA_AB, TRUTHFULQA_BENCHMARKS, TRUTHFULQA_EPOCHS, TRUTHFULQA_LAYER, TRUTHFULQA_MC,
)
from weighted_steer.data import file_digest
from weighted_steer.fitting import VALIDATION_PATIENCE, attention_objective, fit_bank_command, fit_data, train_attention_command
from weighted_steer.learned_static import STATIC_EPOCHS, STATIC_LEARNING_RATE, binary_training_split, fit_learned_static
from weighted_steer.steering import load_directions, save_directions


DEFAULT_MODEL = "/public_fast_storage/crn/models/Qwen2.5-7B-Instruct"
DTYPES = ("auto", "float32", "float16", "bfloat16")


def parser():
    command = argparse.ArgumentParser(description=__doc__)
    add_benchmark_arguments(command)
    command.add_argument("--model", default=DEFAULT_MODEL, help="model path or Hugging Face model ID")
    command.add_argument("--revision")
    command.add_argument("--dtype", choices=DTYPES, default="bfloat16")
    command.add_argument("--layers", nargs="+", type=int, default=[TRUTHFULQA_LAYER],
                         help=f"zero-based decoder layer indices (TruthfulQA uses only {TRUTHFULQA_LAYER})")
    command.add_argument("--seed", type=int, default=0)
    command.add_argument("--epochs", type=positive_int,
                         help="training epochs (Attention: 3; learned static: 5 by default)")
    command.add_argument("--learning-rate", type=positive_float,
                         help="learning rate (Attention: 1e-4; learned static: 2e-3 by default)")
    command.add_argument("--train-strength", type=positive_float, default=2.0, help="steering strength during training")
    command.add_argument("--beta", type=positive_float, help="scale of the preference margin in Attention loss")
    command.add_argument("--lambda-reg", type=positive_float, default=0.1, help="weight of the CAA anchor penalty")
    command.add_argument("--truthfulqa-negative", choices=("first", "hardest"), default="first",
                         help="for MC1/MC2, use the first wrong answer or the highest-scoring wrong answer")
    command.add_argument("--truthfulqa-ab", action="store_true",
                         help="legacy alias that replaces truthfulqa with truthfulqa-binary")
    command.add_argument("--fit-limit", type=positive_int, default=None,
                         help="cap examples separately for the bank and training, before any A/B augmentation")
    return command


def fit_caa(path, samples, log_prior, bank, bank_reference):
    if path.exists():
        directions, metadata = load_directions(path)
        if metadata.get("bank", {}).get("sha256") != bank_reference["sha256"] or directions.keys() != samples.keys():
            raise ValueError(f"{path} does not match {bank_reference['path']}. Choose a different --artifact-dir.")
    else:
        prior = log_prior.softmax(dim=0)
        directions = {layer: prior @ vectors for layer, vectors in samples.items()}
        save_directions(path, directions, {
            **bank, "version": 1, "unit_norm": False, "pairs": len(log_prior),
            "fit_groups": sorted(set(bank["sample_groups"])), "bank": bank_reference,
        })


def fit(args, benchmark):
    spec = BENCHMARKS[benchmark]
    compare = args.method == "compare"
    bank_path, caa_path, checkpoint_path = artifact_paths(args.artifact_dir, benchmark, compare=compare)
    options = argparse.Namespace(
        model=args.model, revision=args.revision, device=args.device, dtype=args.dtype,
        prompt_format="auto", benchmark=benchmark, data_file=args.data_dir / (spec.fit_file or spec.eval_file),
        dataset_revision=None, pairs_file=None, target=None, limit=args.fit_limit, seed=args.seed,
        layers=args.layers, all_fit_groups=False, output=bank_path,
    )
    bank_pairs, target, source = fit_data(options, reserve_training=True)
    options.target = target
    if not bank_path.exists() and (caa_path.exists() or checkpoint_path.exists()):
        raise ValueError(f"Missing {bank_path} for existing fit artifacts. Choose a different --artifact-dir.")
    if not bank_path.exists():
        print(f"{benchmark} · fitting sample bank", flush=True)
        fit_bank_command(options)

    samples, log_prior, bank = load_bank(bank_path)
    expected_bank = {
        "model": args.model, "layers": sorted(set(args.layers)), "seed": args.seed,
        "target": target, "sample_groups": [pair.group for pair in bank_pairs],
    }
    if spec.exact_group_split:
        expected_bank["group_split"] = spec.group_split_metadata()
    if args.dtype != "auto":
        expected_bank["dtype"] = f"torch.{args.dtype}"
    if (artifact_benchmark(bank) != benchmark
            or any(bank.get(key) != value for key, value in expected_bank.items())
            or (benchmark == TRUTHFULQA_AB and bank.get("binary_bank", "label") != "label")
            or bank["dataset"]["sha256"] != source["sha256"]):
        raise ValueError(f"{bank_path} is incompatible with this fit. Choose a different --artifact-dir.")
    if args.revision is not None and bank.get("revision") != args.revision:
        from transformers import AutoConfig

        config = AutoConfig.from_pretrained(args.model, revision=args.revision)
        if bank.get("revision") != (getattr(config, "_commit_hash", None) or args.revision):
            raise ValueError(f"{bank_path} uses a different model revision. Choose a different --artifact-dir.")
    bank_reference = {"path": str(bank_path), "sha256": file_digest(bank_path)}

    print(f"{benchmark} · bank {len(bank_pairs)} pairs\n  Bank {bank_path}", flush=True)
    if args.method != "attention":
        fit_caa(caa_path, samples, log_prior, bank, bank_reference)
        print(f"  CAA {caa_path}", flush=True)
    if args.method == "caa":
        return
    if args.method in ("learned-static", "compare"):
        output = learned_static_path(caa_path)
        metadata = fit_learned_static(options, bank, caa_path, output, epochs=args.epochs or STATIC_EPOCHS,
                                      learning_rate=(args.learning_rate if not compare else None) or STATIC_LEARNING_RATE,
                                      strength=args.train_strength, beta=args.beta or 1.0)
        print(f"  Learned static {output} · epoch {metadata['selected_epoch']} · "
              f"strength {metadata['strength']:g}", flush=True)
        if not compare:
            return

    training = argparse.Namespace(
        **{**vars(options), "output": checkpoint_path, "bank": bank_path},
        epochs=TRUTHFULQA_EPOCHS if benchmark in TRUTHFULQA_BENCHMARKS else args.epochs or 3,
        attention_dim=32, learning_rate=args.learning_rate or 1e-4, strength=args.train_strength,
        beta=args.beta or (1.0 if benchmark == TRUTHFULQA_AB else 0.1),
        lambda_reg=args.lambda_reg, reg_epsilon=1e-8,
        hardest_negative=benchmark == TRUTHFULQA_MC and args.truthfulqa_negative == "hardest",
    )
    binary_examples = None
    if compare:
        binary_examples, _ = binary_training_split(options.data_file, args.seed, args.fit_limit, bank["sample_groups"])
        training.option_order = "both"
        training_groups = sorted({example.group for example in binary_examples})
        pair_count = 2 * len(binary_examples)
    else:
        pairs, _, source = fit_data(training, excluded=bank["sample_groups"], attention_training=True)
        training_groups = sorted({pair.group for pair in pairs})
        pair_count = len(pairs)
    if not pair_count:
        raise ValueError(f"{benchmark} has no training pairs after excluding sample-bank groups.")
    validation_pairs = []
    if spec.validation_percent:
        validation_pairs, _, _ = fit_data(training, validation=True)
        if not validation_pairs:
            raise ValueError(f"{benchmark} has no validation pairs. Check the data and split seed.")
    if not checkpoint_path.exists():
        print(f"{benchmark} · training attention", flush=True)
        train_attention_command(training, binary_examples=binary_examples)

    _, checkpoint = load_artifact(checkpoint_path, "attention checkpoint")
    expected_checkpoint = {
        "training_target": target, "seed": args.seed, "pairs": pair_count,
        "training_groups": training_groups, "objective": attention_objective(training),
        "attention_dim": training.attention_dim, "learning_rate": training.learning_rate,
        "strength": training.strength,
    }
    if compare:
        expected_checkpoint["fit_limit"] = args.fit_limit
    epochs_run = len(checkpoint["loss_by_epoch"])
    valid_epochs = epochs_run == training.epochs and "early_stopping" not in checkpoint
    if validation_pairs:
        expected_checkpoint.update(validation_pairs=len(validation_pairs),
                                   validation_groups=sorted({pair.group for pair in validation_pairs}))
        early_stopping = checkpoint.get("early_stopping", {})
        valid_epochs = (early_stopping.get("max_epochs") == training.epochs
                        and early_stopping.get("patience") == VALIDATION_PATIENCE
                        and early_stopping.get("epochs_run") == epochs_run
                        and 1 <= early_stopping.get("best_epoch", 0) <= epochs_run <= training.epochs)
    if (artifact_benchmark(checkpoint) != benchmark
            or any(checkpoint.get(key) != value for key, value in expected_checkpoint.items())
            or checkpoint["bank"]["sha256"] != bank_reference["sha256"]
            or checkpoint["training_dataset"]["sha256"] != source["sha256"]
            or not valid_epochs):
        raise ValueError(f"{checkpoint_path} is incompatible with this fit. Choose a different --artifact-dir.")

    print(f"{benchmark} · Attention {pair_count} training pairs\n  Attention {checkpoint_path}", flush=True)


def main(argv=None):
    command = parser()
    args = command.parse_args(argv)
    sources = []
    for name in dict.fromkeys(args.benchmarks):
        if name == TRUTHFULQA_MC and args.truthfulqa_ab:
            name = TRUTHFULQA_AB
        source = fitting_benchmark(name)
        if source != name:
            print(f"{name} uses artifacts fitted on {source}.", flush=True)
        sources.append(source)
    if args.method in ("learned-static", "compare") and list(dict.fromkeys(sources)) != [TRUTHFULQA_AB]:
        command.error(f"--method {args.method} requires standalone truthfulqa-binary fitting.")
    if any(source in TRUTHFULQA_BENCHMARKS for source in sources):
        if set(args.layers) != {TRUTHFULQA_LAYER}:
            command.error(f"TruthfulQA requires --layers {TRUTHFULQA_LAYER}.")
        if args.method in ("attention", "both") and args.epochs not in (None, TRUTHFULQA_EPOCHS):
            command.error(f"TruthfulQA Attention requires --epochs {TRUTHFULQA_EPOCHS}.")
    try:
        for name in dict.fromkeys(sources):
            fit(args, name)
    except (OSError, ValueError) as error:
        print(f"{command.prog}: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
