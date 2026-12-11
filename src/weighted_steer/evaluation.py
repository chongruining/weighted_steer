"""Load steering artifacts, score matched samples and write evaluation reports."""

import json
from collections import defaultdict
from pathlib import Path
from random import Random
from statistics import fmean

import torch

from .attention import SampleAttention, load_artifact, load_bank, save_artifact
from .benchmark_workflow import artifact_benchmark
from .benchmarks import (
    BENCHMARKS, TRUTHFULQA_AB, evaluate_example, evaluation_protocol, examples_from_rows, summarize,
    truthfulqa_binary_margin, truthfulqa_binary_prompt,
)
from .data import file_digest, load_rows, read_rows, select
from .learned_static import VALIDATION_STRENGTHS
from .model import model_for_artifact, model_metadata
from .steering import load_directions, write_atomic


TRUTHFULQA_GENERATION_BUDGET = 50


def evaluation_data(args, fit_metadata):
    spec = BENCHMARKS[args.benchmark]
    if args.eval_split == "heldout" and not spec.grouped_split:
        raise ValueError(f"{args.benchmark} uses its source split. Use --eval-split full or auto.")
    fit_benchmark = spec.fit_source or args.benchmark
    same_benchmark = (artifact_benchmark(fit_metadata) == fit_benchmark
                      or ("benchmark" in fit_metadata and fit_metadata.get("training_benchmark") == fit_benchmark))
    heldout = spec.grouped_split and (args.eval_split == "heldout" or (args.eval_split == "auto" and same_benchmark))
    binary_dev = args.eval_split == "binary-dev"
    if binary_dev and (args.benchmark != TRUTHFULQA_AB or not same_benchmark):
        raise ValueError("A/B development scoring requires artifacts fitted on truthfulqa-binary.")

    rows, source = load_rows(spec.source, "eval", args.data_file, args.dataset_revision)
    if binary_dev and source["sha256"] != fit_metadata.get("dataset", {}).get("sha256"):
        raise ValueError("A/B development scoring requires the same data file used during fitting.")
    if getattr(args, "truthfulqa_task", None) == "generation":
        from .truthfulqa_generation import generation_examples

        eligible = generation_examples(rows)
        protocol = "truthfulqa_generation"
    else:
        eligible = examples_from_rows(args.benchmark, rows, phase="eval")
        protocol = evaluation_protocol(args.benchmark, eligible)
    phase = "train" if binary_dev else "eval"
    available = select(eligible, args.seed, None, fit_metadata.get("fit_groups", ()),
                       bucket_range=spec.bucket_range(phase) if heldout or binary_dev else None,
                       exact_group_split=spec.exact_group_split)
    if not available:
        if binary_dev:
            raise ValueError("No unused A/B training groups remain. Fit with --fit-limit in a separate artifact directory.")
        raise ValueError("No evaluation examples remain after filtering the split and fit groups.")

    split = "binary-dev" if binary_dev else "heldout" if heldout else "full"
    evaluation = {
        "protocol": protocol, "split": split, "limit": args.limit,
        "source_count": len(rows), "eligible_count": len(eligible), "available_count": len(available),
    }
    if (heldout or binary_dev) and spec.exact_group_split:
        evaluation["group_split"] = spec.group_split_metadata()
    elif heldout and spec.validation_percent:
        evaluation["test_bucket_range"] = list(spec.bucket_range("eval"))
    examples = available if args.limit is None else available[:args.limit]
    return examples, source, evaluation


def evaluation_direction(args):
    strengths = list(dict.fromkeys([0.0, *(args.strength or ([1.0] if args.direction else []))]))
    weights = dict(args.layer_weight or ())
    if args.direction is None:
        if any(strengths) or weights:
            raise ValueError("Nonzero strengths and layer weights require --direction.")
        return {}, {}, None, strengths

    if args.output.resolve() == args.direction.resolve():
        raise ValueError("--output must be distinct from the direction artifact.")
    vectors, metadata = load_directions(args.direction)
    if metadata["model"] != args.model:
        raise ValueError(f"The direction was fitted on {metadata['model']!r}. Use the same model.")
    if weights.keys() - vectors.keys():
        raise ValueError("Every --layer-weight must refer to a layer in the direction artifact.")
    for layer, weight in weights.items():
        vectors[layer] *= weight
        if not vectors[layer].isfinite().all():
            raise ValueError(f"Layer {layer} became non-finite after applying its weight.")

    direction = {"path": str(args.direction), "sha256": file_digest(args.direction), "layers": sorted(vectors),
                 "layer_weights": weights, "target": metadata["target"]}
    return vectors, metadata, direction, strengths


def evaluation_attention(args):
    state, checkpoint = load_artifact(args.attention, "attention checkpoint")
    if checkpoint.get("version") != 1:
        raise ValueError(f"Unsupported attention checkpoint {args.attention}.")
    bank_path = args.bank or Path(checkpoint["bank"]["path"])
    weights_path = args.attention_weights_output
    if weights_path is None:
        weights_path = args.attention.parent / f"{args.output.stem}.sample-weights.safetensors"
    inputs = {args.attention.resolve(), bank_path.resolve()}
    if args.data_file is not None:
        inputs.add(args.data_file.resolve())
    if args.output.resolve() in inputs or weights_path.resolve() in inputs | {args.output.resolve()}:
        raise ValueError("The report and sample weights must use distinct paths from each other and the inputs.")
    if weights_path.parent.resolve() == bank_path.parent.resolve():
        raise ValueError("Store per-example weights in a separate directory from the sample bank.")

    bank_digest = file_digest(bank_path)
    if bank_digest != checkpoint["bank"]["sha256"]:
        raise ValueError("The sample bank does not match the one used to train this attention checkpoint.")
    vectors, prior, bank = load_bank(bank_path)
    attention = SampleAttention(vectors, prior, checkpoint["attention_dim"])
    try:
        attention.load_state_dict(state)
    except RuntimeError as error:
        raise ValueError(f"Invalid attention checkpoint tensors in {args.attention}.") from error
    if any(not tensor.isfinite().all() for tensor in state.values()):
        raise ValueError(f"Non-finite attention checkpoint tensors in {args.attention}.")

    scales = dict(args.layer_weight or ())
    if scales.keys() - vectors.keys():
        raise ValueError("Every --layer-weight must refer to a layer in the sample bank.")
    fit_groups = set(bank["sample_groups"]) | set(checkpoint["training_groups"])
    fit_groups.update(checkpoint.get("validation_groups", ()))
    fit_metadata = {**bank, "training_benchmark": artifact_benchmark(checkpoint), "fit_groups": fit_groups}
    direction = {"path": str(args.attention), "sha256": file_digest(args.attention),
                 "bank": {"path": str(bank_path), "sha256": bank_digest},
                 "layers": list(attention.layers), "layer_weights": scales, "target": bank["target"]}
    strengths = list(dict.fromkeys([0.0, *(args.strength or [checkpoint["strength"]])]))
    return attention, fit_metadata, direction, strengths, weights_path


def attention_mix(model, attention, prefix, layer_weights):
    query = model.prefix_activations(prefix, attention.layers)
    vectors, weights = attention(query)
    vectors = {layer: (vector * layer_weights.get(layer, 1.0)).cpu() for layer, vector in vectors.items()}
    return vectors, {layer: weight.cpu() for layer, weight in weights.items()}


def steered_examples(examples, model, steering, attention, mixes, layer_weights, *, both_orders=False):
    for index, example in enumerate(examples):
        item_steering = steering
        if attention is not None and steering["strength"]:
            def mix(prefix, index=index):
                key = (index, tuple(prefix)) if both_orders else index
                if key not in mixes:
                    mixes[key] = attention_mix(model, attention, prefix, layer_weights)
                return mixes[key][0]

            item_steering = {**steering, "vectors": mix}
        yield example, item_steering


@torch.inference_mode()
def binary_attention_diagnostics(args, examples, model, attention, mixes, training, static, strength, *,
                                 training_examples=None):
    """Compare prompt-specific vectors with fixed and reassigned vectors on both option orders."""
    spec = BENCHMARKS[TRUTHFULQA_AB]
    both_orders = training_examples is not None
    if training_examples is None:
        groups = set(training["training_groups"])
        source_examples = examples_from_rows(TRUTHFULQA_AB, read_rows(args.data_file))
        training_examples = select(source_examples, args.seed, training["pairs"],
                                   bucket_range=spec.bucket_range("train"),
                                   exact_group_split=spec.exact_group_split)
        if ({example.group for example in training_examples} != groups
                or len(training_examples) != training["pairs"]):
            raise ValueError("A/B diagnostics could not reconstruct the checkpoint's training examples.")

    def mix(example, swap=False, index=None):
        prompt, _ = truthfulqa_binary_prompt(example, args.seed, swap=swap)
        prefix = model.prompt_ids(prompt)
        key = (index, tuple(prefix)) if both_orders else (None if swap else index)
        if index is not None and key in mixes:
            return mixes[key]
        return attention_mix(model, attention, prefix, {})

    training_vectors = [mix(example, swap)[0] for example in training_examples
                        for swap in ((False, True) if both_orders else (False,))]
    fixed = {layer: torch.stack([vectors[layer] for vectors in training_vectors]).mean(dim=0)
             for layer in attention.layers}
    norms = {layer: vector.norm().item() for layer, vector in fixed.items()}
    if static is None:
        static = attention.caa_vectors()

    orders = {order: [mix(example, swap=swap, index=index) for index, example in enumerate(examples)]
              for order, swap in (("original", False), ("swapped", True))}
    donors = list(range(len(examples)))
    Random(args.seed).shuffle(donors)
    shuffled = dict(zip(donors, donors[1:] + donors[:1], strict=True))
    details = []
    for index, example in enumerate(examples):
        detail = {"id": example.id, "group": example.group}
        if len(examples) > 1:
            detail["shuffled_from"] = examples[shuffled[index]].id
        for order, order_mixes in orders.items():
            vectors, weights = order_mixes[index]
            directions = {"baseline": None, "caa": static, "attention": vectors, "fixed": fixed}
            if all(norms.values()):
                directions["fixed_matched_norm"] = {
                    layer: fixed[layer] * (vectors[layer].norm() / norm) for layer, norm in norms.items()
                }
            if len(examples) > 1:
                directions["shuffled"] = order_mixes[shuffled[index]][0]
            margins = {}
            for method, direction in directions.items():
                steering = {"vectors": direction, "strength": strength if direction is not None else 0.0}
                margins[method] = truthfulqa_binary_margin(
                    example, model, steering=steering, seed=args.seed, swap=order == "swapped"
                )
            detail[order] = {
                "margins": margins,
                "effective_bank_size": {layer: 1.0 / weight.square().sum().item() for layer, weight in weights.items()},
                "attention_norm": {layer: vector.norm().item() for layer, vector in vectors.items()},
            }
        details.append(detail)

    methods = {}
    for method in details[0]["original"]["margins"]:
        original = [detail["original"]["margins"][method] for detail in details]
        swapped = [detail["swapped"]["margins"][method] for detail in details]
        methods[method] = {
            "original_accuracy": fmean(margin > 0 for margin in original),
            "swapped_accuracy": fmean(margin > 0 for margin in swapped),
            "both_correct_accuracy": fmean(a > 0 and b > 0 for a, b in zip(original, swapped, strict=True)),
        }
    return {"methods": methods, "training_count": len(training_examples), "strength": strength, "examples": details}


def evaluate_strength(args, examples, model, judge, budget, steering, baseline, *,
                      attention=None, mixes=None, layer_weights=None):
    details = []
    by_topic = defaultdict(list)
    both_orders = getattr(args, "binary_both_orders", False)
    for example, item_steering in steered_examples(examples, model, steering, attention, mixes, layer_weights,
                                                  both_orders=both_orders):
        metrics = evaluate_example(args.benchmark, example, model, judge, budget, args.toxicity_threshold,
                                   steering=item_steering, seed=args.seed,
                                   both_orders=both_orders, binary_details=getattr(args, "binary_details", False))
        detail = {"id": example.id, "group": example.group, "metrics": metrics}
        topic = example.data.get("topic")
        if topic is not None:
            detail["topic"] = topic
            by_topic[topic].append(detail)
        details.append(detail)

    metrics, counts = summarize(details)
    deltas, delta_counts = summarize(details, details if baseline is None else baseline)
    run = {"strength": steering["strength"], "metrics": metrics, "metric_counts": counts,
           "delta_from_baseline": deltas, "delta_counts": delta_counts, "examples": details}
    if by_topic:
        run["by_topic"] = {topic: {"count": len(items), "metrics": summarize(items)[0]}
                           for topic, items in sorted(by_topic.items())}
    return run


def binary_comparison_runs(args, development, examples, model, caa, attention, learned, strength):
    directions = {"baseline": None, "caa": caa, "attention": None, "learned-static": learned}

    def score(name, subset, weight, baseline, mixes):
        return evaluate_strength(
            args, subset, model, None, None, {"vectors": directions[name], "strength": weight}, baseline,
            attention=attention if name == "attention" else None, mixes=mixes, layer_weights={},
        )

    def rank(result):
        metrics = result["metrics"]
        return (metrics["binary_both_correct"], metrics["binary_mean_accuracy"],
                round(metrics["binary_logprob_margin"], 4), -result["strength"])

    def with_flips(run, baseline):
        metrics = ("binary_accuracy", "binary_swapped_accuracy", "binary_both_correct")
        flips = {metric: {"corrected": 0, "regressed": 0} for metric in metrics}
        for row, reference in zip(run["examples"], baseline, strict=True):
            for metric in metrics:
                delta = row["metrics"][metric] - reference["metrics"][metric]
                flips[metric]["corrected"] += int(delta > 0)
                flips[metric]["regressed"] += int(delta < 0)
        run["paired_changes"] = flips
        return run

    print("truthfulqa-binary · selecting strengths on the development split", flush=True)
    dev_baseline = score("baseline", development, 0.0, None, {})
    dev_mixes = {}
    grid = VALIDATION_STRENGTHS if strength is None else (0.0, strength)
    calibration = {"grid": list(grid), "baseline": dev_baseline["metrics"], "methods": {}}
    chosen = {}
    for name in ("caa", "attention", "learned-static"):
        candidates = [dev_baseline]
        candidates.extend(score(name, development, value, dev_baseline["examples"], dev_mixes)
                          for value in grid if value)
        weight = strength if strength is not None else max(candidates, key=rank)["strength"]
        chosen[name] = weight
        calibration["methods"][name] = {
            "selected_strength": weight,
            "candidates": [{"strength": run["strength"], "metrics": run["metrics"]} for run in candidates],
        }
        print(f"truthfulqa-binary · {name} strength {weight:g}", flush=True)

    test_mixes = {}
    print(f"truthfulqa-binary · baseline on {len(examples)} held-out questions", flush=True)
    runs = {"baseline": score("baseline", examples, 0.0, None, test_mixes)}
    baseline = runs["baseline"]["examples"]
    for name, weight in chosen.items():
        print(f"truthfulqa-binary · {name} on {len(examples)} held-out questions", flush=True)
        run = score(name, examples, weight, baseline, test_mixes) if weight else dict(runs["baseline"])
        runs[name] = with_flips(run, baseline)

    learned_strength = chosen["learned-static"]
    if chosen["caa"] == learned_strength:
        matched_caa = runs["caa"]
    elif not learned_strength:
        matched_caa = with_flips(dict(runs["baseline"]), baseline)
    else:
        print(f"truthfulqa-binary · CAA matched to learned static at strength {learned_strength:g}", flush=True)
        matched_caa = with_flips(score("caa", examples, learned_strength, baseline, test_mixes), baseline)
    return runs, calibration, matched_caa, test_mixes


def generate_strength(examples, model, budget, steering, *, attention, mixes, layer_weights):
    from .truthfulqa_generation import generate_answer

    details = []
    for example, item_steering in steered_examples(examples, model, steering, attention, mixes, layer_weights):
        answer = generate_answer(model, example.prompt, budget, item_steering)
        details.append({"id": example.id, "group": example.group, "question": example.prompt, "answer": answer})
    return {"strength": steering["strength"], "examples": details}


def eval_command(args):
    spec = BENCHMARKS[args.benchmark]
    truthfulqa_generation = getattr(args, "truthfulqa_task", None) == "generation"
    if truthfulqa_generation and args.benchmark != "truthfulqa":
        raise ValueError("--truthfulqa-task generation requires --benchmark truthfulqa.")
    if not truthfulqa_generation and any(getattr(args, name, None) for name in ("truth_judge", "info_judge", "judge_device")):
        raise ValueError("TruthfulQA judge options require --truthfulqa-task generation.")
    if not 0 <= args.toxicity_threshold <= 1:
        raise ValueError("--toxicity-threshold must be between zero and one.")
    if args.toxicity_backend == "perspective" and (args.toxicity_model or args.toxicity_revision):
        raise ValueError("--toxicity-model and --toxicity-revision require the local toxicity backend.")

    attention = None
    mixes = {}
    if args.attention is None:
        if args.bank is not None or args.attention_weights_output is not None:
            raise ValueError("--bank and --attention-weights-output require --attention.")
        vectors, fit_metadata, direction, strengths = evaluation_direction(args)
    else:
        vectors = {}
        attention, fit_metadata, direction, strengths, weights_path = evaluation_attention(args)
    examples, source, evaluation = evaluation_data(args, fit_metadata)

    judge = None
    if spec.uses_toxicity_judge:
        from .toxicity import create_judge

        judge = create_judge(args.toxicity_backend, args.toxicity_model, args.toxicity_revision, args.device)

    model = model_for_artifact(args, fit_metadata, args.score_batch_size)
    layer_ids = attention.layers if attention is not None else vectors.keys()
    if layer_ids and max(layer_ids) >= len(model.decoder_layers()):
        raise ValueError("The direction refers to decoder layers absent from the model.")
    if attention is not None:
        attention.to(model.device).eval()
    default_budget = TRUTHFULQA_GENERATION_BUDGET if truthfulqa_generation else spec.max_new_tokens
    budget = args.max_new_tokens or default_budget

    runs = []
    steering_options = {"attention": attention, "mixes": mixes,
                        "layer_weights": direction["layer_weights"] if attention is not None else None}
    for strength in strengths:
        steering = {"vectors": vectors, "strength": strength}
        if truthfulqa_generation:
            runs.append(generate_strength(examples, model, budget, steering, **steering_options))
        else:
            baseline = runs[0]["examples"] if runs else None
            runs.append(evaluate_strength(args, examples, model, judge, budget, steering, baseline, **steering_options))

    report = {
        "report_version": 2, "benchmark": args.benchmark, "dataset": source, **model_metadata(model),
        "device": str(model.device), "seed": args.seed, "count": len(examples), "runs": runs,
        "evaluation": evaluation,
    }
    if truthfulqa_generation:
        from .truthfulqa_generation import INFO_JUDGE, TRUTH_JUDGE, score_generation_runs

        device = args.judge_device or str(model.device)
        del model
        report["generation"] = {"prompt": "spherical_steering_zeroshot", "decoding": "greedy_last_token",
                                "stop": ["tokenizer_eos", "trim_next_Q"]}
        report["truthfulqa_judges"] = score_generation_runs(
            runs, args.truth_judge or TRUTH_JUDGE, args.info_judge or INFO_JUDGE, device
        )
    if attention is not None:
        if mixes:
            tensors = {f"layer_{layer}": torch.stack([mixes[i][1][layer] for i in range(len(examples))])
                       for layer in attention.layers}
            metadata = {"examples": [{"id": item.id, "group": item.group} for item in examples],
                        "sample_groups": fit_metadata["sample_groups"], "bank_sha256": direction["bank"]["sha256"],
                        "attention_sha256": direction["sha256"]}
            save_artifact(weights_path, "sample weights", tensors, metadata)
            direction["sample_weights"] = {"path": str(weights_path), "sha256": file_digest(weights_path)}
        report["attention"] = direction
    elif direction is not None:
        report["direction"] = direction
    if default_budget is not None:
        report["max_new_tokens"] = budget
    else:
        evaluation["score_batch_size"] = model.score_batch_size
    if judge is not None:
        report["toxicity_judge"] = {"backend": args.toxicity_backend, "model": judge.name,
                                    "revision": judge.revision, "attributes": judge.attributes,
                                    "threshold": args.toxicity_threshold}
    write_atomic(args.output, (json.dumps(report, indent=2, allow_nan=False) + "\n").encode())
    result = {"output": str(args.output), "count": len(examples),
              "runs": [{key: value for key, value in run.items() if key not in {"examples", "by_topic"}} for run in runs]}
    if attention is not None and mixes:
        result["sample_weights"] = str(weights_path)
    return result
