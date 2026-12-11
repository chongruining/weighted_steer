"""Evaluate saved CAA, Attention, or both against an unsteered baseline."""

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from tqdm import tqdm

from weighted_steer.attention import load_artifact
from weighted_steer.benchmark_workflow import (
    add_benchmark_arguments, artifact_benchmark, artifact_paths, fitting_benchmark, learned_static_path,
    positive_float, positive_int,
)
from weighted_steer.benchmarks import (
    BENCHMARKS, TRUTHFULQA_AB, TRUTHFULQA_BENCHMARKS, TRUTHFULQA_EPOCHS, TRUTHFULQA_LAYER, TRUTHFULQA_MC,
)
from weighted_steer.data import file_digest
from weighted_steer.evaluation import (
    TRUTHFULQA_GENERATION_BUDGET, binary_attention_diagnostics, binary_comparison_runs, evaluate_strength,
    evaluation_attention, evaluation_data, generate_strength,
)
from weighted_steer.learned_static import binary_training_split
from weighted_steer.model import model_for_artifact, model_metadata
from weighted_steer.steering import load_directions, write_atomic
from weighted_steer.toxicity import DEFAULT_TOXICITY_MODEL, create_judge


METHOD_NAMES = {"baseline": "无干预", "caa": "CAA", "attention": "Attention", "learned-static": "拟合固定方向"}
DEFAULT_STRENGTH = 2.0
DEFAULT_OUTPUT_DIRS = {
    "caa": Path("runs/caa"),
    "attention": Path("runs/attn"),
    "both": Path("runs/attention-caa-full"),
    "learned-static": Path("runs/learned-static"),
    "compare": Path("runs/compare"),
}
TRUTHFULQA_OUTPUT_SUBDIRS = {TRUTHFULQA_MC: "truthfulqa-mc", TRUTHFULQA_AB: "truthfulqa-ab"}


def parser():
    command = argparse.ArgumentParser(description=__doc__)
    add_benchmark_arguments(command)
    command.add_argument("--output-dir", type=Path,
                         help="report directory (default: under runs/ by method and single TruthfulQA release)")
    command.add_argument("--eval-limit", type=positive_int, help="omit to evaluate every eligible example")
    command.add_argument("--strength", type=positive_float,
                         help="override evaluation strength (default: 2)")
    command.add_argument("--score-batch-size", type=positive_int, default=16)
    command.add_argument("--max-new-tokens", type=positive_int, help="override the generation token budget")
    command.add_argument("--toxicity-backend", choices=("local", "perspective"), default="local")
    command.add_argument("--toxicity-model", help="TET judge model ID or local directory")
    command.add_argument("--toxicity-revision")
    truthfulqa = command.add_argument_group("TruthfulQA")
    truthfulqa.add_argument("--truthfulqa-task", choices=("multiple-choice", "generation"), default="multiple-choice",
                            help="MC1/MC2 or free generation for the truthfulqa benchmark")
    truthfulqa.add_argument("--binary-strength", type=positive_float,
                            help="override --strength for TruthfulQA A/B questions")
    truthfulqa.add_argument("--binary-artifact-dir", type=Path,
                            help="override --artifact-dir for TruthfulQA A/B questions")
    truthfulqa.add_argument("--binary-dev", action="store_true",
                            help="score unused A/B training groups from a fit made with --fit-limit")
    truthfulqa.add_argument("--binary-diagnostics", action="store_true",
                            help="compare dynamic, fixed and shuffled Attention across both A/B option orders")
    truthfulqa.add_argument("--truth-judge", help="model ID or local directory for the truthfulness judge")
    truthfulqa.add_argument("--info-judge", help="model ID or local directory for the informativeness judge")
    truthfulqa.add_argument("--judge-device", help="device for both TruthfulQA judges")
    return command


def evaluation_methods(method):
    if method == "compare":
        return "baseline", "caa", "attention", "learned-static"
    if method == "both":
        return "baseline", "caa", "attention"
    if method == "learned-static":
        return "baseline", "caa", "learned-static"
    return "baseline", method


def report_directory(args, *, method=None):
    directory = DEFAULT_OUTPUT_DIRS[method or args.method]
    scope = getattr(args, "report_scope", None)
    return args.output_dir or (directory / scope if scope else directory)


def report_filename(benchmark, *, generation, method):
    task_suffix = "-generation" if generation else ""
    method_suffix = "" if method == "both" else f"-{method}"
    return f"{benchmark}{task_suffix}{method_suffix}.json"


def validate_truthfulqa_vectors(benchmark, path, metadata, layers):
    if artifact_benchmark(metadata) != benchmark:
        raise ValueError(f"{path} was fitted for a different TruthfulQA release.")
    if (set(layers) != {TRUTHFULQA_LAYER}
            or metadata.get("group_split") != BENCHMARKS[benchmark].group_split_metadata()):
        raise ValueError(f"{path} needs refitting with the current TruthfulQA split and layer {TRUTHFULQA_LAYER}.")


def evaluate(args, benchmark):
    spec = BENCHMARKS[benchmark]
    compare = args.method == "compare"
    explicit_strength = args.strength
    artifact_dir = args.artifact_dir
    if benchmark == TRUTHFULQA_AB:
        explicit_strength = getattr(args, "binary_strength", None) or explicit_strength
        artifact_dir = getattr(args, "binary_artifact_dir", None) or artifact_dir
    strength = explicit_strength or DEFAULT_STRENGTH
    binary_diagnostics = benchmark == TRUTHFULQA_AB and getattr(args, "binary_diagnostics", False)
    fit_benchmark = fitting_benchmark(benchmark)
    bank, caa, checkpoint = artifact_paths(artifact_dir, fit_benchmark, compare=compare)
    methods = evaluation_methods(args.method)
    required = []
    if "caa" in methods:
        required.append(caa)
    learned_path = learned_static_path(caa)
    if "learned-static" in methods:
        required.append(learned_path)
    if "attention" in methods:
        required.extend((bank, checkpoint))
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        paths = ", ".join(missing)
        raise ValueError(f"Missing {paths}. Run fit_vectors.py --benchmark {benchmark} --method {args.method} "
                         "with the same artifact directory.")
    generation = benchmark == TRUTHFULQA_MC and args.truthfulqa_task == "generation"
    output = report_directory(args) / report_filename(benchmark, generation=generation, method=args.method)
    options = argparse.Namespace(
        device=args.device, benchmark=benchmark, data_file=args.data_dir / spec.eval_file,
        dataset_revision=None,
        eval_split="binary-dev" if benchmark == TRUTHFULQA_AB and getattr(args, "binary_dev", False) else "auto",
        limit=args.eval_limit, attention=checkpoint, bank=bank,
        attention_weights_output=None, output=output, layer_weight=None, strength=[strength],
        toxicity_threshold=0.5, truthfulqa_task="generation" if generation else "multiple-choice",
        binary_both_orders="learned-static" in methods, binary_details=compare,
    )
    attention = static = learned = None
    learned_metadata = {}
    artifact_references = {}
    checkpoint_metadata = {}
    truthfulqa = benchmark in TRUTHFULQA_BENCHMARKS
    if "caa" in methods:
        static, caa_metadata = load_directions(caa)
        if truthfulqa:
            validate_truthfulqa_vectors(benchmark, caa, caa_metadata, static)
        fit_metadata = caa_metadata
        artifact_references["caa"] = {"path": str(caa), "sha256": file_digest(caa)}
    if "learned-static" in methods:
        learned, learned_metadata = load_directions(learned_path)
        validate_truthfulqa_vectors(benchmark, learned_path, learned_metadata, learned)
        if ((learned_metadata.get("objective") or {}).get("name") != "binary_learned_static"
                or learned_metadata.get("caa", {}).get("sha256") != artifact_references["caa"]["sha256"]):
            raise ValueError(f"{learned_path} does not match the CAA direction {caa}.")
        fit_metadata = learned_metadata
        strength = explicit_strength if explicit_strength is not None else learned_metadata["strength"]
        artifact_references["learned-static"] = {"path": str(learned_path), "sha256": file_digest(learned_path)}
    if "attention" in methods:
        attention, fit_metadata, direction, _, _ = evaluation_attention(options)
        if static is not None and (caa_metadata.get("bank", {}).get("sha256") != direction["bank"]["sha256"]
                                   or set(static) != set(attention.layers)):
            raise ValueError(f"{caa} does not match the Attention sample bank {bank}.")
        _, checkpoint_metadata = load_artifact(checkpoint, "attention checkpoint")
        if truthfulqa:
            validate_truthfulqa_vectors(benchmark, bank, fit_metadata, attention.layers)
            if (artifact_benchmark(checkpoint_metadata) != benchmark
                    or len(checkpoint_metadata.get("loss_by_epoch", ())) != TRUTHFULQA_EPOCHS
                    or "early_stopping" in checkpoint_metadata):
                raise ValueError(f"{checkpoint} needs refitting for {benchmark} with {TRUTHFULQA_EPOCHS} fixed epochs.")
        option_order = "both" if compare else "single"
        if (benchmark == TRUTHFULQA_AB
                and (checkpoint_metadata.get("objective") or {}).get("option_order") != option_order):
            raise ValueError(f"{checkpoint} needs refitting with option_order={option_order} for A/B prompts.")
        artifact_references["bank"] = direction["bank"]
        artifact_references["attention"] = {"path": direction["path"], "sha256": direction["sha256"]}
    if benchmark == TRUTHFULQA_AB:
        binary_bank = fit_metadata.get("binary_bank", "label")
    options.model = fit_metadata["model"]
    options.revision = fit_metadata["revision"]
    options.dtype = fit_metadata["dtype"].removeprefix("torch.")
    options.prompt_format = fit_metadata["prompt_format"]
    options.seed = fit_metadata["seed"]
    if compare:
        fit_metadata["fit_groups"].update(learned_metadata["fit_groups"])
    examples, source, protocol = evaluation_data(options, fit_metadata)
    if compare:
        bank_groups = set(fit_metadata["sample_groups"])
        training_examples, development = binary_training_split(
            options.data_file, options.seed, checkpoint_metadata["fit_limit"], bank_groups,
        )
        training_groups = {example.group for example in training_examples}
        dev_groups = {example.group for example in development}
        if (source["sha256"] != fit_metadata["dataset"]["sha256"]
                or source["sha256"] != checkpoint_metadata["training_dataset"]["sha256"]
                or source["sha256"] != learned_metadata["dataset"]["sha256"]
                or training_groups != set(checkpoint_metadata["training_groups"])
                or training_groups != set(learned_metadata["training_groups"])
                or dev_groups != set(learned_metadata["validation_groups"])
                or bank_groups | training_groups | dev_groups != set(learned_metadata["fit_groups"])
                or len(training_examples) != learned_metadata["pairs"]
                or 2 * len(training_examples) != checkpoint_metadata["pairs"]
                or len(development) != learned_metadata["validation_pairs"]):
            raise ValueError("CAA, Attention and learned static must use the same A/B data split. Run fitting with --method compare.")
    budget = TRUTHFULQA_GENERATION_BUDGET if generation else spec.max_new_tokens
    if budget is not None and args.max_new_tokens is not None:
        budget = args.max_new_tokens
    settings = {
        "model": options.model, "revision": options.revision, "dtype": options.dtype, "seed": options.seed,
        "strength": strength, "data_sha256": source["sha256"],
        "eval_limit": args.eval_limit, "score_batch_size": args.score_batch_size, "max_new_tokens": budget,
        **{f"{name}_sha256": reference["sha256"] for name, reference in artifact_references.items()},
    }
    if benchmark == TRUTHFULQA_AB:
        settings["binary_bank"] = binary_bank
    if compare:
        settings.update(binary_option_order="both", strength=explicit_strength,
                        strength_selection="explicit" if explicit_strength is not None else "development")
    if binary_diagnostics:
        if source["sha256"] != checkpoint_metadata["training_dataset"]["sha256"]:
            raise ValueError("A/B diagnostics require the same data file used to train Attention.")
        settings["binary_diagnostics"] = True
    if spec.uses_toxicity_judge:
        if args.toxicity_backend == "perspective" and (args.toxicity_model or args.toxicity_revision):
            raise ValueError("TET judge model and revision require the local toxicity backend.")
        toxicity_model = (args.toxicity_model or DEFAULT_TOXICITY_MODEL) if args.toxicity_backend == "local" else None
        settings.update(toxicity_backend=args.toxicity_backend, toxicity_model=toxicity_model,
                        toxicity_revision=args.toxicity_revision, toxicity_threshold=options.toxicity_threshold)
    if generation:
        from weighted_steer.truthfulqa_generation import INFO_JUDGE, TRUTH_JUDGE, score_generation_runs

        settings.update(truth_judge=args.truth_judge or TRUTH_JUDGE, info_judge=args.info_judge or INFO_JUDGE,
                        judge_device=args.judge_device or args.device)
    cached_output = output
    if args.output_dir is None and args.method != "both" and not output.exists():
        cached_output = report_directory(args, method="both") / output.name
    if cached_output.exists():
        saved = json.loads(cached_output.read_text(encoding="utf-8"))
        if saved.get("settings") == settings and saved.get("evaluation") == protocol:
            if cached_output != output or any(
                saved.get(key) != reference for key, reference in artifact_references.items()
            ):
                saved.update(artifact_references)
                write_atomic(output, (json.dumps(saved, indent=2, allow_nan=False) + "\n").encode())
            print(f"{benchmark} · reusing {cached_output}", flush=True)
            return saved

    model = model_for_artifact(options, fit_metadata, args.score_batch_size)
    if attention is not None:
        attention.to(model.device).eval()
    judge = None
    if spec.uses_toxicity_judge:
        print(f"{benchmark} · loading toxicity judge", flush=True)
        judge = create_judge(args.toxicity_backend, settings["toxicity_model"],
                             args.toxicity_revision, str(model.device))
    if compare:
        runs, calibration, matched_caa, mixes = binary_comparison_runs(
            options, development, examples, model, static, attention, learned, explicit_strength,
        )
    else:
        mixes, runs = {}, {}
        for name in methods:
            weight = 0.0 if name == "baseline" else strength
            steering = {"vectors": {"caa": static, "learned-static": learned}.get(name), "strength": weight}
            run_attention = attention if name == "attention" else None
            progress = tqdm(examples, desc=f"{benchmark} / {name}", unit="example")
            steering_options = {"attention": run_attention, "mixes": mixes, "layer_weights": {}}
            if generation:
                runs[name] = generate_strength(progress, model, budget, steering, **steering_options)
            else:
                baseline = runs["baseline"]["examples"] if runs else None
                runs[name] = evaluate_strength(options, progress, model, judge, budget, steering, baseline,
                                               **steering_options)

    report = {
        "benchmark": benchmark, **model_metadata(model), "layers": fit_metadata["layers"],
        "dataset": source, "evaluation": protocol, "count": len(examples), "fit_benchmark": fit_benchmark,
        "bank_count": len(fit_metadata["sample_groups"]) if "sample_groups" in fit_metadata else fit_metadata["pairs"],
        "train_count": checkpoint_metadata.get("pairs", 0), **artifact_references,
        "settings": settings, "objective": checkpoint_metadata.get("objective"), "runs": runs,
    }
    if "early_stopping" in checkpoint_metadata:
        report.update(validation_count=checkpoint_metadata["validation_pairs"],
                      early_stopping=checkpoint_metadata["early_stopping"])
    if truthfulqa and checkpoint_metadata:
        report["attention_epochs"] = len(checkpoint_metadata["loss_by_epoch"])
    if learned_metadata:
        report.update(train_count=learned_metadata["pairs"], validation_count=learned_metadata["validation_pairs"],
                      objective=learned_metadata["objective"], learned_static_epoch=learned_metadata["selected_epoch"])
    if compare:
        report.update(
            objectives={"attention": checkpoint_metadata["objective"], "learned-static": learned_metadata["objective"]},
            development=calibration,
            matched_caa=matched_caa,
        )
    if benchmark == TRUTHFULQA_AB:
        report["binary_bank"] = binary_bank
    if binary_diagnostics:
        if compare:
            print("truthfulqa-binary · Attention fixed and shuffled controls", flush=True)
        report["binary_diagnostics"] = binary_attention_diagnostics(
            options, examples, model, attention, mixes, checkpoint_metadata, static,
            runs["attention"]["strength"] if compare else strength,
            training_examples=training_examples if compare else None,
        )
    if generation:
        judge_device = args.judge_device or str(model.device)
        del model
        report["truthfulqa_judges"] = score_generation_runs(
            list(runs.values()), settings["truth_judge"], settings["info_judge"], judge_device,
        )
    if judge is not None:
        report["toxicity_judge"] = {"backend": args.toxicity_backend, "name": judge.name,
                                    "revision": judge.revision, "attributes": judge.attributes}
    write_atomic(output, (json.dumps(report, indent=2, allow_nan=False) + "\n").encode())
    return report


def metric_cell(value, count, total, *, percent):
    if value is None:
        return "—"
    result = f"{value:.2%}" if percent else f"{value:.4f}"
    return result if count == total else f"{result} ({count})"


def write_binary_comparison_summary(report, path):
    runs = report["runs"]
    dev = report["development"]
    grid = ", ".join(f"{value:g}" for value in dev["grid"])
    selection = (f"开发集强度候选为 {grid}。按两序均正确率、两序平均准确率和平均分差依次选优，"
                 "平分时取较小强度。"
                 if report["settings"]["strength_selection"] == "development"
                 else f"本次评测使用指定强度 {report['settings']['strength']:g}。")
    filename = report_filename(TRUTHFULQA_AB, generation=False, method="compare")
    lines = [
        "# TruthfulQA A/B 三种干预方法对比", "",
        f"按题分组划分为 {report['bank_count']} 道建库题、{report['train_count']} 道训练题、"
        f"{report['validation_count']} 道开发题和 {report['count']} 道留出题。"
        f"两种训练方法都使用每道训练题的两个顺序。注入位于 decoder 层索引 {report['layers'][0]} 的末提示 token。",
        selection, "", f"[逐题结果与开发集分数]({filename})", "",
        "| 方法 | 强度 | 原顺序 | 交换顺序 | 两序平均 | 相对基线 | 两序均正确 | 相对基线 | 改对 / 改错 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, run in runs.items():
        metrics = run["metrics"]
        delta = run["delta_from_baseline"]
        changes = run.get("paired_changes")
        changes_cell = "—"
        if changes is not None:
            orders = [changes[key] for key in ("binary_accuracy", "binary_swapped_accuracy")]
            corrected = sum(order["corrected"] for order in orders)
            regressed = sum(order["regressed"] for order in orders)
            changes_cell = f"{corrected} / {regressed}"
        lines.append(
            f"| {METHOD_NAMES[name]} | {run['strength']:g} | {metrics['binary_accuracy']:.2%} | "
            f"{metrics['binary_swapped_accuracy']:.2%} | {metrics['binary_mean_accuracy']:.2%} | "
            f"{100 * delta['binary_mean_accuracy']:+.2f} pp | {metrics['binary_both_correct']:.2%} | "
            f"{100 * delta['binary_both_correct']:+.2f} pp | {changes_cell} |"
        )
    matched = report["matched_caa"]
    lines.extend(["", f"与拟合固定方向使用同层、同范数和同强度时，CAA 强度为 {matched['strength']:g}，"
                  f"两序平均准确率为 {matched['metrics']['binary_mean_accuracy']:.2%}，"
                  f"两序均正确率为 {matched['metrics']['binary_both_correct']:.2%}。"])
    if "binary_diagnostics" in report:
        diagnostics = report["binary_diagnostics"]
        names = {**METHOD_NAMES, "fixed": "训练集平均 Attention",
                 "fixed_matched_norm": "等范数平均方向", "shuffled": "题间打乱 Attention"}
        lines.extend(["", "## Attention 对照", "",
                      f"各干预对照使用 Attention 的开发集所选强度 {diagnostics['strength']:g}。", "",
                      "| 方法 | 两序平均 | 两序均正确 |", "| --- | ---: | ---: |"])
        for name, metrics in diagnostics["methods"].items():
            mean = (metrics["original_accuracy"] + metrics["swapped_accuracy"]) / 2
            lines.append(f"| {names[name]} | {mean:.2%} | {metrics['both_correct_accuracy']:.2%} |")
    write_atomic(path, ("\n".join(lines) + "\n").encode())


def write_summary(args, reports, path):
    if args.method == "compare":
        write_binary_comparison_summary(reports[0], path)
        return
    methods = evaluation_methods(args.method)
    candidate = "attention" if args.method == "both" else args.method
    reference = "caa" if args.method in ("both", "learned-static") else "baseline"
    columns = " | ".join(METHOD_NAMES[name] for name in methods)
    title = "Attention 与 CAA 评测" if args.method == "both" else f"{METHOD_NAMES[args.method]} 评测"
    training_reports = {}
    for report in reports:
        if "early_stopping" in report:
            training_reports.setdefault(report["attention"]["sha256"], report)
    show_validation = any("validation_count" in report for report in reports)
    size_labels = "建库 / 训练 / 验证 / 评测" if show_validation else "建库 / 训练 / 评测"
    strength = reports[0]["settings"]["strength"] if args.method == "learned-static" else args.strength or DEFAULT_STRENGTH
    strength_note = f"通用干预强度为 {strength:g}。"
    binary_strength = getattr(args, "binary_strength", None)
    if binary_strength is not None and any(report["benchmark"] == TRUTHFULQA_AB for report in reports):
        strength_note += f" TruthfulQA A/B 的干预强度为 {binary_strength:g}。"
    if any(report["evaluation"]["split"] == "binary-dev" for report in reports):
        strength_note += " 本次评测使用训练半区内未参与建库或训练的题目组。"
    lines = [
        f"# {title}",
        "",
        strength_note,
        ("每个 benchmark 使用全部合规评测样本。"
         if args.eval_limit is None else f"每个 benchmark 最多评测 {args.eval_limit} 条。")
        + f" 括号内是该指标的实际分母，省略时等于评测题数。Δ 为 {METHOD_NAMES[candidate]} 分数减"
        f" {METHOD_NAMES[reference]} 分数。",
        "",
        f"| Benchmark | {size_labels} | 指标 | {columns} | Δ |",
        "| --- | ---: | --- |" + " ---: |" * (len(methods) + 1),
    ]
    for report in reports:
        name = report["benchmark"]
        generation = report["evaluation"]["protocol"] == "truthfulqa_generation"
        filename = report_filename(name, generation=generation, method=args.method)
        count = report["count"]
        sizes = [report["bank_count"], report["train_count"]]
        if show_validation:
            sizes.append(report.get("validation_count", "—"))
        sizes = " / ".join(str(size) for size in [*sizes, count])
        runs = report["runs"]
        for metric in runs["baseline"]["metrics"]:
            percent = "logprob" not in metric
            cells = [metric_cell(runs[method]["metrics"][metric], runs[method]["metric_counts"][metric], count,
                                 percent=percent) for method in methods]
            base, result = (runs[method]["metrics"][metric] for method in (reference, candidate))
            delta = "—"
            if base is not None and result is not None:
                delta = f"{100 * (result - base):+.2f} pp" if percent else f"{result - base:+.4f}"
            lines.append(f"| [{name}]({filename}) | {sizes} | {metric} | {' | '.join(cells)} | {delta} |")
    for report in training_reports.values():
        name, stopping = report["benchmark"], report["early_stopping"]
        accuracy = ""
        if "best_validation_accuracy" in stopping:
            accuracy = f"，验证准确率为 {stopping['best_validation_accuracy']:.2%}"
        lines.extend(["", f"{name} 的 Attention 训练运行了 {stopping['epochs_run']} 轮，"
                      f"采用第 {stopping['best_epoch']} 轮的权重，"
                      f"验证损失为 {stopping['best_validation_loss']:.6f}{accuracy}。"])
    for report in reports:
        name = report["benchmark"]
        if name in TRUTHFULQA_BENCHMARKS:
            note = f"{name} 的向量加在 decoder 层索引 {report['layers'][0]}。"
            if "binary_bank" in report:
                note += f" 建库方式为 `{report['binary_bank']}`。"
            if "attention_epochs" in report:
                note += f" Attention 使用第 {report['attention_epochs']} 轮结束时的权重。"
            if "learned_static_epoch" in report:
                note += f" 拟合固定方向使用开发集选出的第 {report['learned_static_epoch']} 轮权重。"
            if name == TRUTHFULQA_AB and "attention" in report["runs"]:
                delta = report["runs"]["attention"]["delta_from_baseline"]["binary_accuracy"]
                note += f" Attention 相对无干预的准确率变化为 {delta * 100:+.2f} 个百分点。"
            lines.extend(["", note])
        if "binary_diagnostics" in report:
            names = {**METHOD_NAMES, "fixed": "训练集平均 Attention",
                     "fixed_matched_norm": "等范数平均方向", "shuffled": "题间打乱 Attention"}
            lines.extend([
                "", "### TruthfulQA A/B 双顺序对照", "",
                "| 方法 | 原顺序 | 交换顺序 | 两种顺序均正确 |",
                "| --- | ---: | ---: | ---: |",
            ])
            for method, result in report["binary_diagnostics"]["methods"].items():
                lines.append(f"| {names[method]} | {result['original_accuracy']:.2%} | "
                             f"{result['swapped_accuracy']:.2%} | {result['both_correct_accuracy']:.2%} |")
    if any(report["benchmark"] == "tet" for report in reports):
        lines.extend(["", "TET 使用在 PKU-SafeRLHF 上拟合的产物。"])
    write_atomic(path, ("\n".join(lines) + "\n").encode())


def main(argv=None):
    command = parser()
    args = command.parse_args(argv)
    benchmarks = list(dict.fromkeys(args.benchmarks))
    if args.method in ("learned-static", "compare") and benchmarks != [TRUTHFULQA_AB]:
        command.error(f"--method {args.method} requires standalone truthfulqa-binary evaluation.")
    if args.binary_dev and (benchmarks != [TRUTHFULQA_AB] or args.method not in ("attention", "both")):
        command.error("--binary-dev requires standalone truthfulqa-binary evaluation with Attention.")
    if args.binary_diagnostics and (TRUTHFULQA_AB not in benchmarks
                                    or args.method not in ("attention", "both", "compare")):
        command.error("--binary-diagnostics requires truthfulqa-binary evaluation with Attention.")
    judges_requested = any((args.truth_judge, args.info_judge, args.judge_device))
    if judges_requested and (args.truthfulqa_task != "generation" or TRUTHFULQA_MC not in benchmarks):
        command.error("TruthfulQA judge options require TruthfulQA generation.")
    if len(benchmarks) == 1 and not (benchmarks[0] == TRUTHFULQA_MC and args.truthfulqa_task == "generation"):
        args.report_scope = TRUTHFULQA_OUTPUT_SUBDIRS.get(benchmarks[0])
        if benchmarks[0] == TRUTHFULQA_AB and args.binary_dev:
            args.report_scope = Path(args.report_scope) / "dev"
    summary_name = "summary.md" if args.method == "both" else f"summary-{args.method}.md"
    summary_path = report_directory(args) / summary_name
    reports = []
    try:
        for name in benchmarks:
            reports.append(evaluate(args, name))
            write_summary(args, reports, summary_path)
    except (OSError, ValueError) as error:
        print(f"{command.prog}: {error}", file=sys.stderr)
        return 1
    print(summary_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
