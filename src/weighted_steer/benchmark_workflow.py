"""Argument validation and paths shared by the benchmark scripts."""

from argparse import ArgumentTypeError
import json
import math
from pathlib import Path

from safetensors import SafetensorError, safe_open

from .benchmarks import BENCHMARKS, TRUTHFULQA_AB, TRUTHFULQA_BENCHMARKS, TRUTHFULQA_MC


DEFAULT_ARTIFACT_DIR = Path("checkpoint")
TRUTHFULQA_ARTIFACT_DIR = DEFAULT_ARTIFACT_DIR / "truthfulqa-50-50"


def positive_int(value):
    number = int(value)
    if number <= 0:
        raise ArgumentTypeError("must be a positive integer")
    return number


def positive_float(value):
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise ArgumentTypeError("must be finite and positive")
    return number


def add_benchmark_arguments(command):
    command.add_argument("--benchmark", "--benchmarks", dest="benchmarks", nargs="+",
                         choices=BENCHMARKS, default=list(BENCHMARKS),
                         help="omit for all benchmarks; truthfulqa is MC1/MC2 and truthfulqa-binary is A/B")
    methods = command.add_mutually_exclusive_group()
    # Keep the shared default on a flag so an explicit --method both counts as a choice.
    methods.add_argument("--caa", dest="method", action="store_const", const="caa", default="both",
                         help="run only CAA")
    methods.add_argument("--attn", dest="method", action="store_const", const="attention", help="run only Attention")
    methods.add_argument("--method", choices=("caa", "attention", "both", "learned-static", "compare"),
                         help="which steering method to fit or evaluate (default: both)")
    command.add_argument("--data-dir", type=Path, default=Path("data"))
    command.add_argument("--artifact-dir", type=Path,
                         help=f"artifact directory (default: {TRUTHFULQA_ARTIFACT_DIR} for TruthfulQA, "
                              f"{DEFAULT_ARTIFACT_DIR} for other benchmarks)")
    command.add_argument("--device", default="cuda:0")


def fitting_benchmark(benchmark):
    return BENCHMARKS[benchmark].fit_source or benchmark


def learned_static_path(caa_path):
    return caa_path.parent.with_name("learned-static") / caa_path.name


def artifact_benchmark(metadata):
    benchmark = metadata.get("benchmark", metadata.get("training_benchmark"))
    if benchmark == TRUTHFULQA_MC:
        objective = metadata.get("objective")
        if metadata.get("truthfulqa_ab") is True or (
            isinstance(objective, dict) and objective.get("name") == "binary_label_preference"
        ):
            return TRUTHFULQA_AB
    return benchmark


def _saved_paths(directory, benchmark):
    filename = f"{benchmark}.safetensors"
    vector_dir = directory / "vector"
    paths = (vector_dir / "banks" / filename, vector_dir / "caa" / filename,
             directory / "attention_weight" / filename)
    if any(path.exists() for path in paths):
        return paths
    legacy = (directory / "banks" / filename, directory / "caa" / filename, directory / "checkpoints" / filename)
    return legacy if any(path.exists() for path in legacy) else paths


def artifact_paths(directory, benchmark, *, compare=False):
    default_binary = directory is None and benchmark == TRUTHFULQA_AB
    if directory is None:
        directory = TRUTHFULQA_ARTIFACT_DIR if benchmark in TRUTHFULQA_BENCHMARKS else DEFAULT_ARTIFACT_DIR
    paths = _saved_paths(directory, benchmark)
    if compare:
        bank, caa, checkpoint = paths
        return bank, caa, checkpoint.with_name("truthfulqa-binary-both-orders.safetensors")
    if default_binary:
        bank, caa, checkpoint = paths
        return bank, caa, checkpoint.with_name("truthfulqa-binary-single-beta1.safetensors")
    if benchmark != TRUTHFULQA_AB or any(path.exists() for path in paths):
        return paths
    # Previous A/B runs used the MC filename with a release marker in the metadata.
    previous = _saved_paths(directory, TRUTHFULQA_MC)
    for path in previous:
        if path.is_file():
            try:
                with safe_open(path, framework="pt", device="cpu") as artifact:
                    metadata = json.loads((artifact.metadata() or {}).get("experiment", "{}"))
                if isinstance(metadata, dict) and artifact_benchmark(metadata) == TRUTHFULQA_AB:
                    return previous
            except (OSError, ValueError, SafetensorError):
                continue
    return paths
