import json
import math
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch
from safetensors import safe_open
from safetensors.torch import save


def contrast_differences(model, pairs, layer_ids):
    for pair in pairs:
        positive = model.activations(pair.prompt, pair.positive, layer_ids)
        negative = model.activations(pair.prompt, pair.negative, layer_ids)
        yield pair, {layer: positive[layer] - negative[layer] for layer in layer_ids}


def fit_directions(model, pairs, layer_ids, normalize):
    total = sum(pair.weight for pair in pairs)
    if not math.isfinite(total) or total <= 0:
        raise ValueError("Fitting requires a positive finite total weight.")
    sums = {}
    for pair, differences in contrast_differences(model, pairs, layer_ids):
        for layer, difference in differences.items():
            if layer not in sums:
                sums[layer] = torch.zeros_like(difference, dtype=torch.float64)
            sums[layer].add_(difference, alpha=pair.weight / total)
    for layer, direction in sums.items():
        norm = direction.norm().item()
        if norm == 0 or not math.isfinite(norm):
            raise ValueError(f"Layer {layer} produced a zero or non-finite direction.")
        sums[layer] = (direction / norm if normalize else direction).float()
    return sums


def write_atomic(path: Path, data: bytes):
    path.parent.mkdir(parents=True, exist_ok=True)
    stream = NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False)
    temporary = Path(stream.name)
    try:
        with stream:
            stream.write(data)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def save_directions(path, vectors, metadata):
    tensors = {f"layer_{layer}": vector.contiguous().cpu() for layer, vector in vectors.items()}
    write_atomic(path, save(tensors, metadata={"experiment": json.dumps(metadata, allow_nan=False)}))


def load_directions(path):
    with safe_open(path, framework="pt", device="cpu") as artifact:
        metadata = json.loads((artifact.metadata() or {}).get("experiment", "{}"))
        if metadata.get("version") != 1:
            raise ValueError(f"Unsupported direction artifact {path}.")
        vectors = {int(key.removeprefix("layer_")): artifact.get_tensor(key) for key in artifact.keys()}
    if not vectors or any(
        layer < 0 or vector.ndim != 1 or not vector.is_floating_point() or not vector.isfinite().all()
        for layer, vector in vectors.items()
    ):
        raise ValueError(f"Invalid steering vectors in {path}.")
    return vectors, metadata
