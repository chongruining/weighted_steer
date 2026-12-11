import json
import math
import random
from statistics import fmean

import torch
from safetensors import SafetensorError, safe_open
from safetensors.torch import save
from torch import nn
from torch.nn import functional as F

from .steering import contrast_differences, write_atomic


def save_artifact(path, kind, tensors, metadata):
    tensors = {name: tensor.detach().cpu().contiguous() for name, tensor in tensors.items()}
    header = {"kind": kind, "experiment": json.dumps(metadata, allow_nan=False)}
    write_atomic(path, save(tensors, metadata=header))


def load_artifact(path, kind):
    try:
        with safe_open(path, framework="pt", device="cpu") as artifact:
            header = artifact.metadata() or {}
            if header.get("kind") != kind:
                raise ValueError(f"Expected a {kind} artifact at {path}.")
            return {key: artifact.get_tensor(key) for key in artifact.keys()}, json.loads(header["experiment"])
    except (SafetensorError, KeyError) as error:
        raise ValueError(f"Could not read {kind} artifact {path}.") from error


def save_bank(path, model, pairs, layers, metadata):
    rows = {layer: [] for layer in layers}
    for pair, differences in contrast_differences(model, pairs, layers):
        for layer in layers:
            rows[layer].append(differences[layer].float())
    tensors = {f"layer_{layer}": torch.stack(values) for layer, values in rows.items()}
    if any(not values.isfinite().all() for values in tensors.values()):
        raise ValueError("Sample directions must contain finite values.")
    tensors["log_prior"] = torch.tensor([math.log(pair.weight) for pair in pairs], dtype=torch.float32)
    save_artifact(path, "sample bank", tensors, {**metadata, "sample_groups": [pair.group for pair in pairs]})


def load_bank(path):
    tensors, metadata = load_artifact(path, "sample bank")
    layers = metadata.get("layers", [])
    groups = metadata.get("sample_groups", [])
    expected = {f"layer_{layer}" for layer in layers} | {"log_prior"}
    if (len(groups) < 2 or not layers or set(tensors) != expected
            or any(not isinstance(layer, int) or layer < 0 for layer in layers)):
        raise ValueError(f"Invalid sample bank {path}.")
    prior = tensors["log_prior"]
    vectors = {layer: tensors[f"layer_{layer}"] for layer in layers}
    if (prior.shape != (len(groups),) or any(not tensor.is_floating_point() or not tensor.isfinite().all()
                                            for tensor in tensors.values())
            or any(values.ndim != 2 or values.shape[0] != len(groups) or values.shape[1] == 0
                   for values in vectors.values())):
        raise ValueError(f"Invalid sample tensors in {path}.")
    return vectors, prior, metadata


class LayerAttention(nn.Module):
    def __init__(self, samples, attention_dim):
        super().__init__()
        width = samples.shape[1]
        self.query = nn.Linear(width, attention_dim, bias=False)
        self.key = nn.Linear(width, attention_dim, bias=False)
        nn.init.zeros_(self.query.weight)
        self.register_buffer("samples", samples.float(), persistent=False)
        self.register_buffer("key_inputs", F.layer_norm(self.samples, (width,)), persistent=False)
        self.scale = math.sqrt(attention_dim)

    def forward(self, hidden, log_prior):
        query = self.query(F.layer_norm(hidden, hidden.shape))
        keys = self.key(self.key_inputs)
        query = query / query.norm().clamp_min(1.0)
        keys = keys / keys.norm(dim=-1, keepdim=True).clamp_min(1.0)
        logits = (keys @ query) * self.scale
        weights = (logits + log_prior).softmax(dim=0)
        return weights @ self.samples, weights


class SampleAttention(nn.Module):
    def __init__(self, vectors, log_prior, attention_dim):
        super().__init__()
        self.layers = tuple(sorted(vectors))
        self.projections = nn.ModuleDict({str(layer): LayerAttention(vectors[layer], attention_dim)
                                          for layer in self.layers})
        self.register_buffer("log_prior", log_prior.float(), persistent=False)

    def caa_vectors(self):
        prior = self.log_prior.softmax(dim=0)
        return {layer: prior @ self.projections[str(layer)].samples for layer in self.layers}

    def forward(self, query_states):
        vectors, weights = {}, {}
        for layer in self.layers:
            vectors[layer], weights[layer] = self.projections[str(layer)](query_states[layer], self.log_prior)
        return vectors, weights


def caa_offset_penalty(vectors, caa, epsilon):
    offset_norm = sum((vectors[layer] - anchor).square().sum() for layer, anchor in caa.items())
    caa_norm = sum(anchor.square().sum() for anchor in caa.values())
    return offset_norm / (caa_norm + epsilon)


def relative_attention_loss(margin, reference_margin, vectors, caa, *, beta, lambda_reg, epsilon):
    preference = F.softplus(-beta * (margin - reference_margin))
    penalty = caa_offset_penalty(vectors, caa, epsilon)
    return preference + lambda_reg * penalty, preference, penalty


def validation_rank(metrics):
    return -metrics.get("validation_accuracy", 0.0), metrics["validation_loss"]


def train_attention(model, attention, pairs, *, epochs, learning_rate, strength, seed,
                    beta, lambda_reg, epsilon, reference_relative=True, validation_pairs=(), patience=3,
                    hardest_negative=False, select_by_accuracy=False):
    model.model.requires_grad_(False).eval()

    @torch.no_grad()
    def reference_inputs(examples):
        inputs = []
        for pair in examples:
            prefix = model.prompt_ids(pair.prompt)
            margin = None
            negative = pair.negative
            if hardest_negative and pair.negative_candidates:
                candidates = pair.negative_candidates
                scores = model.score(pair.prompt, candidates)
                negative = candidates[max(range(len(scores)), key=scores.__getitem__)]
            if reference_relative:
                margin = model.preference_margin(
                    prefix, pair.positive, negative, vectors=None, strength=0.0
                ).item()
                if not math.isfinite(margin):
                    raise ValueError("Non-finite frozen-model preference margin.")
            query = model.prefix_activations(prefix, attention.layers) if not reference_relative or select_by_accuracy else None
            inputs.append((prefix, margin, negative, query))
        return inputs

    with torch.no_grad():
        caa = attention.caa_vectors()
    references = reference_inputs(pairs)
    validation_inputs = reference_inputs(validation_pairs)

    def example_loss(pair, reference):
        prefix, reference_margin, negative, query = reference
        if query is None:
            query = model.prefix_activations(prefix, attention.layers)
        vectors, _ = attention(query)
        margin = model.preference_margin(prefix, pair.positive, negative, vectors=vectors, strength=strength)
        if reference_relative:
            losses = relative_attention_loss(
                margin, reference_margin, vectors, caa, beta=beta, lambda_reg=lambda_reg, epsilon=epsilon
            )
        else:
            preference = F.softplus(-beta * margin)
            penalty = caa_offset_penalty(vectors, caa, epsilon)
            losses = preference + lambda_reg * penalty, preference, penalty
        return losses, margin

    optimizer = torch.optim.AdamW(attention.parameters(), lr=learning_rate)
    rng = random.Random(seed)
    indices = list(range(len(pairs)))
    loss_history = []
    best_rank, best_epoch, best_state = (math.inf, math.inf), 0, None
    for epoch in range(epochs):
        rng.shuffle(indices)
        totals = dict.fromkeys(("loss", "preference_loss", "relative_penalty"), 0.0)
        for index in indices:
            optimizer.zero_grad(set_to_none=True)
            (loss, preference, penalty), _ = example_loss(pairs[index], references[index])
            values = torch.stack((loss, preference, penalty)).detach().tolist()
            if not all(math.isfinite(value) for value in values):
                raise ValueError(f"Non-finite attention training loss in epoch {epoch + 1}.")
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(attention.parameters(), 1.0)
            if not norm.isfinite():
                raise ValueError(f"Non-finite attention gradient in epoch {epoch + 1}.")
            optimizer.step()
            for name, value in zip(totals, values, strict=True):
                totals[name] += value
        metrics = {name: total / len(pairs) for name, total in totals.items()}
        loss_history.append(metrics)
        if validation_inputs:
            losses, correct = [], 0
            with torch.no_grad():
                for pair, reference in zip(validation_pairs, validation_inputs, strict=True):
                    (loss, _, _), margin = example_loss(pair, reference)
                    losses.append(loss.item())
                    if select_by_accuracy:
                        correct += margin.item() > 0
            validation_loss = fmean(losses)
            if not math.isfinite(validation_loss):
                raise ValueError(f"Non-finite attention validation loss in epoch {epoch + 1}.")
            metrics["validation_loss"] = validation_loss
            accuracy_note = ""
            if select_by_accuracy:
                metrics["validation_accuracy"] = correct / len(validation_inputs)
                accuracy_note = f" · validation accuracy {metrics['validation_accuracy']:.2%}"
            print(f"  Epoch {epoch + 1}/{epochs} · train loss {metrics['loss']:.6f} · "
                  f"validation loss {validation_loss:.6f}{accuracy_note}", flush=True)
            rank = validation_rank(metrics)
            if rank < best_rank:
                best_rank, best_epoch = rank, epoch + 1
                best_state = {name: value.detach().cpu().clone() for name, value in attention.state_dict().items()}
            if epoch + 1 - best_epoch >= patience:
                print(f"  Early stopping at epoch {epoch + 1} · best epoch {best_epoch}", flush=True)
                break
        else:
            print(f"  Epoch {epoch + 1}/{epochs} · train loss {metrics['loss']:.6f}", flush=True)
    if best_state is not None:
        attention.load_state_dict(best_state)
    return loss_history
