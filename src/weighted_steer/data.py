import csv
import hashlib
import json
import random
from dataclasses import dataclass
from pathlib import Path


DEFAULT_FIT_PERCENT = 30


@dataclass(frozen=True)
class DatasetSpec:
    repository: str
    split: str
    config: str | None = None
    fit_split: str | None = None
    access_hint: bool = False


def read_rows(path: Path) -> list[dict]:
    suffix = path.suffix.lower()
    if suffix == ".parquet":
        return list(load_dataset("parquet", data_files=str(path), split="train"))
    with path.open(encoding="utf-8-sig", newline="") as stream:
        if suffix == ".csv":
            rows = list(csv.DictReader(stream))
        elif suffix == ".jsonl":
            rows = [json.loads(line) for line in stream if line.strip()]
        elif suffix == ".json":
            rows = json.load(stream)
        else:
            raise ValueError(f"Unsupported file extension {suffix!r}. Use JSONL, JSON, CSV or Parquet.")
    if not isinstance(rows, list) or any(not isinstance(row, dict) for row in rows):
        raise ValueError(f"{path} must contain a sequence of row objects.")
    return rows


def load_dataset(*args, **kwargs):
    try:
        from datasets import load_dataset as load
    except ImportError as error:
        raise ValueError("Install the dataset extra with pip install -e '.[hub]'.") from error
    return load(*args, **kwargs)


def load_rows(spec: DatasetSpec | None, phase: str, path: Path | None, revision: str | None):
    if path is not None:
        if revision is not None:
            raise ValueError("--dataset-revision requires a Hub dataset.")
        return read_rows(path), {"path": str(path), "sha256": file_digest(path)}
    if spec is None:
        raise ValueError("This benchmark requires a local data file.")
    split = (spec.fit_split or spec.split) if phase == "fit" else spec.split
    try:
        dataset = load_dataset(spec.repository, spec.config, split=split, revision=revision)
    except (OSError, RuntimeError) as error:
        hint = " Accept its Hugging Face access terms and configure HF_TOKEN." if spec.access_hint else ""
        raise ValueError(f"Could not load {spec.repository}/{split}.{hint} {error}") from error
    return list(dataset), {
        "repository": spec.repository,
        "config": spec.config,
        "split": split,
        "revision": revision,
        "fingerprint": getattr(dataset, "_fingerprint", None),
    }


def file_digest(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def group_key(*values: str) -> str:
    normalized = [" ".join(value.lower().split()) for value in values]
    return hashlib.sha256(json.dumps(normalized, ensure_ascii=False).encode()).hexdigest()


def select(rows, seed: int, limit: int | None, excluded=(), *, bucket_range=None, exact_group_split=False):
    if exact_group_split and bucket_range is not None:
        groups = sorted({row.group for row in rows}, key=lambda group: (group_key(str(seed), group), group))
        start, stop = (len(groups) * percent // 100 for percent in bucket_range)
        selected_groups = set(groups[start:stop])
        rows = [row for row in rows if row.group in selected_groups]
        bucket_range = None
    excluded = set(excluded)
    selected = []
    for row in rows:
        if row.group in excluded:
            continue
        if bucket_range is not None:
            bucket = int(group_key(str(seed), row.group)[:8], 16) % 100
            if not bucket_range[0] <= bucket < bucket_range[1]:
                continue
        selected.append(row)
    random.Random(seed).shuffle(selected)
    return selected[:limit]
