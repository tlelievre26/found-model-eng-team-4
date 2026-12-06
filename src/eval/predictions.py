"""Validated local prediction caches and atomic JSON artifacts."""
import json
import math
import os
from pathlib import Path
import tempfile

from .metrics import compute_metrics


def load_predictions(path, *, expected_metadata=None, expected_examples=None):
    """Read evaluate() JSONL and its sidecar; reject incomplete or stale caches."""
    path = Path(path)
    sidecar = path.with_suffix(path.suffix + ".meta.json")
    info = json.loads(sidecar.read_text(encoding="utf-8"))
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    if not rows or info.get("n") != len(rows):
        raise ValueError(f"Incomplete prediction cache: {path}")
    metadata = info.get("metadata", {})
    if expected_metadata is not None and any(metadata.get(k) != v for k, v in expected_metadata.items()):
        raise ValueError(f"Prediction cache metadata mismatch: {path}")
    ids = [r["id"] for r in rows]
    if len(set(ids)) != len(ids):
        raise ValueError(f"Duplicate prediction IDs: {path}")
    compute_metrics([r["probabilities"] for r in rows], [r["answer"] for r in rows])
    for row in rows:
        probs = row["probabilities"]
        prediction = max(sorted(probs), key=probs.get)
        if row["prediction"] != prediction or row["correct"] != (prediction == row["answer"]):
            raise ValueError(f"Inconsistent prediction/correct fields: {path}")
        if not math.isclose(row["confidence"], probs[prediction], abs_tol=1e-12, rel_tol=1e-12):
            raise ValueError(f"Inconsistent confidence: {path}")
    if expected_examples is not None:
        examples = list(expected_examples)
        if ids != [e["id"] for e in examples] or len(rows) != len(examples):
            raise ValueError(f"Prediction cache IDs/order mismatch: {path}")
        for row, example in zip(rows, examples):
            if row["answer"] != example["answer"] or set(row["probabilities"]) != set(example["options"]):
                raise ValueError(f"Prediction cache labels/options mismatch: {path}")
    return rows, info


def save_json(path, value):
    """Atomically publish a new JSON artifact, never overwrite an existing file."""
    path = Path(path)
    content = json.dumps(value, indent=2, allow_nan=False) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                         prefix=".pending-", delete=False) as stream:
            temp_path = Path(stream.name)
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        os.link(temp_path, path)  # exclusive publication, even if another job races us
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)
