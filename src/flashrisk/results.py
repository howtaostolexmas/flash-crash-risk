"""Small helpers to save study results."""

import json
from pathlib import Path

import numpy as np


def _plain(x):
    if isinstance(x, np.generic):
        return x.item()
    if isinstance(x, np.ndarray):
        return x.tolist()
    return str(x)


def _round(x):
    if isinstance(x, dict):
        return {str(k): _round(v) for k, v in x.items()}
    if isinstance(x, list | tuple):
        return [_round(v) for v in x]
    return float(f"{x:.5g}") if isinstance(x, float | np.floating) else x


def save(path: str | Path, data: dict) -> None:
    """Write JSON with 5 significant digits, so that reruns give readable diffs."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    data = json.loads(json.dumps(data, default=_plain))
    Path(path).write_text(json.dumps(_round(data), indent=1) + "\n")


def load(path: str | Path) -> dict:
    return json.loads(Path(path).read_text())
