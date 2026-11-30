"""Integration API (implements ``contracts.DLPredictor``).

    from er_agent.learning.dl import predict_dl
    predict_dl(history)       # list of {"hr","sbp","spo2","temp","rr"} dicts, oldest first -> ("Critical", 0.91)

The agent inserts ``("DL_Risk", pid, label, prob)`` into the KB. Model: models/dl_gru.pt
(build with ``python -m er_agent.learning.dl.train``; override with env ER_DL_MODEL).
"""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

from er_agent.learning.dl.model import SeqRiskNet

MODEL_PATH = Path(__file__).resolve().parents[3] / "models" / "dl_gru.pt"


@lru_cache(maxsize=4)
def _load(path: str):
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"DL model not found at {p}. Build it with: python -m er_agent.learning.dl.train")
    ck = torch.load(p, map_location="cpu", weights_only=False)
    m = SeqRiskNet(len(ck["features"]), ck["hidden"], 1, len(ck["classes"]), ck["cell"])
    m.load_state_dict(ck["state_dict"])
    m.eval()
    return m, ck


def _to_array(history: list[dict], feats: list[str], mu: np.ndarray, t_max: int) -> np.ndarray:
    rows, prev = [], {f: float(mu[i]) for i, f in enumerate(feats)}
    for h in history[-t_max:]:
        row = {f: float(h[f]) if h.get(f) is not None else prev[f] for f in feats}   # carry forward
        rows.append([row[f] for f in feats])
        prev = row
    return np.asarray(rows, dtype=np.float32)


def predict_proba_dl(history: list[dict], model_path: str | Path | None = None) -> dict[str, float]:
    if not history:
        raise ValueError("predict_dl needs at least one vitals record")
    m, ck = _load(str(model_path or os.environ.get("ER_DL_MODEL", MODEL_PATH)))
    mu, sd = np.asarray(ck["mu"]), np.asarray(ck["sd"])
    x = (_to_array(history, ck["features"], mu, ck["t_max"]) - mu) / sd
    with torch.no_grad():
        p = torch.softmax(m(torch.as_tensor(x[None].astype(np.float32)), torch.tensor([len(x)])), 1)[0].numpy()
    return {c: float(v) for c, v in zip(ck["classes"], p)}


def predict_dl(history: list[dict], model_path: str | Path | None = None) -> tuple[str, float]:
    dist = predict_proba_dl(history, model_path)
    label = max(dist, key=dist.get)
    return label, round(dist[label], 4)
