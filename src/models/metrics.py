"""Métricas para probabilidades de 1X2.

Las probabilidades siempre van en el orden [local, empate, visitante] y
el resultado real como 0, 1 o 2 (H, D, A).

- Log-Loss: castiga mucho decir 90 % y fallar. Es la métrica principal.
- Brier: error cuadrático entre las probabilidades y lo que pasó.
- RPS (Ranked Probability Score): como el Brier, pero sabe que el empate
  está "en medio": predecir empate cuando gana el local es menos grave
  que predecir victoria visitante. Es la métrica clásica en fútbol.
- Acierto: el resultado más probable coincide con el real.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

OUTCOMES = ("H", "D", "A")
EPS = 1e-12


def encode_result(result) -> np.ndarray:
    return pd.Series(result).map({"H": 0, "D": 1, "A": 2}).to_numpy()


def _check(p: np.ndarray) -> np.ndarray:
    p = np.asarray(p, dtype=float)
    return np.clip(p / p.sum(axis=1, keepdims=True), EPS, 1)


def log_loss(p, y) -> float:
    p = _check(p)
    return float(-np.mean(np.log(p[np.arange(len(y)), y])))


def brier(p, y) -> float:
    p = _check(p)
    onehot = np.eye(3)[y]
    return float(np.mean(np.sum((p - onehot) ** 2, axis=1)))


def rps(p, y) -> float:
    p = _check(p)
    onehot = np.eye(3)[y]
    cp, co = np.cumsum(p, axis=1)[:, :2], np.cumsum(onehot, axis=1)[:, :2]
    return float(np.mean(np.sum((cp - co) ** 2, axis=1) / 2))


def accuracy(p, y) -> float:
    return float(np.mean(np.argmax(p, axis=1) == y))


def summarize(p, y) -> dict:
    return {"n": int(len(y)), "log_loss": log_loss(p, y), "brier": brier(p, y),
            "rps": rps(p, y), "accuracy": accuracy(p, y),
            "ece_clases": ece(p, y), "ece_favorito": top_label_ece(p, y)}


def calibration_table(p, y, bins: int = 10) -> pd.DataFrame:
    """Para cada resultado: probabilidad media predicha vs. frecuencia real, por tramos."""
    p = _check(p)
    rows = []
    edges = np.linspace(0, 1, bins + 1)
    for k, name in enumerate(OUTCOMES):
        b = np.clip(np.digitize(p[:, k], edges) - 1, 0, bins - 1)
        for i in range(bins):
            mask = b == i
            if mask.sum() == 0:
                continue
            rows.append({"outcome": name, "bin": i, "n": int(mask.sum()),
                         "predicted": float(p[mask, k].mean()),
                         "observed": float((y[mask] == k).mean())})
    return pd.DataFrame(rows)


def ece(p, y, bins: int = 10) -> float:
    """Error de calibración esperado: diferencia media (ponderada) entre lo predicho y lo real."""
    t = calibration_table(p, y, bins)
    return float((t["n"] * (t["predicted"] - t["observed"]).abs()).sum() / t["n"].sum() / 3)


def top_label_ece(p, y, bins: int = 10) -> float:
    """ECE del favorito: cuando el resultado más probable tiene un 60 %,
    ¿se cumple el 60 % de las veces? Es la versión más común del ECE."""
    p = _check(p)
    top = p.max(axis=1)
    hit = (np.argmax(p, axis=1) == np.asarray(y)).astype(float)
    b = np.clip((top * bins).astype(int), 0, bins - 1)
    total = 0.0
    for i in np.unique(b):
        m = b == i
        total += m.sum() * abs(top[m].mean() - hit[m].mean())
    return float(total / len(top))


def confidence_bands(p, y, edges=(0.0, 0.45, 0.60, 1.01)) -> list[dict]:
    """Acierto real del favorito por tramos de su probabilidad (lo usa la app
    para explicar qué significa la confianza de un análisis)."""
    p = _check(p)
    top = p.max(axis=1)
    hit = np.argmax(p, axis=1) == np.asarray(y)
    out = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (top >= lo) & (top < hi)
        if m.sum():
            out.append({"desde": float(lo), "hasta": float(min(hi, 1.0)), "partidos": int(m.sum()),
                        "prob_media": float(top[m].mean()), "acierto": float(hit[m].mean())})
    return out


def confidence_table(p, y, thresholds=(0.4, 0.5, 0.6, 0.7, 0.8)) -> pd.DataFrame:
    """Acierto cuando el favorito del modelo tiene al menos cierta probabilidad."""
    p = _check(p)
    top = p.max(axis=1)
    hit = np.argmax(p, axis=1) == y
    rows = []
    for t in thresholds:
        mask = top >= t
        if mask.sum():
            rows.append({"min_prob": t, "n": int(mask.sum()), "share": float(mask.mean()),
                         "predicted": float(top[mask].mean()), "accuracy": float(hit[mask].mean())})
    return pd.DataFrame(rows)
