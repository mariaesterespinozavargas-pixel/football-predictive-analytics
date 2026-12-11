"""Ensamble: promedio ponderado de las probabilidades de varios modelos.

Cada modelo se equivoca a su manera. XGBoost aprovecha el contexto
(descanso, tabla, estilo); Dixon-Coles y el modelo de goles entienden
mejor los marcadores. Promediar sus probabilidades suele bajar el error.

Los pesos se buscan con el bloque de validación, minimizando el Log-Loss.
Si a un partido le falta la predicción de un modelo (por ejemplo,
Dixon-Coles no existe para la Champions), se reparten los pesos entre los
modelos que sí tienen.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize

from src.models.metrics import EPS, log_loss


def combine(probs: list[np.ndarray], weights: np.ndarray) -> np.ndarray:
    stack = np.stack(probs)  # (modelos, partidos, 3)
    avail = ~np.isnan(stack).any(axis=2)  # (modelos, partidos)
    w = weights[:, None] * avail
    w = w / w.sum(axis=0, keepdims=True)
    out = np.nansum(stack * w[:, :, None], axis=0)
    return np.clip(out, EPS, 1) / np.clip(out, EPS, 1).sum(axis=1, keepdims=True)


def fit_weights(probs: list[np.ndarray], y: np.ndarray) -> np.ndarray:
    """Pesos positivos que suman 1 (se optimizan en escala softmax)."""
    k = len(probs)

    def loss(z):
        w = np.exp(z - z.max())
        return log_loss(combine(probs, w / w.sum()), y)

    r = minimize(loss, np.zeros(k), method="Nelder-Mead", options={"xatol": 1e-4, "fatol": 1e-7, "maxiter": 2000})
    w = np.exp(r.x - r.x.max())
    return w / w.sum()
