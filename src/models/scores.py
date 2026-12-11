"""Del número de goles esperado a las probabilidades de cada marcador.

Si se espera que el local marque lambda_l goles y el visitante lambda_v,
el modelo de Poisson da la probabilidad de cada marcador (0-0, 1-0, 2-1...).
Dixon y Coles (1997) notaron que los marcadores bajos (0-0, 1-0, 0-1, 1-1)
no salen con la frecuencia que dice Poisson, y propusieron corregirlos con
un factor tau que depende de un solo parámetro, rho.

Con la tabla de marcadores se calcula todo lo demás: 1X2, más/menos de
2,5 goles, ambos marcan y el marcador más probable.
"""
from __future__ import annotations

import numpy as np
from scipy.stats import poisson

MAX_GOALS = 10


def tau(x, y, lh, la, rho):
    """Factor de corrección de Dixon-Coles (vale 1 salvo en 0-0, 1-0, 0-1 y 1-1)."""
    x, y = np.asarray(x), np.asarray(y)
    t = np.ones(np.broadcast(x, y, lh, la, rho).shape)
    t = np.where((x == 0) & (y == 0), 1 - lh * la * rho, t)
    t = np.where((x == 0) & (y == 1), 1 + lh * rho, t)
    t = np.where((x == 1) & (y == 0), 1 + la * rho, t)
    t = np.where((x == 1) & (y == 1), 1 - rho, t)
    return np.clip(t, 1e-6, None)


def score_matrix(lh, la, rho=0.0, max_goals: int = MAX_GOALS) -> np.ndarray:
    """Matriz (n, max_goals+1, max_goals+1): fila = goles del local, columna = del visitante."""
    lh = np.atleast_1d(np.asarray(lh, float))[:, None, None]
    la = np.atleast_1d(np.asarray(la, float))[:, None, None]
    rho = np.broadcast_to(np.atleast_1d(np.asarray(rho, float)), lh.shape[:1])[:, None, None]
    g = np.arange(max_goals + 1)
    ph = poisson.pmf(g[None, :, None], lh)
    pa = poisson.pmf(g[None, None, :], la)
    m = ph * pa * tau(g[:, None][None], g[None, :][None], lh, la, rho)
    return m / m.sum(axis=(1, 2), keepdims=True)


def outcome_probs(mat: np.ndarray) -> np.ndarray:
    """[local, empate, visitante] desde la matriz de marcadores."""
    home = np.tril(np.ones(mat.shape[1:]), -1)
    draw = np.eye(mat.shape[1])
    away = np.triu(np.ones(mat.shape[1:]), 1)
    return np.stack([(mat * home).sum((1, 2)), (mat * draw).sum((1, 2)), (mat * away).sum((1, 2))], 1)


def goal_markets(mat: np.ndarray) -> dict[str, np.ndarray]:
    g = np.arange(mat.shape[1])
    total = g[:, None] + g[None, :]
    out = {f"over_{k}5": (mat * (total > k)).sum((1, 2)) for k in (0, 1, 2, 3, 4)}
    out["btts"] = mat[:, 1:, 1:].sum((1, 2))
    out["home_clean_sheet"] = mat[:, :, 0].sum(1)
    out["away_clean_sheet"] = mat[:, 0, :].sum(1)
    flat = mat.reshape(len(mat), -1).argmax(1)
    out["top_home"], out["top_away"] = np.divmod(flat, mat.shape[2])
    out["top_prob"] = mat.reshape(len(mat), -1).max(1)
    return out


def score_log_loss(mat: np.ndarray, hg, ag) -> float:
    """Log-Loss del marcador exacto (goles por encima del máximo cuentan en la última casilla)."""
    n = mat.shape[1] - 1
    hg = np.minimum(np.asarray(hg, int), n)
    ag = np.minimum(np.asarray(ag, int), n)
    p = mat[np.arange(len(mat)), hg, ag]
    return float(-np.mean(np.log(np.clip(p, 1e-12, 1))))


def align_matrix(mat: np.ndarray, p: np.ndarray) -> np.ndarray:
    """Ajusta la tabla de marcadores para que su 1X2 sea exactamente `p`.

    La tabla sale del modelo de goles y el 1X2 final del ensamble, así que
    sin este paso la app podía decir "62 % gana el local" y a la vez sumar
    un 55 % en las casillas de victoria local. Cada zona (victorias del
    local, empates, victorias del visitante) se multiplica por un factor:
    dentro de cada zona se conserva la forma de la tabla original. Es el
    cambio más pequeño posible (en el sentido de la divergencia KL) que
    cumple las tres sumas.
    """
    mat = np.asarray(mat, float)
    single = mat.ndim == 2
    if single:
        mat, p = mat[None], np.asarray(p, float)[None]
    n = mat.shape[1]
    zones = [np.tril(np.ones((n, n)), -1), np.eye(n), np.triu(np.ones((n, n)), 1)]
    base = outcome_probs(mat)
    out = np.zeros_like(mat)
    for k, z in enumerate(zones):
        f = np.asarray(p, float)[:, k] / np.clip(base[:, k], 1e-12, None)
        out += mat * z[None] * f[:, None, None]
    out /= out.sum(axis=(1, 2), keepdims=True)
    return out[0] if single else out
