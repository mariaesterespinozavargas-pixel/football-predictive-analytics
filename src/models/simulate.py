"""Simulación Monte Carlo: jugar el partido 10.000 veces.

La "suerte" no se puede predecir, pero sí medir. En vez de dar solo un
número, se simula el partido muchas veces y se mira qué tan repartidos
salen los resultados.

Dos fuentes de incertidumbre:
1. El partido en sí: aunque se sepa exactamente cuántos goles se esperan,
   el marcador sale al azar (Poisson con la corrección de Dixon-Coles).
2. El modelo: los goles esperados son una estimación. En cada simulación
   se mueven un poco, con un error típico de `sigma` en escala logarítmica
   (0,10 = más o menos 10 %). Así un partido con poca información (por
   ejemplo, un equipo recién ascendido) sale con rangos más anchos.

Se devuelve la probabilidad de cada resultado con su intervalo del 90 %,
la probabilidad de sorpresa (que gane el que tenía menos opciones) y un
nivel de confianza.
"""
from __future__ import annotations

import numpy as np

from src.models.scores import MAX_GOALS, outcome_probs, score_matrix

N_SIMS = 10_000


def simulate_match(lambda_home: float, lambda_away: float, rho: float = 0.0, sigma: float = 0.10,
                   n_sims: int = N_SIMS, seed: int | None = 0, batches: int = 50) -> dict:
    rng = np.random.default_rng(seed)
    per = n_sims // batches
    # Cada lote usa unos goles esperados distintos (incertidumbre del modelo)
    lh = lambda_home * np.exp(rng.normal(0, sigma, batches) - sigma ** 2 / 2)
    la = lambda_away * np.exp(rng.normal(0, sigma, batches) - sigma ** 2 / 2)
    mats = score_matrix(lh, la, rho)
    flat = mats.reshape(batches, -1)
    scores = np.concatenate([rng.choice(flat.shape[1], size=per, p=row / row.sum()) for row in flat])
    hg, ag = np.divmod(scores, MAX_GOALS + 1)
    res = np.select([hg > ag, hg == ag], [0, 1], 2)
    probs = np.bincount(res, minlength=3) / len(res)
    # Intervalo del 90 % de las probabilidades según los goles esperados de cada lote
    # (se calculan exactas con la tabla de marcadores para no sumar ruido del muestreo)
    batch_p = outcome_probs(mats)
    lo, hi = np.percentile(batch_p, [5, 95], axis=0)
    fav = int(np.argmax([probs[0], probs[2]]) * 2)  # 0 = local, 2 = visitante
    underdog = 2 - fav
    margin = float(np.sort(probs)[-1] - np.sort(probs)[-2])
    if margin >= 0.25:
        level = "alta"
    elif margin >= 0.10:
        level = "media"
    else:
        level = "baja"
    uniq, counts = np.unique(np.stack([hg, ag], 1), axis=0, return_counts=True)
    top = np.argsort(-counts)[:5]
    return {
        "p_home": float(probs[0]), "p_draw": float(probs[1]), "p_away": float(probs[2]),
        "p90_low": lo.tolist(), "p90_high": hi.tolist(),
        "upset_prob": float(probs[underdog]),
        "confidence": level,
        "goals_home_mean": float(hg.mean()), "goals_away_mean": float(ag.mean()),
        "total_goals_p90": [int(np.percentile(hg + ag, 5)), int(np.percentile(hg + ag, 95))],
        "top_scores": [(f"{int(uniq[i][0])}-{int(uniq[i][1])}", float(counts[i] / len(res))) for i in top],
        "n_sims": int(len(res)),
    }
