"""Córners con distribución binomial negativa.

Los córners de un partido varían más de lo que permite Poisson (en Poisson
la varianza es igual a la media). La binomial negativa agrega un parámetro
de dispersión alpha:

    varianza = media + alpha x media²

La media de córners de cada equipo se predice con XGBoost (pérdida de
Poisson) y las variables de estilo (córners a favor y en contra, tiros,
fuerza del rival). alpha se estima con el bloque de validación.

Solo hay córners en las 22 ligas principales de Football-Data. Para
Champions y las ligas extra no se entrena nada: la interfaz usa los
promedios de liga de cada equipo y lo dice.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.stats import nbinom, poisson

from src.models.goals import fit_count_model, predict_count

MAX_CORNERS = 30


def nb_pmf(k, mu, alpha):
    """Binomial negativa con media mu y dispersión alpha (alpha=0 es Poisson)."""
    if alpha <= 1e-8:
        return poisson.pmf(k, mu)
    n = 1 / alpha
    return nbinom.pmf(k, n, n / (n + mu))


def nb_loglik(y, mu, alpha) -> float:
    return float(np.mean(np.log(np.clip(nb_pmf(y, mu, alpha), 1e-12, 1))))


class CornerModel:
    def __init__(self, features: list[str]):
        self.features = list(features)
        self.alpha = {"home": 0.0, "away": 0.0}

    def fit(self, train: pd.DataFrame) -> "CornerModel":
        train = train[train["home_corners"].notna() & train["away_corners"].notna()]
        self.home = fit_count_model(train, self.features, "home_corners")
        self.away = fit_count_model(train, self.features, "away_corners")
        return self

    def expected(self, df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        return predict_count(self.home, df, self.features), predict_count(self.away, df, self.features)

    def fit_dispersion(self, valid: pd.DataFrame) -> "CornerModel":
        valid = valid[valid["home_corners"].notna()]
        mh, ma = self.expected(valid)
        for side, mu in (("home", mh), ("away", ma)):
            y = valid[f"{side}_corners"].to_numpy()
            r = minimize_scalar(lambda a: -nb_loglik(y, mu, a), bounds=(1e-6, 1.0), method="bounded")
            self.alpha[side] = float(r.x)
        return self

    def distributions(self, df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Probabilidad de 0..30 córners del local, del visitante y del total (suma de los dos)."""
        mh, ma = self.expected(df)
        k = np.arange(MAX_CORNERS + 1)
        ph = nb_pmf(k[None, :], mh[:, None], self.alpha["home"])
        pa = nb_pmf(k[None, :], ma[:, None], self.alpha["away"])
        total = np.array([np.convolve(a, b)[: 2 * MAX_CORNERS + 1] for a, b in zip(ph, pa)])
        return ph, pa, total
