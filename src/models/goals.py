"""Goles esperados de cada equipo con todas las variables.

Dixon-Coles solo mira marcadores pasados. Este modelo usa además la forma,
el descanso, los tiros, la tabla y la salida de Dixon-Coles, y predice
cuántos goles hará cada equipo con XGBoost y pérdida de Poisson (la
adecuada para contar goles). Hay un modelo para el local y otro para el
visitante.

Con los dos goles esperados y la corrección rho de Dixon-Coles se arma la
tabla de marcadores (src/models/scores.py). rho se estima con el bloque
de validación.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

from src.models.outcome import EARLY_STOP, MAX_TREES, _early_split
from src.models.scores import score_matrix, tau

POISSON_PARAMS = {
    "objective": "count:poisson", "eval_metric": "poisson-nloglik", "eta": 0.05, "max_depth": 3,
    "min_child_weight": 50, "subsample": 0.8, "colsample_bytree": 0.5, "lambda": 10.0,
    "tree_method": "hist", "nthread": 4, "seed": 0,
    # XGBoost usa 0,7 por defecto en Poisson; con 0 converge en un tercio de árboles y da lo mismo
    "max_delta_step": 0.0,
}


def fit_count_model(train: pd.DataFrame, features: list[str], target: str, params: dict | None = None):
    """XGBoost de conteo con parada temprana en el último año del entrenamiento."""
    import xgboost as xgb
    params = {**POISSON_PARAMS, **(params or {})}
    train = train[train[target].notna()]
    fit_part, stop_part = _early_split(train)
    x = lambda d: d[features].to_numpy(np.float32)  # noqa: E731
    probe = xgb.train(params, xgb.DMatrix(x(fit_part), label=fit_part[target].to_numpy(float)),
                      MAX_TREES, evals=[(xgb.DMatrix(x(stop_part), label=stop_part[target].to_numpy(float)), "s")],
                      early_stopping_rounds=EARLY_STOP, verbose_eval=False)
    n = int((probe.best_iteration + 1) * len(train) / len(fit_part))
    return xgb.train(params, xgb.DMatrix(x(train), label=train[target].to_numpy(float)), n)


def predict_count(model, df: pd.DataFrame, features: list[str]) -> np.ndarray:
    import xgboost as xgb
    return model.predict(xgb.DMatrix(df[features].to_numpy(np.float32)))


class GoalModel:
    def __init__(self, features: list[str]):
        self.features = list(features)
        self.rho = 0.0

    def fit(self, train: pd.DataFrame) -> "GoalModel":
        self.home = fit_count_model(train, self.features, "home_goals")
        self.away = fit_count_model(train, self.features, "away_goals")
        return self

    def expected_goals(self, df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        return predict_count(self.home, df, self.features), predict_count(self.away, df, self.features)

    def fit_rho(self, valid: pd.DataFrame) -> "GoalModel":
        lh, la = self.expected_goals(valid)
        hg, ag = valid["home_goals"].to_numpy(), valid["away_goals"].to_numpy()
        r = minimize_scalar(lambda r: -np.sum(np.log(tau(hg, ag, lh, la, r))),
                            bounds=(-0.25, 0.25), method="bounded")
        self.rho = float(r.x)
        return self

    def score_matrix(self, df: pd.DataFrame) -> np.ndarray:
        lh, la = self.expected_goals(df)
        return score_matrix(lh, la, self.rho)
