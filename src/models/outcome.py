"""Modelos de resultado 1X2 (gana el local, empate, gana el visitante).

Tres modelos con las mismas variables:
- Regresión logística: lineal, simple y fácil de explicar. Es la línea base.
- XGBoost: árboles de decisión en cadena; cada árbol corrige los errores
  de los anteriores. Capta relaciones que no son lineales (por ejemplo, que
  el descanso importa mucho más con 2 días que con 6).
- CatBoost: la misma idea con otra forma de construir los árboles; suele
  sobreajustar menos.

Cuántos árboles usar se decide con "parada temprana": se entrena con todo
menos el último año del bloque de entrenamiento, se mira en qué árbol deja
de mejorar el Log-Loss en ese año y después se vuelve a entrenar con todo
el bloque usando ese número de árboles (un poco más, porque hay más datos).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

XGB_PARAMS = {
    "objective": "multi:softprob", "num_class": 3, "eval_metric": "mlogloss",
    "eta": 0.03, "max_depth": 3, "min_child_weight": 50, "subsample": 0.8,
    "colsample_bytree": 0.6, "lambda": 50.0, "tree_method": "hist", "nthread": 4, "seed": 0,
}
CAT_PARAMS = {
    "loss_function": "MultiClass", "learning_rate": 0.05, "depth": 6, "l2_leaf_reg": 10,
    "random_seed": 0, "thread_count": 4, "verbose": False,
}
# Elegidos con una búsqueda en rejilla (16 combinaciones) usando la temporada
# 2023/24 como validación, antes de mirar las temporadas de prueba. Todas las
# combinaciones quedaron a menos de 0,001 de Log-Loss entre sí: en estos
# datos los hiperparámetros importan mucho menos que las variables.
MAX_TREES = 3000
EARLY_STOP = 100


def _early_split(train: pd.DataFrame, days: int = 365):
    cut = train["date"].max() - pd.Timedelta(days=days)
    return train[train["date"] < cut], train[train["date"] >= cut]


class OutcomeModel:
    def __init__(self, kind: str, features: list[str], params: dict | None = None):
        self.kind = kind
        self.features = list(features)
        self.params = params or {}
        self.n_trees = None

    def _x(self, df: pd.DataFrame) -> np.ndarray:
        return df[self.features].to_numpy(np.float32)

    def fit(self, train: pd.DataFrame) -> "OutcomeModel":
        y = train["y"].to_numpy()
        if self.kind == "logreg":
            c = self.params.get("C", 0.05)
            self.model = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                                       LogisticRegression(C=c, max_iter=2000))
            self.model.fit(self._x(train), y)
        elif self.kind == "xgb":
            import xgboost as xgb
            params = {**XGB_PARAMS, **self.params}
            fit_part, stop_part = _early_split(train)
            dfit = xgb.DMatrix(self._x(fit_part), label=fit_part["y"].to_numpy())
            dstop = xgb.DMatrix(self._x(stop_part), label=stop_part["y"].to_numpy())
            probe = xgb.train(params, dfit, MAX_TREES, evals=[(dstop, "stop")],
                              early_stopping_rounds=EARLY_STOP, verbose_eval=False)
            self.n_trees = int((probe.best_iteration + 1) * len(train) / len(fit_part))
            self.model = xgb.train(params, xgb.DMatrix(self._x(train), label=y), self.n_trees)
        elif self.kind == "catboost":
            from catboost import CatBoostClassifier
            params = {**CAT_PARAMS, **self.params}
            fit_part, stop_part = _early_split(train)
            probe = CatBoostClassifier(iterations=MAX_TREES, **params)
            probe.fit(self._x(fit_part), fit_part["y"].to_numpy(),
                      eval_set=(self._x(stop_part), stop_part["y"].to_numpy()),
                      early_stopping_rounds=EARLY_STOP)
            self.n_trees = int((probe.get_best_iteration() + 1) * len(train) / len(fit_part))
            self.model = CatBoostClassifier(iterations=self.n_trees, **params)
            self.model.fit(self._x(train), y)
        else:
            raise ValueError(f"modelo desconocido: {self.kind}")
        return self

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        x = self._x(df)
        if self.kind == "xgb":
            import xgboost as xgb
            return self.model.predict(xgb.DMatrix(x))
        return self.model.predict_proba(x)

    def importance(self) -> pd.Series:
        """Cuánto usa el modelo cada variable (ganancia media en XGBoost)."""
        if self.kind == "xgb":
            g = self.model.get_score(importance_type="gain")
            s = pd.Series({self.features[int(k[1:])] if k.startswith("f") and k[1:].isdigit() else k: v
                           for k, v in g.items()})
        elif self.kind == "catboost":
            s = pd.Series(self.model.get_feature_importance(), index=self.features)
        else:
            coef = self.model[-1].coef_
            s = pd.Series(np.abs(coef).mean(axis=0), index=self.features)
        s = s.reindex(self.features).fillna(0)
        return (s / s.sum()).sort_values(ascending=False)
