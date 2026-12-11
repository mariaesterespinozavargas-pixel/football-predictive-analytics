"""Calibración: que un 70 % signifique de verdad 7 de cada 10.

Los modelos de árboles (XGBoost, CatBoost) suelen exagerar o encoger las
probabilidades de los extremos. La calibración se aprende con partidos
que el modelo NO vio al entrenar (el bloque de validación) y después se
aplica tal cual a partidos nuevos.

Dos métodos:
- Isotónica: una curva escalonada, creciente, por cada resultado (1, X, 2);
  después las tres probabilidades se vuelven a normalizar para sumar 1.
- Temperatura: divide los logaritmos de las probabilidades por un número T
  (T > 1 las acerca al 33 %, T < 1 las separa). Tiene un solo parámetro,
  así que casi no puede sobreajustarse.

Se queda el que baje más el Log-Loss en la segunda mitad de la
validación (aprendiendo con la primera); si ninguno mejora, no se calibra.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize_scalar
from sklearn.isotonic import IsotonicRegression

from src.models.metrics import EPS, log_loss


def _norm(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, EPS, None)
    return p / p.sum(axis=1, keepdims=True)


class Calibrator:
    def __init__(self, method: str = "auto"):
        self.method = method
        self.chosen = "none"
        self.temperature = 1.0
        self.iso: list[IsotonicRegression] = []

    def _iso_apply(self, p: np.ndarray) -> np.ndarray:
        q = np.column_stack([m.predict(p[:, k]) for k, m in enumerate(self.iso)])
        return _norm(q)

    def _temp_apply(self, p: np.ndarray, t: float) -> np.ndarray:
        z = np.log(np.clip(p, EPS, 1)) / t
        z -= z.max(axis=1, keepdims=True)
        return _norm(np.exp(z))

    def _fit_method(self, method: str, p: np.ndarray, y: np.ndarray) -> None:
        if method == "temperature":
            r = minimize_scalar(lambda t: log_loss(self._temp_apply(p, t), y),
                                bounds=(0.5, 2.0), method="bounded")
            self.temperature = float(r.x)
        elif method == "isotonic":
            self.iso = [IsotonicRegression(y_min=EPS, y_max=1, out_of_bounds="clip")
                        .fit(p[:, k], (y == k).astype(float)) for k in range(3)]
        self.chosen = method

    def fit(self, p: np.ndarray, y: np.ndarray) -> "Calibrator":
        """`p` y `y` en orden de fecha. Con method="auto" el método se elige
        aprendiendo con la primera mitad y midiendo en la segunda (si se
        midiera con los mismos datos, la isotónica ganaría siempre)."""
        p = _norm(np.asarray(p, float))
        y = np.asarray(y)
        methods = ["none", "temperature", "isotonic"] if self.method == "auto" else [self.method]
        if len(methods) > 1:
            half = len(y) // 2
            self.scores = {}
            for m in methods:
                self._fit_method(m, p[:half], y[:half])
                self.scores[m] = log_loss(self.transform(p[half:]), y[half:])
            best = min(self.scores, key=self.scores.get)
        else:
            best = methods[0]
        self._fit_method(best, p, y)
        return self

    def transform(self, p: np.ndarray) -> np.ndarray:
        p = _norm(np.asarray(p, float))
        if self.chosen == "isotonic":
            return self._iso_apply(p)
        if self.chosen == "temperature":
            return self._temp_apply(p, self.temperature)
        return p
