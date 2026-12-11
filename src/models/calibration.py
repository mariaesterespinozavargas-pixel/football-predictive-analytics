"""Calibración: que un 70 % signifique de verdad 7 de cada 10.

Los modelos de árboles (XGBoost, CatBoost) suelen exagerar o encoger las
probabilidades de los extremos. La calibración se aprende con partidos
que el modelo NO vio al entrenar (el bloque de validación) y después se
aplica tal cual a partidos nuevos.

Tres métodos:
- Isotónica: una curva escalonada, creciente, por cada resultado (1, X, 2);
  después las tres probabilidades se vuelven a normalizar para sumar 1.
- Temperatura: divide los logaritmos de las probabilidades por un número T
  (T > 1 las acerca al 33 %, T < 1 las separa). Tiene un solo parámetro,
  así que casi no puede sobreajustarse.
- Vector scaling: como la temperatura, pero con un factor y un sesgo por
  resultado (6 parámetros, con una pequeña penalización L2 hacia "no
  cambiar nada"). Sirve si el modelo exagera solo un resultado, por
  ejemplo el empate.

Se queda el que baje más el Log-Loss en la segunda mitad de la
validación (aprendiendo con la primera); si ninguno mejora, no se calibra.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize, minimize_scalar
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
        self.vec_a = np.ones(3)
        self.vec_b = np.zeros(3)

    @staticmethod
    def _vec_apply(p: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        z = np.log(np.clip(p, EPS, 1)) * a + b
        z -= z.max(axis=1, keepdims=True)
        return _norm(np.exp(z))

    def _vec_fit(self, p: np.ndarray, y: np.ndarray, l2: float = 1e-3) -> None:
        def loss(v):
            a, b = v[:3], np.r_[0.0, v[3:]]  # el sesgo del local queda en 0 (solo importan diferencias)
            return log_loss(self._vec_apply(p, a, b), y) + l2 * (np.sum((a - 1) ** 2) + np.sum(b ** 2))
        r = minimize(loss, np.r_[np.ones(3), np.zeros(2)], method="L-BFGS-B",
                     bounds=[(0.3, 3.0)] * 3 + [(-1.0, 1.0)] * 2)
        self.vec_a, self.vec_b = r.x[:3], np.r_[0.0, r.x[3:]]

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
        elif method == "vector":
            self._vec_fit(p, y)
        elif method == "isotonic":
            self.iso = [IsotonicRegression(y_min=EPS, y_max=1, out_of_bounds="clip")
                        .fit(p[:, k], (y == k).astype(float)) for k in range(3)]
        self.chosen = method

    METHODS = ("none", "temperature", "vector", "isotonic")

    def select(self, p_fit: np.ndarray, y_fit: np.ndarray, p_eval: np.ndarray, y_eval: np.ndarray) -> str:
        """Aprende cada método con (p_fit, y_fit) y mide el Log-Loss en (p_eval, y_eval).
        Devuelve el mejor. No toca el ajuste final."""
        p_fit, p_eval = _norm(np.asarray(p_fit, float)), _norm(np.asarray(p_eval, float))
        self.scores = {}
        for m in self.METHODS:
            self._fit_method(m, p_fit, np.asarray(y_fit))
            self.scores[m] = log_loss(self.transform(p_eval), np.asarray(y_eval))
        # Ante un empate técnico (< 0,0005) se prefiere el método más simple
        base = min(self.scores.values())
        return next(m for m in self.METHODS if self.scores[m] <= base + 5e-4)

    def fit(self, p: np.ndarray, y: np.ndarray, chosen: str | None = None) -> "Calibrator":
        """`p` y `y` en orden de fecha. Con method="auto" (y sin `chosen`) el
        método se elige aprendiendo con la primera mitad y midiendo en la
        segunda (si se midiera con los mismos datos, la isotónica ganaría
        siempre). Después el elegido se ajusta con todo."""
        p = _norm(np.asarray(p, float))
        y = np.asarray(y)
        if chosen is not None:
            best = chosen
        elif self.method == "auto":
            half = len(y) // 2
            best = self.select(p[:half], y[:half], p[half:], y[half:])
        else:
            best = self.method
        self._fit_method(best, p, y)
        return self

    def transform(self, p: np.ndarray) -> np.ndarray:
        p = _norm(np.asarray(p, float))
        if self.chosen == "isotonic":
            return self._iso_apply(p)
        if self.chosen == "temperature":
            return self._temp_apply(p, self.temperature)
        if self.chosen == "vector":
            return self._vec_apply(p, self.vec_a, self.vec_b)
        return p
