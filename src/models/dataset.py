"""Tabla de entrenamiento, grupos de variables y cortes por fecha.

Validación temporal: los partidos nunca se mezclan al azar. Cada "corte"
usa tres bloques seguidos en el tiempo:

    entrenamiento  |  validación (1 año)  |  prueba (1 año)

- El modelo aprende con el bloque de entrenamiento.
- En validación se ajusta la calibración y el peso de cada modelo en el ensamble.
- La prueba se usa una sola vez, al final, para medir.

Los años van de julio a junio, igual que una temporada europea.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from src.features.build import feature_columns
from src.models.metrics import encode_result
from src.models.scores import outcome_probs, score_matrix

ROOT = Path(__file__).resolve().parents[2]
FEATURES_FILE = ROOT / "data" / "features.csv.gz"
DC_FILE = ROOT / "data" / "dixon_coles.csv.gz"

MARKET_COLS = ["market_p_home", "market_p_draw", "market_p_away", "market_known", "market_is_closing"]
# Opinión del mercado en partidos ANTERIORES (src/features/market_history.py)
PAST_MARKET_COLS = ["home_mkt_rating", "home_mkt_last", "home_mkt_n", "away_mkt_rating",
                    "away_mkt_last", "away_mkt_n", "diff_mkt_rating"]
DC_COLS = ["dc_lambda_home", "dc_lambda_away", "dc_p_home", "dc_p_draw", "dc_p_away"]
# Variables que solo existen para partidos futuros (alineación); en la tabla histórica no están
FUTURE_ONLY = ["lineup_attack_ratio", "home_lineup_attack_ratio", "away_lineup_attack_ratio",
               "absent_minutes_share", "absent_starters"]


def add_dixon_coles(df: pd.DataFrame, dc: pd.DataFrame) -> pd.DataFrame:
    """Une los goles esperados de Dixon-Coles y sus probabilidades 1X2."""
    df = df.drop(columns=[c for c in DC_COLS + ["dc_rho"] if c in df.columns])
    df = df.merge(dc[["match_id", "dc_lambda_home", "dc_lambda_away", "dc_rho"]], on="match_id", how="left").copy()
    ok = df["dc_lambda_home"].notna().to_numpy()
    probs = np.full((len(df), 3), np.nan)
    if ok.any():
        mat = score_matrix(df.loc[ok, "dc_lambda_home"], df.loc[ok, "dc_lambda_away"], df.loc[ok, "dc_rho"])
        probs[ok] = outcome_probs(mat)
    return pd.concat([df, pd.DataFrame(probs, columns=["dc_p_home", "dc_p_draw", "dc_p_away"], index=df.index)],
                     axis=1)


def load_table(path: Path | str = FEATURES_FILE, dc_path: Path | str | None = DC_FILE) -> pd.DataFrame:
    df = pd.read_csv(path, low_memory=False, parse_dates=["date"])
    if dc_path is not None and Path(dc_path).exists():
        df = add_dixon_coles(df, pd.read_csv(dc_path))
    df = df[df["result"].isin(["H", "D", "A"])].sort_values(["date", "match_id"])
    df = df.reset_index(drop=True)
    return df.assign(y=encode_result(df["result"]), total_goals=df["home_goals"] + df["away_goals"])


def feature_sets(df: pd.DataFrame) -> dict[str, list[str]]:
    """Tres juegos de variables, de menos a más información de mercado.

    - solo_estadisticas: nada de cuotas, ni del partido ni de partidos pasados.
    - sin_cuotas: además, la opinión del mercado en los partidos ANTERIORES de
      cada equipo. Funciona antes de que se publiquen las cuotas del partido.
      Es el modelo principal de la app.
    - con_cuotas: además, las cuotas del propio partido.
    """
    skip = set(MARKET_COLS) | set(PAST_MARKET_COLS) | set(FUTURE_ONLY) | {"y", "total_goals", "dc_rho"}
    stats = [c for c in feature_columns(df) if c not in skip]
    past = [c for c in PAST_MARKET_COLS if c in df.columns]
    return {"solo_estadisticas": stats, "sin_cuotas": stats + past,
            "con_cuotas": stats + past + MARKET_COLS}


def market_probs(df: pd.DataFrame, closing: bool = False) -> np.ndarray:
    """Probabilidades de las casas de apuestas sin su margen (NaN si no hay cuotas)."""
    if closing:
        odds = df[["odds_close_home", "odds_close_draw", "odds_close_away"]].to_numpy(float)
        inv = 1 / odds
        return inv / inv.sum(axis=1, keepdims=True)
    return df[["market_p_home", "market_p_draw", "market_p_away"]].to_numpy(float)


@dataclass(frozen=True)
class Fold:
    test_year: int  # año de inicio de la temporada de prueba (2024 = julio 2024 a junio 2025)

    @property
    def valid_start(self) -> pd.Timestamp:
        return pd.Timestamp(self.test_year - 1, 7, 1)

    @property
    def test_start(self) -> pd.Timestamp:
        return pd.Timestamp(self.test_year, 7, 1)

    @property
    def test_end(self) -> pd.Timestamp:
        return pd.Timestamp(self.test_year + 1, 7, 1)

    @property
    def name(self) -> str:
        return f"{self.test_year}/{str(self.test_year + 1)[-2:]}"

    def split(self, df: pd.DataFrame, min_train_date: pd.Timestamp | None = None):
        d = df["date"]
        train = d < self.valid_start
        if min_train_date is not None:
            train &= d >= min_train_date
        valid = (d >= self.valid_start) & (d < self.test_start)
        test = (d >= self.test_start) & (d < self.test_end)
        return df[train], df[valid], df[test]


# 2024/25, 2025/26 y lo que va de 2026/27: los mismos partidos de la prueba de la Fase 2
TEST_YEARS = (2024, 2025, 2026)
# La base empieza en julio de 2005. El primer año solo sirve para que las
# variables (forma, Elo, tabla) tengan historia; se entrena desde julio de 2006.
# Probado: entrenar desde 2006 en vez de 2017 bajó el Log-Loss de 1,0130 a 1,0122
# (reports/experimento_historia/).
FIRST_TRAIN_DATE = pd.Timestamp(2006, 7, 1)
