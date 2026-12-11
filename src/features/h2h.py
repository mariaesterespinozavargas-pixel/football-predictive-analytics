"""Historial directo (H2H) con respaldo cuando hay pocos enfrentamientos.

Se toman los últimos 6 enfrentamientos ANTERIORES a la fecha, en cualquier
competición y cancha. Con pocos partidos el H2H dice poco, así que se
mezcla con un valor de respaldo (forma de los últimos 10 partidos + Elo):

  h2h_score_adj = (n * h2h_score + PRIOR_WEIGHT * respaldo) / (n + PRIOR_WEIGHT)

h2h_score es el promedio de resultados del local en esos partidos
(1 = ganó, 0.5 = empate, 0 = perdió). Con n = 0 queda solo el respaldo.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.features.data import asof_before, played_mask

H2H_WINDOW = 6
PRIOR_WEIGHT = 3.0
MIN_RELIABLE = 3


def _pair_states(m: pd.DataFrame) -> pd.DataFrame:
    """Después de cada enfrentamiento, resumen desde el punto de vista del equipo de id menor."""
    p = m[played_mask(m)]
    lo = np.minimum(p["home_team_id"], p["away_team_id"]).astype("int64")
    hi = np.maximum(p["home_team_id"], p["away_team_id"]).astype("int64")
    lo_is_home = p["home_team_id"].values == lo.values
    lo_gf = np.where(lo_is_home, p["home_goals"], p["away_goals"]).astype(float)
    lo_ga = np.where(lo_is_home, p["away_goals"], p["home_goals"]).astype(float)
    t = pd.DataFrame({
        "pair": lo.values * 1_000_000 + hi.values,
        "date": p["date"].values,
        "lo_score": np.select([lo_gf > lo_ga, lo_gf == lo_ga], [1.0, 0.5], 0.0),
        "lo_gd": lo_gf - lo_ga,
        "goals": lo_gf + lo_ga,
    }).sort_values(["pair", "date"])
    g = t.groupby("pair")
    roll = g[["lo_score", "lo_gd", "goals"]].rolling(H2H_WINDOW, min_periods=1).mean()
    roll = roll.reset_index(level=0, drop=True).reindex(t.index)
    return pd.DataFrame({
        "pair": t["pair"], "date": t["date"],
        "h2h_n": np.minimum(g.cumcount() + 1, H2H_WINDOW),
        "lo_score": roll["lo_score"], "lo_gd": roll["lo_gd"], "h2h_goals": roll["goals"],
    })


def h2h_features(fixtures: pd.DataFrame, m: pd.DataFrame, prior_score: pd.Series) -> pd.DataFrame:
    """prior_score: resultado esperado del local según forma + Elo (entre 0 y 1)."""
    h, a = fixtures["home_team_id"].astype("int64"), fixtures["away_team_id"].astype("int64")
    lo, hi = np.minimum(h, a), np.maximum(h, a)
    fx = fixtures[["date"]].assign(pair=lo * 1_000_000 + hi)
    s = asof_before(fx, _pair_states(m), by=("pair", "pair"))
    home_is_lo = (h == lo).values
    out = pd.DataFrame(index=fixtures.index)
    out["h2h_n"] = s["h2h_n"].fillna(0)
    out["h2h_score"] = np.where(home_is_lo, s["lo_score"], 1 - s["lo_score"])
    out["h2h_gd"] = np.where(home_is_lo, s["lo_gd"], -s["lo_gd"])
    out["h2h_goals"] = s["h2h_goals"]
    out["h2h_days_since"] = (fixtures["date"] - s["ref_date"]).dt.days
    n = out["h2h_n"]
    out["h2h_score_adj"] = (n * out["h2h_score"].fillna(0) + PRIOR_WEIGHT * prior_score) / (n + PRIOR_WEIGHT)
    out["h2h_reliable"] = (n >= MIN_RELIABLE).astype(int)
    return out
