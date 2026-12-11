"""Cómo se juega en cada liga, según sus últimos dos años.

No todas las ligas son iguales: en la Ligue 2 o la Serie B hay muchos más
empates que en la Bundesliga, y en Holanda se marcan más goles que en
Grecia. El modelo necesita saberlo para no tratar igual un partido parejo
en una liga cerrada que en una liga abierta.

Para cada partido se miran los partidos de la misma competición jugados
en los 730 días anteriores (sin contar el mismo día).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.features.data import played_mask

WINDOW_DAYS = 730
MIN_MATCHES = 50
COLS = ["league_home_rate", "league_draw_rate", "league_goals", "league_home_goal_share", "league_n"]

# Valores de todas las ligas juntas (2016-2026), para ligas sin historia suficiente
DEFAULTS = {"league_home_rate": 0.44, "league_draw_rate": 0.26, "league_goals": 2.65,
            "league_home_goal_share": 0.56}


def league_features(fixtures: pd.DataFrame, m: pd.DataFrame) -> pd.DataFrame:
    p = m[played_mask(m)]
    daily = pd.DataFrame({
        "competition_code": p["competition_code"].values,
        "date": p["date"].values,
        "n": 1.0,
        "home_win": (p["home_goals"] > p["away_goals"]).astype(float).values,
        "draw": (p["home_goals"] == p["away_goals"]).astype(float).values,
        "home_goals": p["home_goals"].astype(float).values,
        "goals": (p["home_goals"] + p["away_goals"]).astype(float).values,
    }).groupby(["competition_code", "date"]).sum().reset_index()

    out = pd.DataFrame(np.nan, index=fixtures.index, columns=COLS)
    sums = ["n", "home_win", "draw", "home_goals", "goals"]
    for code, fx in fixtures.groupby("competition_code"):
        d = daily[daily["competition_code"] == code].sort_values("date")
        if d.empty:
            continue
        dates = d["date"].values.astype("datetime64[ns]")
        cum = np.vstack([np.zeros(len(sums)), d[sums].cumsum().values])
        fdates = fx["date"].values.astype("datetime64[ns]")
        # Partidos con fecha < día del partido y >= día - 730
        hi = np.searchsorted(dates, fdates, side="left")
        lo = np.searchsorted(dates, fdates - np.timedelta64(WINDOW_DAYS, "D"), side="left")
        tot = cum[hi] - cum[lo]
        n = tot[:, 0]
        with np.errstate(invalid="ignore", divide="ignore"):
            out.loc[fx.index, "league_home_rate"] = tot[:, 1] / n
            out.loc[fx.index, "league_draw_rate"] = tot[:, 2] / n
            out.loc[fx.index, "league_goals"] = tot[:, 4] / n
            out.loc[fx.index, "league_home_goal_share"] = tot[:, 3] / tot[:, 4]
        out.loc[fx.index, "league_n"] = n
    out["league_n"] = out["league_n"].fillna(0)
    few = out["league_n"] < MIN_MATCHES
    for c, v in DEFAULTS.items():
        out.loc[few, c] = v
    return out
