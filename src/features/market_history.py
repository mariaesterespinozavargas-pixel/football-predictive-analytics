"""Lo que el mercado pensaba de cada equipo en sus partidos ANTERIORES.

Las cuotas de un partido ya jugado resumen información que no está en los
goles: lesiones, cambios de entrenador, fichajes, la calidad real de un
equipo que viene perdiendo por mala suerte. Esa opinión pasada se puede
usar sin problema antes de un partido nuevo, porque ya es historia: no
hace falta que existan cuotas para el partido que se analiza.

Para cada partido anterior del equipo se toma su "superioridad esperada"
según las cuotas: probabilidad de ganar menos probabilidad de perder.
Como jugar de local la infla, se le resta la mitad de la ventaja local
media de su liga (y se suma cuando juega fuera). Después se promedia con
peso exponencial (span 10), igual que la forma.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.features.data import asof_before, played_mask

COLS = ["mkt_rating", "mkt_last", "mkt_n"]


def _implied(m: pd.DataFrame) -> pd.DataFrame:
    pre = m[["odds_home", "odds_draw", "odds_away"]].to_numpy(float)
    close = m[["odds_close_home", "odds_close_draw", "odds_close_away"]].to_numpy(float)
    use_close = np.isnan(pre).any(axis=1)
    odds = np.where(use_close[:, None], close, pre)
    inv = 1 / odds
    p = inv / inv.sum(axis=1, keepdims=True)
    return pd.DataFrame(p, columns=["ph", "pd", "pa"], index=m.index)


def market_history_features(fixtures: pd.DataFrame, m: pd.DataFrame) -> pd.DataFrame:
    p = m[played_mask(m)].copy()
    p[["ph", "pd", "pa"]] = _implied(p)
    p = p.dropna(subset=["ph"]).sort_values(["date", "match_id"])
    sup = p["ph"] - p["pa"]
    # Ventaja local media de la liga hasta el partido (las cuotas no son resultados: no hay fuga)
    neutral = p["neutral"].to_numpy() == 1
    league_adv = sup.where(~neutral).groupby(p["competition_code"]).transform(
        lambda s: s.expanding().mean()).fillna(0.2)
    half = np.where(neutral, 0.0, league_adv / 2)
    long = pd.concat([
        pd.DataFrame({"team_id": p["home_team_id"].values, "date": p["date"].values,
                      "match_id": p["match_id"].values, "sup": (sup - half).values}),
        pd.DataFrame({"team_id": p["away_team_id"].values, "date": p["date"].values,
                      "match_id": p["match_id"].values, "sup": (-sup + half).values}),
    ]).sort_values(["team_id", "date", "match_id"]).reset_index(drop=True)
    g = long.groupby("team_id")["sup"]
    states = pd.DataFrame({
        "team_id": long["team_id"], "date": long["date"],
        "mkt_rating": g.transform(lambda s: s.ewm(span=10).mean()),
        "mkt_last": long["sup"],
        "mkt_n": np.minimum(g.cumcount() + 1, 10),
    })
    # Un estado por equipo y día (si jugó dos veces el mismo día, queda el último)
    states = states.groupby(["team_id", "date"]).last().reset_index()
    out = {}
    for side in ("home", "away"):
        s = asof_before(fixtures, states, by=(f"{side}_team_id", "team_id"))
        for c in COLS:
            out[f"{side}_{c}"] = s[c].values
    out = pd.DataFrame(out, index=fixtures.index)
    out["home_mkt_n"] = out["home_mkt_n"].fillna(0)
    out["away_mkt_n"] = out["away_mkt_n"].fillna(0)
    out["diff_mkt_rating"] = out["home_mkt_rating"] - out["away_mkt_rating"]
    return out
