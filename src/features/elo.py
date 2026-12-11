"""Fuerza de los equipos con rating Elo.

Hay dos fuentes:
1. ClubElo (tabla elo_ratings), cuando se descargue desde la PC. Es la
   referencia para comparar ligas distintas.
2. Respaldo: un Elo propio calculado con los partidos de la base. Se usa
   mientras la tabla de ClubElo esté vacía o si a algún equipo le falta.

Elo propio (fórmula de World Football Elo Ratings, eloratings.net):
  esperado = 1 / (1 + 10^(-(R_local + ventaja - R_visit) / 400))
  nuevo    = R + K * G * (resultado - esperado)
con K = 20, ventaja de localía = 65 puntos (0 en campo neutral) y G según
la diferencia de goles: 1 (0-1 gol), 1.5 (2 goles), (11 + dif) / 8 (3 o más).
Un equipo nuevo empieza con el promedio actual de su liga (1500 si es la
primera vez que aparece la liga o si llega desde una copa europea).
"""
from __future__ import annotations

from collections import defaultdict
from datetime import timedelta

import numpy as np
import pandas as pd

from src.features.data import EUROPEAN_CODES, asof_before, played_mask

BASE = 1500.0
K = 20.0
HOME_ADV = 65.0


def expected_score(r_home: float, r_away: float, neutral: int | bool = 0) -> float:
    adv = 0.0 if neutral else HOME_ADV
    return 1.0 / (1.0 + 10 ** (-(r_home + adv - r_away) / 400.0))


def goal_multiplier(gd: int) -> float:
    gd = abs(int(gd))
    if gd <= 1:
        return 1.0
    if gd == 2:
        return 1.5
    return (11.0 + gd) / 8.0


def compute_internal_elo(m: pd.DataFrame) -> pd.DataFrame:
    """Rating de cada equipo justo DESPUÉS de cada partido jugado.

    Devuelve columnas: team_id, date, elo (una fila por equipo y partido).
    """
    p = m[played_mask(m)].sort_values(["date", "match_id"])
    rating: dict[int, float] = {}
    league_teams: dict[str, set[int]] = defaultdict(set)
    # Arreglos ya reservados (dos filas por partido) en vez de una lista de tuplas:
    # con 230.000 partidos la lista ocupaba unos 120 MB.
    n = len(p)
    out_team = np.empty(2 * n, dtype="int64")
    out_elo = np.empty(2 * n, dtype="float64")
    i = 0
    for code, h, a, hg, ag, neu in zip(
        p["competition_code"].values, p["home_team_id"].values,
        p["away_team_id"].values, p["home_goals"].values, p["away_goals"].values,
        p["neutral"].values,
    ):
        for t in (h, a):
            if t not in rating:
                mates = [rating[x] for x in league_teams[code] if x in rating]
                rating[t] = float(np.mean(mates)) if mates and code not in EUROPEAN_CODES else BASE
            league_teams[code].add(t)
        exp = expected_score(rating[h], rating[a], neu)
        res = 1.0 if hg > ag else 0.5 if hg == ag else 0.0
        delta = K * goal_multiplier(hg - ag) * (res - exp)
        rating[h] += delta
        rating[a] -= delta
        out_team[i], out_elo[i] = h, rating[h]
        out_team[i + 1], out_elo[i + 1] = a, rating[a]
        i += 2
    return pd.DataFrame({"team_id": out_team, "date": np.repeat(p["date"].values, 2), "elo": out_elo})


def _clubelo_lookup(fixtures: pd.DataFrame, team_col: str, clubelo: pd.DataFrame) -> pd.Series:
    """Rating de ClubElo vigente el día ANTERIOR al partido (para no ver el propio partido)."""
    if clubelo is None or clubelo.empty:
        return pd.Series(np.nan, index=fixtures.index)
    ce = clubelo.copy()
    ce["valid_from"] = pd.to_datetime(ce["valid_from"]).dt.as_unit("us")
    ce["valid_to"] = pd.to_datetime(ce["valid_to"]).dt.as_unit("us")
    look = fixtures[["date", team_col]].copy()
    look["date"] = look["date"] - timedelta(days=1)
    # Último tramo que empieza antes o el mismo día de la fecha de consulta
    tmp = ce.rename(columns={"valid_from": "date"})[["team_id", "date", "elo", "valid_to"]]
    tmp["date"] = tmp["date"] - timedelta(days=1)  # asof_before es estricto
    got = asof_before(look, tmp, by=(team_col, "team_id"))
    ok = got["valid_to"] >= look["date"]
    return got["elo"].where(ok)


def elo_features(fixtures: pd.DataFrame, m: pd.DataFrame, clubelo: pd.DataFrame | None = None,
                 states: pd.DataFrame | None = None) -> pd.DataFrame:
    """states: compute_internal_elo ya calculado (la API lo guarda para no repetirlo)."""
    if states is None:
        states = compute_internal_elo(m)
    out = pd.DataFrame(index=fixtures.index)
    internal = {}
    for side in ("home", "away"):
        internal[side] = asof_before(fixtures, states, by=(f"{side}_team_id", "team_id"))["elo"]
    ce_h = _clubelo_lookup(fixtures, "home_team_id", clubelo)
    ce_a = _clubelo_lookup(fixtures, "away_team_id", clubelo)
    both_ce = ce_h.notna() & ce_a.notna()
    # Las dos escalas no se mezclan: ClubElo solo si ambos equipos lo tienen.
    out["home_elo"] = np.where(both_ce, ce_h, internal["home"].fillna(BASE))
    out["away_elo"] = np.where(both_ce, ce_a, internal["away"].fillna(BASE))
    out["elo_is_clubelo"] = both_ce.astype(int)
    out["home_elo_known"] = (both_ce | internal["home"].notna()).astype(int)
    out["away_elo_known"] = (both_ce | internal["away"].notna()).astype(int)
    out["elo_diff"] = out["home_elo"] - out["away_elo"]
    adv = np.where(fixtures["neutral"].values == 1, 0.0, HOME_ADV)
    out["elo_exp_home"] = 1.0 / (1.0 + 10 ** (-(out["elo_diff"] + adv) / 400.0))
    return out
