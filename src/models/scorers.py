"""Probabilidad de que cada jugador marque al menos un gol.

Idea: los goles del equipo se reparten entre los jugadores según lo que
cada uno suele aportar.

1. Goles por 90 minutos de cada jugador en la temporada. Si hay xG
   (Understat), se usa la media entre goles y xG, porque el xG cambia
   menos por suerte.
2. Con pocos minutos el número es poco confiable, así que se mezcla con
   un valor típico de su puesto (delantero, medio, defensa), como si
   hubiera jugado PRIOR_90S partidos más con ese valor.
3. Su parte de los goles del equipo = su tasa / suma de tasas del once.
4. Goles esperados del jugador = parte x goles esperados del equipo en
   este partido x minutos esperados / 90.
5. P(marca) = 1 - exp(-goles esperados del jugador)   (Poisson)

Necesita la tabla player_season_stats (FBref o Understat). Mientras esté
vacía, la app muestra "sin datos de jugadores" y no inventa nombres.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

PRIOR_90S = 5.0
# Goles por 90 minutos típicos de cada puesto en las grandes ligas (aproximados)
POSITION_PRIOR = {"FW": 0.40, "MF": 0.12, "DF": 0.04, "GK": 0.0}
DEFAULT_PRIOR = 0.12
STARTER_MINUTES = 80.0


def _position_group(pos) -> str:
    if not isinstance(pos, str) or not pos:
        return ""
    p = pos.upper()
    for key in ("GK", "FW", "MF", "DF"):
        if p.startswith(key):
            return key
    if p[0] in "FS":  # Understat: F, S (delanteros)
        return "FW"
    if p[0] == "M":
        return "MF"
    if p[0] == "D":
        return "DF"
    if p[0] == "G":
        return "GK"
    return ""


def player_goal_rates(stats: pd.DataFrame) -> pd.DataFrame:
    """stats: player_id, name, position, minutes, goals y opcionalmente xg."""
    s = stats.copy()
    # pd.to_numeric: con datos de FBref la columna xg llega vacía (None) y pandas la deja como texto
    s["minutes"] = pd.to_numeric(s["minutes"], errors="coerce").fillna(0).astype(float)
    s["goals"] = pd.to_numeric(s["goals"], errors="coerce").fillna(0).astype(float)
    if "xg" in s.columns:
        s["xg"] = pd.to_numeric(s["xg"], errors="coerce")
    base = s["goals"]
    if "xg" in s.columns and s["xg"].notna().any():
        base = np.where(s["xg"].notna(), 0.5 * s["goals"] + 0.5 * s["xg"].fillna(0), s["goals"])
    group = s.get("position", pd.Series(index=s.index, dtype=object)).map(_position_group)
    prior = group.map(POSITION_PRIOR).fillna(DEFAULT_PRIOR)
    n90 = s["minutes"] / 90
    s["goals_per90"] = (base + PRIOR_90S * prior) / (n90 + PRIOR_90S)
    s["position_group"] = group
    return s


def scorer_probabilities(stats: pd.DataFrame, team_expected_goals: float,
                         expected_minutes: dict | None = None, top: int | None = 10) -> pd.DataFrame:
    """Ranking de goleadores de un equipo para un partido.

    expected_minutes: {player_id: minutos}. Sin alineación se usan los 11
    jugadores con más minutos de la temporada, con 80 minutos cada uno.
    """
    s = player_goal_rates(stats)
    if expected_minutes is None:
        s = s.sort_values("minutes", ascending=False).head(11)
        s["exp_minutes"] = STARTER_MINUTES
    else:
        s["exp_minutes"] = s["player_id"].map(expected_minutes).fillna(0)
        s = s[s["exp_minutes"] > 0]
    if s.empty:
        return s.assign(exp_goals=[], p_score=[])
    contrib = s["goals_per90"] * s["exp_minutes"] / 90
    share = contrib / contrib.sum()
    s["exp_goals"] = (share * team_expected_goals).astype(float)
    s["p_score"] = 1 - np.exp(-s["exp_goals"])
    s = s.sort_values("p_score", ascending=False)
    return s.head(top) if top else s
