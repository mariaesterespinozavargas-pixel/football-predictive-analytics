"""Calidad de la alineación y bajas.

Usa estadísticas por jugador (tabla player_season_stats). Mientras esa
tabla esté vacía (FBref/Understat todavía no se descargaron), todas estas
variables quedan vacías y lineup_known = 0: el modelo trabaja sin ellas y
no se inventa nada.

- Once habitual: los 11 jugadores con más minutos en la temporada actual
  del equipo (si aún no hay datos de esa temporada, la anterior).
- Aporte ofensivo de un jugador = goles por 90 min + 0.1 x tiros por 90 min.
  Con menos de 270 minutos se mezcla con el promedio del equipo para no
  exagerar rachas cortas.
- Sin alineación, la usuaria puede escribir "bajas conocidas": se quitan
  del once habitual y entra el siguiente jugador con más minutos.
- lineup_attack_ratio = aporte del once confirmado / aporte del once habitual.
- absent_minutes_share = parte de los minutos del once habitual que falta
  en la alineación (bajas, rotación o lesiones).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from rapidfuzz import fuzz, process, utils

MIN_MINUTES = 270
SHOT_WEIGHT = 0.1
FUZZY_MIN = 80

EMPTY = {
    "player_data_known": 0,
    "lineup_known": 0,
    "lineup_attack_ratio": np.nan,
    "absent_minutes_share": np.nan,
    "absent_starters": np.nan,
}


def player_values(stats: pd.DataFrame) -> pd.DataFrame:
    """Aporte ofensivo por 90 minutos de cada jugador de una plantilla."""
    s = stats.copy()
    s["minutes"] = s["minutes"].fillna(0).astype(float)
    s["goals"] = s["goals"].fillna(0).astype(float)
    s["shots"] = s["shots"].fillna(0).astype(float)
    mins = s["minutes"].clip(lower=1)
    raw = (s["goals"] + SHOT_WEIGHT * s["shots"]) * 90 / mins
    team_avg = (s["goals"].sum() + SHOT_WEIGHT * s["shots"].sum()) * 90 / max(s["minutes"].sum(), 1)
    w = (s["minutes"] / MIN_MINUTES).clip(upper=1)
    s["attack90"] = w * raw + (1 - w) * team_avg
    return s


def squad_for(stats: pd.DataFrame, team_id: int, season: str, prev_season: str | None) -> pd.DataFrame:
    sq = stats[(stats["team_id"] == team_id) & (stats["season"] == season)]
    if sq["minutes"].fillna(0).sum() == 0 and prev_season:
        sq = stats[(stats["team_id"] == team_id) & (stats["season"] == prev_season)]
    sq = sq.groupby(["player_id", "name"], as_index=False)[["minutes", "goals", "shots"]].sum()
    return player_values(sq) if not sq.empty else sq


def usual_xi(squad: pd.DataFrame) -> pd.DataFrame:
    return squad.sort_values("minutes", ascending=False).head(11)


def match_names(names: list[str], squad: pd.DataFrame) -> list[int]:
    """Empareja nombres escritos (o leídos de una captura) con la plantilla."""
    ids = []
    choices = dict(zip(squad["player_id"], squad["name"]))
    for n in names:
        hit = process.extractOne(n, choices, scorer=fuzz.WRatio, processor=utils.default_process)
        if hit and hit[1] >= FUZZY_MIN:
            ids.append(hit[2])
    return ids


def lineup_features(squad: pd.DataFrame, lineup_ids: list[int] | None = None,
                    absent_ids: list[int] | None = None) -> dict:
    """Variables para un equipo. Sin datos de jugadores devuelve vacíos."""
    if squad is None or squad.empty or squad["minutes"].sum() == 0:
        return dict(EMPTY)
    xi = usual_xi(squad)
    usual_attack = xi["attack90"].sum()
    usual_minutes = xi["minutes"].sum()
    if lineup_ids:
        chosen = squad[squad["player_id"].isin(lineup_ids)]
        missing = xi[~xi["player_id"].isin(lineup_ids)]
        # Si faltan jugadores en la lista, se completan con el promedio del once habitual
        attack = chosen["attack90"].sum() + max(11 - len(chosen), 0) * (usual_attack / 11)
    else:
        missing = xi[xi["player_id"].isin(absent_ids or [])]
        replacements = squad[~squad["player_id"].isin(xi["player_id"])]
        replacements = replacements[~replacements["player_id"].isin(absent_ids or [])]
        best = replacements.sort_values("minutes", ascending=False).head(len(missing))
        attack = usual_attack - missing["attack90"].sum() + best["attack90"].sum()
    return {
        "player_data_known": 1,
        "lineup_known": int(bool(lineup_ids)),
        "lineup_attack_ratio": attack / usual_attack if usual_attack > 0 else np.nan,
        "absent_minutes_share": missing["minutes"].sum() / usual_minutes if usual_minutes else np.nan,
        "absent_starters": float(len(missing)),
    }
