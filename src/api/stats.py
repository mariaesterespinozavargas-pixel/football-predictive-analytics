"""Datos para los gráficos de la pestaña "Estadísticas".

Todo sale de partidos jugados ANTES de la fecha del análisis. Si una liga
no trae córners, el valor queda vacío (None) en lugar de un cero.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.features.data import played_mask

LAST_N = 10


def _f(v) -> float | None:
    return None if v is None or pd.isna(v) else round(float(v), 2)


def _team_rows(m: pd.DataFrame, team_id: int) -> pd.DataFrame:
    """Partidos de un equipo vistos desde ese equipo."""
    home = m[m["home_team_id"] == team_id]
    away = m[m["away_team_id"] == team_id]
    parts = []
    for df, side, opp in ((home, "home", "away"), (away, "away", "home")):
        parts.append(pd.DataFrame({
            "date": df["date"], "competition": df["competition_code"],
            "venue": np.where(df["neutral"] == 1, "N", "L" if side == "home" else "V"),
            "opponent_id": df[f"{opp}_team_id"],
            "gf": df[f"{side}_goals"], "ga": df[f"{opp}_goals"],
            "corners_f": df[f"{side}_corners"], "corners_a": df[f"{opp}_corners"],
            "season": df["season"],
        }))
    out = pd.concat(parts).sort_values("date")
    out["result"] = np.select([out["gf"] > out["ga"], out["gf"] == out["ga"]], ["G", "E"], "P")
    out["points"] = out["result"].map({"G": 3, "E": 1, "P": 0})
    return out


def _summary(rows: pd.DataFrame) -> dict:
    n = len(rows)
    if n == 0:
        return {"partidos": 0, "puntos_por_partido": None, "goles_a_favor": None, "goles_en_contra": None,
                "corners_a_favor": None, "corners_en_contra": None, "victorias": 0, "empates": 0, "derrotas": 0}
    return {
        "partidos": int(n),
        "puntos_por_partido": _f(rows["points"].mean()),
        "goles_a_favor": _f(rows["gf"].mean()),
        "goles_en_contra": _f(rows["ga"].mean()),
        "corners_a_favor": _f(rows["corners_f"].mean()),
        "corners_en_contra": _f(rows["corners_a"].mean()),
        "victorias": int((rows["result"] == "G").sum()),
        "empates": int((rows["result"] == "E").sum()),
        "derrotas": int((rows["result"] == "P").sum()),
    }


def team_stats(m: pd.DataFrame, team_id: int, before: pd.Timestamp, season: str, venue: str,
               names: dict[int, str]) -> dict:
    """venue: "L" para el local (se mira cómo juega en casa) o "V" para el visitante."""
    past = m[played_mask(m) & (m["date"] < before)]
    rows = _team_rows(past, team_id)
    last = rows.tail(LAST_N)
    at_venue = rows[rows["venue"] == venue]
    this_season = rows[rows["season"] == season]
    return {
        "ultimos_partidos": [
            {"fecha": r.date.date().isoformat(), "competicion": r.competition, "condicion": r.venue,
             "rival": names.get(int(r.opponent_id), str(r.opponent_id)),
             "goles_a_favor": int(r.gf), "goles_en_contra": int(r.ga), "resultado": r.result}
            for r in last.itertuples()
        ],
        "ultimos_10": _summary(last),
        "temporada": _summary(this_season),
        "temporada_en_esta_condicion": _summary(this_season[this_season["venue"] == venue]),
        "ultimos_10_en_esta_condicion": _summary(at_venue.tail(LAST_N)),
    }


def head_to_head(m: pd.DataFrame, home_id: int, away_id: int, before: pd.Timestamp,
                 names: dict[int, str], n: int = LAST_N) -> dict:
    past = m[played_mask(m) & (m["date"] < before)]
    pair = past[((past["home_team_id"] == home_id) & (past["away_team_id"] == away_id))
                | ((past["home_team_id"] == away_id) & (past["away_team_id"] == home_id))].tail(n)
    games = [
        {"fecha": r.date.date().isoformat(), "competicion": r.competition_code,
         "local": names.get(int(r.home_team_id)), "visitante": names.get(int(r.away_team_id)),
         "goles_local": int(r.home_goals), "goles_visitante": int(r.away_goals)}
        for r in pair.itertuples()
    ]
    gf = np.where(pair["home_team_id"] == home_id, pair["home_goals"], pair["away_goals"])
    ga = np.where(pair["home_team_id"] == home_id, pair["away_goals"], pair["home_goals"])
    return {
        "partidos": games,
        "victorias_equipo_local": int((gf > ga).sum()),
        "empates": int((gf == ga).sum()),
        "victorias_equipo_visitante": int((gf < ga).sum()),
    }


def enteros_que_suman_100(valores: dict) -> dict:
    """Porcentajes enteros que suman exactamente 100 (método del resto mayor).

    Redondear cada número por separado puede dar 101 % (64 + 22 + 15). Se
    redondea hacia abajo y los puntos que faltan van a los que tenían el
    decimal más grande. La interfaz tiene la misma función en
    frontend/formato.py para análisis viejos que no traen este campo."""
    total = sum(valores.values()) or 1
    crudos = {k: v * 100 / total for k, v in valores.items()}
    out = {k: int(v) for k, v in crudos.items()}
    faltan = 100 - sum(out.values())
    for k in sorted(crudos, key=lambda k: crudos[k] - out[k], reverse=True)[:faltan]:
        out[k] += 1
    return out
