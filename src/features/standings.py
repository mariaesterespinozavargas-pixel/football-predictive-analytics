"""Tabla de posiciones antes de cada partido (solo ligas, no copas europeas).

Se usa para la "motivación": un equipo que ya no puede ganar nada ni
descender suele rotar o bajar la intensidad al final de la temporada.

Aproximaciones (se dicen en docs/VARIABLES.md):
- Desempate por diferencia de goles y luego goles a favor (cada liga tiene
  reglas propias, como el enfrentamiento directo).
- Partidos totales = 2 x (equipos - 1). En ligas con otro formato
  (Argentina, México, ligas con playoffs) es solo una referencia.
- Zona europea = primeros 4; descenso = últimos 3.
"""
from __future__ import annotations

from collections import defaultdict

import numpy as np
import pandas as pd

from src.features.data import EUROPEAN_CODES, played_mask

EUROPE_SPOTS = 4
RELEGATION_SPOTS = 3

COLS = [
    "position", "position_norm", "season_played", "season_points", "season_ppg", "season_gd",
    "games_left", "gap_leader", "gap_europe", "gap_relegation", "nothing_to_play",
]


def _table(stats: dict, teams: set) -> list[tuple]:
    rows = [(t, *stats.get(t, (0, 0, 0, 0))) for t in teams]  # pts, gd, gf, played
    return sorted(rows, key=lambda r: (-r[1], -r[2], -r[3], r[0]))


def _snapshot(stats: dict, teams: set) -> dict[int, dict]:
    table = _table(stats, teams)
    n = len(table)
    pts = [r[1] for r in table]
    total = 2 * (n - 1)
    out = {}
    for pos, (t, p, gd, gf, pl) in enumerate(table, start=1):
        left = max(total - pl, 0)
        reach = p + 3 * left
        leader = pts[0]
        eu_line = pts[min(EUROPE_SPOTS, n) - 1]
        out_eu_line = pts[EUROPE_SPOTS] if n > EUROPE_SPOTS else -1
        rel_idx = n - RELEGATION_SPOTS
        rel_line = pts[rel_idx] if 0 <= rel_idx < n else -1
        if pos == 1:
            can_title = n > 1 and not p > pts[1] + 3 * left  # título aún no asegurado
        else:
            can_title = reach >= leader
        europe_open = reach >= eu_line and not p > out_eu_line + 3 * left
        safe = p > rel_line + 3 * left if rel_idx > 0 else True
        out[t] = {
            "position": pos,
            "position_norm": (pos - 1) / (n - 1) if n > 1 else np.nan,
            "season_played": pl,
            "season_points": p,
            "season_ppg": p / pl if pl else np.nan,
            "season_gd": gd,
            "games_left": left,
            "gap_leader": leader - p,
            "gap_europe": p - eu_line,
            "gap_relegation": p - rel_line if rel_idx > 0 else np.nan,
            "nothing_to_play": int(pl > 0 and not can_title and not europe_open and safe),
        }
    return out


def standings_features(fixtures: pd.DataFrame, m: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(np.nan, index=fixtures.index,
                       columns=[f"{s}_{c}" for s in ("home", "away") for c in COLS])
    league_fx = fixtures[~fixtures["competition_code"].isin(EUROPEAN_CODES)]
    p = m[played_mask(m) & ~m["competition_code"].isin(EUROPEAN_CODES)]
    p_groups = dict(tuple(p.groupby(["competition_code", "season"])))
    # Los equipos de cada liga se conocen desde antes de empezar la temporada (calendario).
    league_all = m[~m["competition_code"].isin(EUROPEAN_CODES)]
    all_groups = dict(tuple(league_all.groupby(["competition_code", "season"])))
    values = {}
    for key, fx in league_fx.groupby(["competition_code", "season"]):
        played = p_groups.get(key, p.iloc[0:0])
        known = all_groups.get(key, played)
        teams = set(known["home_team_id"]) | set(known["away_team_id"]) \
            | set(fx["home_team_id"]) | set(fx["away_team_id"])
        stats: dict[int, tuple] = defaultdict(lambda: (0, 0, 0, 0))
        fx_by_date = {d: g for d, g in fx.groupby("date")}
        pl_by_date = {d: g for d, g in played.groupby("date")}
        for d in sorted(set(fx_by_date) | set(pl_by_date)):
            if d in fx_by_date:  # tabla ANTES de jugar los partidos de ese día
                snap = _snapshot(stats, teams)
                g = fx_by_date[d]
                for idx, h, a in zip(g.index, g["home_team_id"], g["away_team_id"]):
                    values[idx] = (snap[h], snap[a])
            if d in pl_by_date:
                g = pl_by_date[d]
                for h, a, hg, ag in zip(g["home_team_id"], g["away_team_id"], g["home_goals"], g["away_goals"]):
                    hp = 3 if hg > ag else 1 if hg == ag else 0
                    ap = 3 if ag > hg else 1 if hg == ag else 0
                    for t, pts, gf, ga in ((h, hp, hg, ag), (a, ap, ag, hg)):
                        o = stats[t]
                        stats[t] = (o[0] + pts, o[1] + gf - ga, o[2] + gf, o[3] + 1)
    if values:
        idx = list(values)
        for s, k in (("home", 0), ("away", 1)):
            frame = pd.DataFrame([values[i][k] for i in idx], index=idx)
            for c in COLS:
                out.loc[idx, f"{s}_{c}"] = frame[c].values
    out["diff_position_norm"] = out["home_position_norm"] - out["away_position_norm"]
    return out
