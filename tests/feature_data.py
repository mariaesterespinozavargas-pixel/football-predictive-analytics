"""Datos de prueba pequeños y conocidos para las variables."""
from __future__ import annotations

import itertools

import numpy as np
import pandas as pd

from src.features.data import prepare_matches


def synthetic_league(n_teams: int = 6, seed: int = 0, start: str = "2024-08-03") -> pd.DataFrame:
    """Liga a doble vuelta con resultados al azar, un partido por equipo cada 7 días,
    más dos partidos de Champions entre semana."""
    rng = np.random.default_rng(seed)
    teams = list(range(1, n_teams + 1))
    pairs = list(itertools.permutations(teams, 2))
    rng.shuffle(pairs)
    # Repartir en jornadas donde cada equipo juega una vez
    rounds: list[list[tuple[int, int]]] = []
    left = pairs[:]
    while left:
        used, rnd, rest = set(), [], []
        for h, a in left:
            if h in used or a in used:
                rest.append((h, a))
            else:
                rnd.append((h, a))
                used |= {h, a}
        rounds.append(rnd)
        left = rest
    rows, mid = [], 1
    d0 = pd.Timestamp(start)
    for r, rnd in enumerate(rounds):
        for h, a in rnd:
            rows.append(_row(mid, "E0", "England", d0 + pd.Timedelta(days=7 * r), h, a,
                             int(rng.poisson(1.5)), int(rng.poisson(1.1))))
            mid += 1
    # Champions: equipo 1 juega un miércoles
    rows.append(_row(mid, "UCL", None, d0 + pd.Timedelta(days=7 * 3 + 4), 1, 99, 2, 0, source="openfootball"))
    return prepare_matches(pd.DataFrame(rows))


def _row(mid, code, country, d, h, a, hg, ag, source="football-data"):
    return {
        "match_id": mid, "competition_code": code, "competition_country": country,
        "competition_level": 1, "season": "2024/25", "date": d, "time": "15:00",
        "round": "Group A" if code == "UCL" else None, "home_team_id": h, "away_team_id": a,
        "home_country": "Spain" if h == 99 else "England", "away_country": "Spain" if a == 99 else "England",
        "neutral": 0, "status": "played", "home_goals": hg, "away_goals": ag,
        "home_shots": 10 + hg, "away_shots": 8 + ag, "home_shots_target": 4, "away_shots_target": 3,
        "home_corners": 5, "away_corners": 4, "odds_home": 2.0, "odds_draw": 3.4, "odds_away": 3.8,
        "odds_close_home": 2.1, "odds_close_draw": 3.3, "odds_close_away": 3.6, "source": source,
    }
