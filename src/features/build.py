"""Une todas las variables en una sola tabla.

- training_table(engine): una fila por partido jugado, con sus variables
  (calculadas solo con partidos anteriores) y el resultado real. Es la
  tabla con la que se entrenan los modelos de la Fase 3.
- fixture_features(engine, ...): las mismas variables para un partido que
  todavía no se jugó (lo que pide la interfaz).

Los dos caminos usan exactamente el mismo código (build_features), así el
modelo ve en producción lo mismo que vio al entrenar.
"""
from __future__ import annotations

from datetime import date as Date

import numpy as np
import pandas as pd
from sqlalchemy import text
from sqlalchemy.engine import Engine

from src import database as db
from src.features import lineup as lu
from src.features.data import load_matches, played_mask, prepare_matches, team_long
from src.features.elo import elo_features
from src.features.form import form_features
from src.features.h2h import h2h_features
from src.features.league import league_features
from src.features.market_history import market_history_features
from src.features.schedule import schedule_features
from src.features.standings import standings_features
from src.features.travel import travel_features
from src.seasons import season_for_date, season_label, season_start_year

ID_COLS = ["match_id", "date", "season", "competition_code", "home_team_id", "away_team_id"]
MAX_DAYS = 60
TARGET_COLS = [
    "home_goals", "away_goals", "result", "home_corners", "away_corners",
    "home_shots", "away_shots", "odds_close_home", "odds_close_draw", "odds_close_away",
]


def market_features(fixtures: pd.DataFrame) -> pd.DataFrame:
    """Probabilidades implícitas en las cuotas (sin el margen de la casa de apuestas).

    Se usan las cuotas promedio publicadas antes del partido. Las ligas extra
    de Football-Data solo traen cuotas de cierre (justo antes del inicio):
    en ese caso se usan esas y market_is_closing = 1. Las cuotas no
    contienen el resultado, solo la expectativa del mercado.
    """
    out = pd.DataFrame(index=fixtures.index)
    pre = pd.DataFrame({k: fixtures[f"odds_{k}"].astype(float) for k in ("home", "draw", "away")})
    close = pd.DataFrame({k: fixtures[f"odds_close_{k}"].astype(float) for k in ("home", "draw", "away")})
    use_close = pre.isna().any(axis=1) & close.notna().all(axis=1)
    odds = pre.mask(use_close, close)
    inv = 1 / odds
    total = inv.sum(axis=1, min_count=3)
    for k in ("home", "draw", "away"):
        out[f"market_p_{k}"] = inv[k] / total
    out["market_known"] = total.notna().astype(int)
    out["market_is_closing"] = use_close.astype(int)
    return out


def build_features(m: pd.DataFrame, fixtures: pd.DataFrame, clubelo: pd.DataFrame | None = None,
                   stadiums: pd.DataFrame | None = None) -> pd.DataFrame:
    """Variables de cada partido de `fixtures` usando solo el pasado de `m`."""
    fixtures = prepare_matches(fixtures)
    long = team_long(m)
    parts = [
        fixtures[[c for c in ID_COLS if c in fixtures]],
        form_features(fixtures, long),
        elo_features(fixtures, m, clubelo),
        schedule_features(fixtures, m),
        standings_features(fixtures, m),
        travel_features(fixtures, stadiums),
        league_features(fixtures, m),
        market_history_features(fixtures, m),
        market_features(fixtures),
    ]
    out = pd.concat(parts, axis=1)
    # Respaldo del H2H: Elo + forma de los últimos 10 partidos (resultado esperado del local, 0-1)
    form_prior = (0.5 + (out["home_form10_ppg"] - out["away_form10_ppg"]) / 6).clip(0, 1)
    prior = ((out["elo_exp_home"] + form_prior) / 2).fillna(out["elo_exp_home"])
    out = pd.concat([out, h2h_features(fixtures, m, prior)], axis=1)
    extra = {}
    for s in ("home", "away"):
        extra[f"{s}_rotation_risk"] = (
            (out[f"{s}_rotation_calendar"] == 1) | (out[f"{s}_nothing_to_play"] == 1)
        ).astype(int)
        # Más de 60 días sin jugar = vuelve de otra liga o del receso: da lo mismo el número exacto
        for c in ("days_rest", "days_to_next"):
            out[f"{s}_{c}"] = out[f"{s}_{c}"].clip(upper=MAX_DAYS)
    extra["diff_days_rest"] = out["home_days_rest"] - out["away_days_rest"]
    return pd.concat([out, pd.DataFrame(extra, index=out.index)], axis=1).copy()


def feature_columns(df: pd.DataFrame) -> list[str]:
    """Columnas numéricas que pueden entrar a un modelo."""
    skip = set(ID_COLS) | set(TARGET_COLS)
    return [c for c in df.columns if c not in skip and pd.api.types.is_numeric_dtype(df[c])]


def _read_optional(engine: Engine, table) -> pd.DataFrame:
    try:
        return db.read_table(engine, table)
    except Exception:  # tabla inexistente en una base vieja
        return pd.DataFrame()


def training_table(engine: Engine, min_date: str | None = None) -> pd.DataFrame:
    m = load_matches(engine)
    fixtures = m[played_mask(m)]
    if min_date:
        fixtures = fixtures[fixtures["date"] >= pd.Timestamp(min_date)]
    feats = build_features(m, fixtures, _read_optional(engine, db.elo_ratings),
                           _read_optional(engine, db.stadiums))
    extra = pd.read_sql(
        text("SELECT id AS match_id, home_corners, away_corners, home_shots, away_shots, "
             "odds_close_home, odds_close_draw, odds_close_away FROM matches"),
        engine,
    )
    feats = feats.merge(fixtures[["match_id", "home_goals", "away_goals"]], on="match_id")
    feats = feats.merge(extra, on="match_id", how="left")
    result = np.select(
        [feats.home_goals > feats.away_goals, feats.home_goals == feats.away_goals], ["H", "D"], "A"
    )
    return feats.assign(result=result)


def fixture_features(
    engine: Engine,
    competition_code: str,
    home_team_id: int,
    away_team_id: int,
    match_date: Date | str,
    time: str | None = None,
    neutral: bool = False,
    stadium_lat: float | None = None,
    stadium_lon: float | None = None,
    round_name: str | None = None,
    odds: tuple[float, float, float] | None = None,
    home_lineup: list[str] | None = None,
    away_lineup: list[str] | None = None,
    home_absent: list[str] | None = None,
    away_absent: list[str] | None = None,
    matches: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Variables de un partido futuro (una fila). Lo que falta queda vacío, no se inventa.

    matches: la tabla de partidos ya cargada (load_matches), para no leer la
    base en cada análisis.
    """
    m = load_matches(engine) if matches is None else matches
    with engine.connect() as conn:
        comp = conn.execute(text("SELECT country, level, calendar_year FROM competitions WHERE code = :c"),
                            {"c": competition_code}).one()
        countries = dict(conn.execute(text("SELECT id, country FROM teams WHERE id IN (:h, :a)"),
                                      {"h": home_team_id, "a": away_team_id}).all())
    d = pd.Timestamp(match_date)
    fx = pd.DataFrame([{
        "match_id": -1, "competition_code": competition_code, "competition_country": comp.country,
        "competition_level": comp.level, "season": season_for_date(d, bool(comp.calendar_year)),
        "date": d, "time": time, "round": round_name, "home_team_id": home_team_id,
        "away_team_id": away_team_id, "home_country": countries.get(home_team_id),
        "away_country": countries.get(away_team_id), "neutral": int(neutral), "status": "scheduled",
        "source": "user",
        "odds_home": odds[0] if odds else np.nan, "odds_draw": odds[1] if odds else np.nan,
        "odds_away": odds[2] if odds else np.nan,
        "stadium_lat": stadium_lat if stadium_lat is not None else np.nan,
        "stadium_lon": stadium_lon if stadium_lon is not None else np.nan,
    }])
    # Nunca usar partidos de ese día o posteriores (ya lo garantiza asof, esto es doble seguridad)
    feats = build_features(m[m["date"] < d], fx, _read_optional(engine, db.elo_ratings),
                           _read_optional(engine, db.stadiums))
    stats = _player_stats(engine)
    season = season_label(season_start_year(d))
    prev = season_label(season_start_year(d) - 1)
    for side, team, names, absent in (("home", home_team_id, home_lineup, home_absent),
                                      ("away", away_team_id, away_lineup, away_absent)):
        squad = lu.squad_for(stats, team, season, prev) if not stats.empty else None
        ids = lu.match_names(names, squad) if names and squad is not None and not squad.empty else None
        out_ids = lu.match_names(absent, squad) if absent and squad is not None and not squad.empty else None
        for k, v in lu.lineup_features(squad, ids, out_ids).items():
            feats[f"{side}_{k}"] = v
    return feats


def _player_stats(engine: Engine) -> pd.DataFrame:
    sql = text(
        "SELECT s.player_id, p.name, s.team_id, s.season, s.minutes, s.goals, s.shots "
        "FROM player_season_stats s JOIN players p ON p.id = s.player_id"
    )
    try:
        with engine.connect() as conn:
            return pd.read_sql(sql, conn)
    except Exception:
        return pd.DataFrame()
