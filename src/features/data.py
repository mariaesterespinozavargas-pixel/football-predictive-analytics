"""Lectura de partidos y tabla "larga" (una fila por equipo y partido).

Regla central del proyecto: una variable de un partido solo puede usar
partidos jugados ANTES de su fecha. Todos los módulos de variables parten
de las tablas de este archivo y respetan esa regla.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sqlalchemy import text
from sqlalchemy.engine import Engine

EUROPEAN_CODES = {"UCL", "UEL"}
READ_CHUNK = 20_000

# Columnas mínimas de la tabla de partidos que usan las variables.
MATCH_COLS = [
    "match_id", "competition_code", "competition_country", "competition_level",
    "season", "date", "time", "round", "home_team_id", "away_team_id",
    "home_country", "away_country", "neutral", "status",
    "home_goals", "away_goals", "home_shots", "away_shots",
    "home_shots_target", "away_shots_target", "home_corners", "away_corners",
    "home_fouls", "away_fouls", "home_yellow", "away_yellow", "home_red", "away_red",
    "odds_home", "odds_draw", "odds_away",
    "odds_close_home", "odds_close_draw", "odds_close_away", "source",
]


def load_matches(engine: Engine, since: str | None = None) -> pd.DataFrame:
    """Partidos con el código de la competición y el país de cada equipo.

    since (AAAA-MM-DD): si se da, solo los partidos desde esa fecha. Lo usa
    el servidor gratuito de Render, que tiene poca memoria (docs/DESPLIEGUE.md).
    """
    where = "WHERE m.date >= :since" if since else ""
    sql = text(
        """
        SELECT m.id AS match_id, c.code AS competition_code, c.country AS competition_country,
               c.level AS competition_level, m.season, m.date, m.time, m.round,
               m.home_team_id, m.away_team_id, th.country AS home_country,
               ta.country AS away_country, m.neutral, m.status,
               m.home_goals, m.away_goals, m.home_shots, m.away_shots,
               m.home_shots_target, m.away_shots_target, m.home_corners, m.away_corners,
               m.home_fouls, m.away_fouls, m.home_yellow, m.away_yellow, m.home_red, m.away_red,
               m.odds_home, m.odds_draw, m.odds_away, m.odds_close_home,
               m.odds_close_draw, m.odds_close_away, m.source
        FROM matches m
        JOIN competitions c ON c.id = m.competition_id
        JOIN teams th ON th.id = m.home_team_id
        JOIN teams ta ON ta.id = m.away_team_id
        {where}
        ORDER BY m.date, m.id
        """.format(where=where)
    )
    # Por partes y con cursor del lado del servidor: leer 230.000 filas de una
    # vez crea millones de objetos de Python y la memoria se dispara (~250 MB extra).
    with engine.connect().execution_options(stream_results=True) as conn:
        parts = list(pd.read_sql(sql, conn, params={"since": since} if since else None,
                                 chunksize=READ_CHUNK))
    df = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=MATCH_COLS)
    del parts
    return prepare_matches(df)


def prepare_matches(df: pd.DataFrame) -> pd.DataFrame:
    """Tipos correctos y orden cronológico. Sirve también para datos de prueba."""
    df = df.copy(deep=False)  # pandas copia los datos solo si se modifican (copy-on-write)
    for c in MATCH_COLS:
        if c not in df.columns:
            df[c] = np.nan
    # Misma unidad siempre: PostgreSQL devuelve fechas en segundos y SQLite en microsegundos,
    # y merge_asof no mezcla unidades distintas.
    df["date"] = pd.to_datetime(df["date"]).dt.as_unit("us")
    df["neutral"] = df["neutral"].fillna(0).astype(int)
    df["status"] = df["status"].fillna("played")
    df = clean_stats(df)
    if not _is_sorted(df):
        df = df.sort_values(["date", "match_id"])
    return df.reset_index(drop=True)


def clean_stats(df: pd.DataFrame) -> pd.DataFrame:
    """Borra (deja vacías) las estadísticas que no pueden ser ciertas.

    Salen de la auditoría (scripts/auditar_datos.py). Un 0 que en realidad
    es "no hay dato" es peor que un vacío: el modelo cree que el equipo no
    tiró ni una vez. Se tocan muy pocos partidos (unos 120 de 232.000):
    - más tiros a puerta que tiros: tiros y tiros a puerta vacíos;
    - hubo goles pero los dos equipos tienen 0 tiros a puerta: tiros a puerta vacíos;
    - córners y faltas en 0 para los dos equipos a la vez: córners y faltas vacíos;
    - cuotas de cierre cuyo margen (suma de 1/cuota) está fuera de 0,98-1,30:
      cuotas de cierre vacías (son errores de carga, no cuotas reales).
    """
    def blank(mask, cols):
        # Con copy-on-write (pandas 3) solo se copian las columnas que cambian
        if mask.any():
            df.loc[mask, cols] = np.nan

    num = lambda c: pd.to_numeric(df[c], errors="coerce")  # noqa: E731
    bad_sot = (num("home_shots_target") > num("home_shots")) | (num("away_shots_target") > num("away_shots"))
    blank(bad_sot, ["home_shots", "away_shots", "home_shots_target", "away_shots_target"])
    goals = num("home_goals").fillna(0) + num("away_goals").fillna(0)
    zero_sot = (num("home_shots_target") == 0) & (num("away_shots_target") == 0) & (goals > 0)
    blank(zero_sot, ["home_shots_target", "away_shots_target"])
    zero_cf = ((num("home_corners") == 0) & (num("away_corners") == 0)
               & (num("home_fouls") == 0) & (num("away_fouls") == 0))
    blank(zero_cf, ["home_corners", "away_corners", "home_fouls", "away_fouls"])
    close = ["odds_close_home", "odds_close_draw", "odds_close_away"]
    margin = sum(1 / pd.to_numeric(df[c], errors="coerce") for c in close)
    blank(margin.notna() & ((margin < 0.98) | (margin > 1.30)), close)
    return df


def _is_sorted(df: pd.DataFrame) -> bool:
    """¿Ya está en orden de fecha y id? (load_matches lo pide ordenado a la base)."""
    if len(df) < 2:
        return True
    d = df["date"].to_numpy()
    i = df["match_id"].to_numpy()
    return bool(((d[1:] > d[:-1]) | ((d[1:] == d[:-1]) & (i[1:] >= i[:-1]))).all())


def played_mask(m: pd.DataFrame) -> pd.Series:
    """Partidos con resultado real (no cancelados, no adjudicados en mesa)."""
    return (m["status"] == "played") & m["home_goals"].notna() & m["away_goals"].notna()


def team_long(m: pd.DataFrame) -> pd.DataFrame:
    """Una fila por equipo y partido JUGADO, desde el punto de vista de ese equipo.

    venue: H (local), A (visitante) o N (campo neutral).
    """
    p = m[played_mask(m)]
    sides = []
    for side, opp, venue in (("home", "away", "H"), ("away", "home", "A")):
        s = pd.DataFrame(
            {
                "match_id": p["match_id"].values,
                "date": p["date"].values,
                "competition_code": p["competition_code"].values,
                "team_id": p[f"{side}_team_id"].values,
                "opp_id": p[f"{opp}_team_id"].values,
                "venue": np.where(p["neutral"].values == 1, "N", venue),
                "gf": p[f"{side}_goals"].values.astype(float),
                "ga": p[f"{opp}_goals"].values.astype(float),
                "shots_f": p[f"{side}_shots"].values.astype(float),
                "shots_a": p[f"{opp}_shots"].values.astype(float),
                "sot_f": p[f"{side}_shots_target"].values.astype(float),
                "sot_a": p[f"{opp}_shots_target"].values.astype(float),
                "corners_f": p[f"{side}_corners"].values.astype(float),
                "corners_a": p[f"{opp}_corners"].values.astype(float),
                "fouls_f": p[f"{side}_fouls"].values.astype(float),
                "yellow_f": p[f"{side}_yellow"].values.astype(float),
                "red_f": p[f"{side}_red"].values.astype(float),
            }
        )
        sides.append(s)
    long = pd.concat(sides, ignore_index=True)
    long["pts"] = np.select([long.gf > long.ga, long.gf == long.ga], [3.0, 1.0], 0.0)
    long["win"] = (long.gf > long.ga).astype(float)
    long["draw"] = (long.gf == long.ga).astype(float)
    long["loss"] = (long.gf < long.ga).astype(float)
    return long.sort_values(["team_id", "date", "match_id"]).reset_index(drop=True)


def asof_before(
    left: pd.DataFrame,
    right: pd.DataFrame,
    by: tuple[str, str],
    direction: str = "backward",
    left_on: str = "date",
) -> pd.DataFrame:
    """Para cada fila de `left`, la fila de `right` más cercana ESTRICTAMENTE antes
    (o después, con direction="forward") de su fecha, del mismo equipo/par.

    `right` debe tener la columna "date"; en el resultado se llama "ref_date".
    Devuelve las columnas de `right` alineadas con el índice de `left`
    (NaN si no hay ninguna fila previa).
    """
    left_by, right_by = by
    lt = pd.DataFrame({"_on": left[left_on].values, "_by": left[left_by].values,
                       "_row": np.arange(len(left))})
    lt = lt.dropna(subset=["_by"])
    lt["_by"] = lt["_by"].astype("int64")
    lt = lt.sort_values("_on")
    rt = right.rename(columns={"date": "ref_date"}).dropna(subset=[right_by]).copy()
    rt["_by"] = rt[right_by].astype("int64")
    rt = rt.drop(columns=[right_by]).sort_values("ref_date")
    merged = pd.merge_asof(
        lt, rt, left_on="_on", right_on="ref_date", by="_by",
        direction=direction, allow_exact_matches=False,
    )
    out_cols = [c for c in rt.columns if c != "_by"]
    out = merged.set_index("_row").reindex(range(len(left)))[out_cols]
    out.index = left.index
    return out
