"""Forma reciente, racha, rendimiento de local / visitante, fuerza ajustada
al rival y estilo de juego.

Cada estado se calcula "después" de cada partido del equipo y luego se une
al partido a analizar con el último estado ESTRICTAMENTE anterior a su
fecha (ver data.asof_before). Así el partido nunca se ve a sí mismo.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.features.data import asof_before

WINDOWS = (5, 10)
VENUE_WINDOW = 10
STAT_WINDOW = 10


def _rolling_mean(long: pd.DataFrame, cols: list[str], window: int) -> pd.DataFrame:
    r = long.groupby("team_id")[cols].rolling(window, min_periods=1).mean()
    return r.reset_index(level=0, drop=True).reindex(long.index)


def _streak(long: pd.DataFrame, cond: pd.Series) -> pd.Series:
    """Cuántos partidos seguidos (hasta este) cumple la condición."""
    breaks = (~cond).astype(int).groupby(long["team_id"]).cumsum()
    return cond.astype(int).groupby([long["team_id"], breaks]).cumsum()


def form_states(long: pd.DataFrame) -> pd.DataFrame:
    """Estado de forma de cada equipo justo después de cada uno de sus partidos."""
    st = pd.DataFrame({"team_id": long["team_id"], "date": long["date"]}, index=long.index)
    st["n_played"] = long.groupby("team_id").cumcount() + 1
    for w in WINDOWS:
        r = _rolling_mean(long, ["pts", "gf", "ga", "win"], w)
        st[f"form{w}_ppg"] = r["pts"]
        st[f"form{w}_gf"] = r["gf"]
        st[f"form{w}_ga"] = r["ga"]
        st[f"form{w}_winrate"] = r["win"]
        st[f"form{w}_n"] = np.minimum(st["n_played"], w)
    # Forma con más peso a los partidos recientes (media exponencial, span 10:
    # el último partido pesa ~18 %, el de hace 10 partidos ~3 %)
    ew_cols = ["pts", "gf", "ga", "sot_f", "sot_a", "corners_f", "corners_a"]
    ew = long.groupby("team_id")[ew_cols].transform(lambda s: s.ewm(span=10, ignore_na=True).mean())
    st["form_ewm_ppg"] = ew["pts"]
    st["form_ewm_gf"] = ew["gf"]
    st["form_ewm_ga"] = ew["ga"]
    st["form_ewm_gd"] = ew["gf"] - ew["ga"]
    st["ewm_sot_f"] = ew["sot_f"]
    st["ewm_sot_a"] = ew["sot_a"]
    st["ewm_corners_f"] = ew["corners_f"]
    st["ewm_corners_a"] = ew["corners_a"]
    # Tiros, córners y estilo (NaN en ligas sin esas estadísticas)
    stat_cols = ["shots_f", "shots_a", "sot_f", "sot_a", "corners_f", "corners_a",
                 "fouls_f", "yellow_f", "red_f"]
    r = _rolling_mean(long, stat_cols, STAT_WINDOW)
    for c in r.columns:
        st[f"avg10_{c}"] = r[c]
    st["avg10_corner_share"] = r["corners_f"] / (r["corners_f"] + r["corners_a"])
    # Eficiencia: goles / tiros a puerta (propios) y goles recibidos / tiros a puerta recibidos,
    # sumando los últimos 10 partidos que tienen tiros registrados.
    has_sot = long["sot_f"].notna()
    sums = long.assign(
        gf_s=long["gf"].where(has_sot), ga_s=long["ga"].where(has_sot)
    ).groupby("team_id")[["gf_s", "sot_f", "ga_s", "sot_a"]].rolling(STAT_WINDOW, min_periods=1).sum()
    sums = sums.reset_index(level=0, drop=True).reindex(long.index)
    st["conversion10"] = sums["gf_s"] / sums["sot_f"].where(sums["sot_f"] > 0)
    st["save_rate10"] = 1 - sums["ga_s"] / sums["sot_a"].where(sums["sot_a"] > 0)
    # Rachas
    st["streak_win"] = _streak(long, long["win"] == 1)
    st["streak_unbeaten"] = _streak(long, long["loss"] == 0)
    st["streak_winless"] = _streak(long, long["win"] == 0)
    st["streak_loss"] = _streak(long, long["loss"] == 1)
    return st


def adjusted_states(long: pd.DataFrame, states: pd.DataFrame) -> pd.DataFrame:
    """Fuerza ajustada al rival.

    Para cada partido se compara lo que hizo el equipo con lo que el rival
    suele permitir (su promedio de los 10 partidos ANTERIORES):
      att_adj = goles a favor - goles que el rival suele recibir
      def_adj = goles que el rival suele marcar - goles en contra
    Positivo = mejor de lo esperado contra ese rival. Se usa la resta y no la
    división porque un rival con promedio cercano a 0 dispararía el cociente.
    Igual con tiros a puerta (sot_att_adj, sot_def_adj).
    """
    opp_cols = ["form10_gf", "form10_ga", "avg10_sot_f", "avg10_sot_a"]
    opp = asof_before(long[["date", "opp_id"]], states[["team_id", "date"] + opp_cols],
                      by=("opp_id", "team_id"))
    tmp = pd.DataFrame({
        "team_id": long["team_id"],
        "att_adj": long["gf"] - opp["form10_ga"],
        "def_adj": opp["form10_gf"] - long["ga"],
        "sot_att_adj": long["sot_f"] - opp["avg10_sot_a"],
        "sot_def_adj": opp["avg10_sot_f"] - long["sot_a"],
    }, index=long.index)
    cols = ["att_adj", "def_adj", "sot_att_adj", "sot_def_adj"]
    r = tmp.groupby("team_id")[cols].rolling(STAT_WINDOW, min_periods=1).mean()
    r = r.reset_index(level=0, drop=True).reindex(long.index)
    out = pd.DataFrame({"team_id": long["team_id"], "date": long["date"]}, index=long.index)
    for c in cols:
        out[f"{c}10"] = r[c]
    return out


def venue_states(long: pd.DataFrame, venue: str) -> pd.DataFrame:
    """Rendimiento solo como local (venue="H") o solo como visitante ("A")."""
    sub = long[long["venue"] == venue]
    r = _rolling_mean(sub, ["pts", "gf", "ga", "corners_f", "corners_a"], VENUE_WINDOW)
    return pd.DataFrame(
        {
            "team_id": sub["team_id"],
            "date": sub["date"],
            "venue_ppg": r["pts"],
            "venue_gf": r["gf"],
            "venue_ga": r["ga"],
            "venue_corners_f": r["corners_f"],
            "venue_corners_a": r["corners_a"],
            "venue_n": np.minimum(sub.groupby("team_id").cumcount() + 1, VENUE_WINDOW),
        },
        index=sub.index,
    )


def form_features(fixtures: pd.DataFrame, long: pd.DataFrame) -> pd.DataFrame:
    """Variables de forma para el local y el visitante de cada partido."""
    states = form_states(long)
    adjusted = adjusted_states(long, states)
    home_venue = venue_states(long, "H")
    away_venue = venue_states(long, "A")
    cols = {}
    for side, venue_tbl in (("home", home_venue), ("away", away_venue)):
        s = asof_before(fixtures, states, by=(f"{side}_team_id", "team_id"))
        cols[f"{side}_days_rest"] = (fixtures["date"] - s["ref_date"]).dt.days
        s = s.drop(columns=["ref_date"])
        s = s.drop(columns=["n_played"])  # depende de cuándo empieza la base: no sirve como variable
        for c in s.columns:
            cols[f"{side}_{c}"] = s[c]
        v = asof_before(fixtures, venue_tbl, by=(f"{side}_team_id", "team_id")).drop(columns=["ref_date"])
        v["venue_n"] = v["venue_n"].fillna(0)
        for c in v.columns:
            cols[f"{side}_{c}"] = v[c]
        a = asof_before(fixtures, adjusted, by=(f"{side}_team_id", "team_id")).drop(columns=["ref_date"])
        for c in a.columns:
            cols[f"{side}_{c}"] = a[c]
    out = pd.DataFrame(cols, index=fixtures.index)
    # Choque de estilos: ataque de uno contra defensa del otro
    out["clash_home_att_vs_away_def"] = out["home_att_adj10"] - out["away_def_adj10"]
    out["clash_away_att_vs_home_def"] = out["away_att_adj10"] - out["home_def_adj10"]
    out["clash_corners"] = out["home_ewm_corners_f"] + out["away_ewm_corners_a"] \
        - out["away_ewm_corners_f"] - out["home_ewm_corners_a"]
    for base in ("form5_ppg", "form10_ppg", "form_ewm_ppg", "form_ewm_gd", "venue_ppg",
                 "att_adj10", "def_adj10"):
        out[f"diff_{base}"] = out[f"home_{base}"] - out[f"away_{base}"]
    return out
