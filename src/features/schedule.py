"""Calendario: descanso, partidos acumulados, rotación y horario.

- Descanso y cansancio: días desde el último partido y partidos jugados en
  los últimos 14, 21 y 30 días (solo partidos anteriores a la fecha).
- Rotación: si el equipo tiene un partido europeo pocos días después, o
  si viene de jugar uno. El calendario se publica con semanas de
  anticipación, así que mirar la FECHA del próximo partido no es fuga de
  datos (no se usa su resultado). Para un partido futuro solo se conoce
  el próximo partido si ya está en la base; si no, queda vacío.
- Horario: Football-Data da la hora del Reino Unido (por ejemplo, la
  Bundesliga aparece a las 14:30, que en Alemania son las 15:30). Se pasa
  a la hora local del país de la liga. openfootball ya da hora local, y la
  hora que escribe la usuaria también es local.
"""
from __future__ import annotations

from datetime import timedelta

import numpy as np
import pandas as pd

from src.features.data import EUROPEAN_CODES, asof_before, played_mask

ROTATION_DAYS = 4
KNOCKOUT_WORDS = ("final", "round of", "quarter", "semi", "knockout", "play-off", "playoff")

# Zona horaria principal de cada país. En países con varias zonas (EE. UU.,
# Brasil, México, Rusia) se usa la de la capital o la más poblada: la hora
# local de algunos estadios puede diferir en 1 a 3 horas.
COUNTRY_TZ = {
    "England": "Europe/London", "Scotland": "Europe/London", "Ireland": "Europe/Dublin",
    "Germany": "Europe/Berlin", "Italy": "Europe/Rome", "Spain": "Europe/Madrid",
    "France": "Europe/Paris", "Netherlands": "Europe/Amsterdam", "Belgium": "Europe/Brussels",
    "Portugal": "Europe/Lisbon", "Turkey": "Europe/Istanbul", "Greece": "Europe/Athens",
    "Austria": "Europe/Vienna", "Denmark": "Europe/Copenhagen", "Finland": "Europe/Helsinki",
    "Norway": "Europe/Oslo", "Poland": "Europe/Warsaw", "Romania": "Europe/Bucharest",
    "Russia": "Europe/Moscow", "Sweden": "Europe/Stockholm", "Switzerland": "Europe/Zurich",
    "Argentina": "America/Argentina/Buenos_Aires", "Brazil": "America/Sao_Paulo",
    "Mexico": "America/Mexico_City", "USA": "America/New_York", "China": "Asia/Shanghai",
    "Japan": "Asia/Tokyo",
}
UK_SOURCES = {"football-data"}


def is_knockout(round_name) -> bool:
    if not isinstance(round_name, str):
        return False
    r = round_name.lower()
    return "group" not in r and "gruppe" not in r and "league" not in r and any(w in r for w in KNOCKOUT_WORDS)


def calendar(m: pd.DataFrame, fixtures: pd.DataFrame) -> pd.DataFrame:
    """Todos los partidos conocidos (jugados o por jugar) de cada equipo."""
    cal = pd.concat([m[m["status"] != "cancelled"], fixtures], ignore_index=True)
    cal = cal.drop_duplicates(subset=["date", "home_team_id", "away_team_id"])
    rows = []
    for side in ("home", "away"):
        rows.append(pd.DataFrame({
            "team_id": cal[f"{side}_team_id"].values,
            "date": cal["date"].values,
            "european": cal["competition_code"].isin(EUROPEAN_CODES).astype(int).values,
            "knockout": cal["round"].map(is_knockout).astype(int).values,
        }))
    return pd.concat(rows, ignore_index=True).drop_duplicates(subset=["team_id", "date"])


def _played_counts(m: pd.DataFrame) -> pd.DataFrame:
    p = m[played_mask(m)]
    t = pd.concat([
        pd.DataFrame({"team_id": p["home_team_id"].values, "date": p["date"].values}),
        pd.DataFrame({"team_id": p["away_team_id"].values, "date": p["date"].values}),
    ]).sort_values(["team_id", "date"])
    t["n"] = t.groupby("team_id").cumcount() + 1
    return t


def kickoff_local(fixtures: pd.DataFrame) -> pd.DataFrame:
    """Hora local (en horas decimales) y día de la semana local."""
    hours = np.full(len(fixtures), np.nan)
    weekday = fixtures["date"].dt.weekday.to_numpy().astype(float)
    for i, (d, t, src, country, h_country) in enumerate(zip(
        fixtures["date"], fixtures["time"], fixtures["source"],
        fixtures["competition_country"], fixtures["home_country"],
    )):
        if not isinstance(t, str) or ":" not in t:
            continue
        hh, mm = t.split(":")[:2]
        naive = pd.Timestamp(d.date()) + pd.Timedelta(hours=int(hh), minutes=int(mm))
        tz = COUNTRY_TZ.get(country if isinstance(country, str) else h_country)
        if src in UK_SOURCES and tz:
            local = naive.tz_localize("Europe/London", nonexistent="shift_forward", ambiguous=False).tz_convert(tz)
            hours[i] = local.hour + local.minute / 60
            weekday[i] = local.weekday()
        else:
            hours[i] = naive.hour + naive.minute / 60
    out = pd.DataFrame(index=fixtures.index)
    out["kickoff_hour"] = hours
    out["kickoff_known"] = (~np.isnan(hours)).astype(int)
    out["weekday"] = weekday
    out["is_weekday"] = (weekday <= 4).astype(int)  # lunes a viernes
    return out


def schedule_features(fixtures: pd.DataFrame, m: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=fixtures.index)
    counts = _played_counts(m)
    cal = calendar(m, fixtures)
    this_eu = fixtures["competition_code"].isin(EUROPEAN_CODES).astype(int)
    for side in ("home", "away"):
        by = (f"{side}_team_id", "team_id")
        n_now = asof_before(fixtures, counts, by=by)["n"].fillna(0)
        for days in (14, 21, 30):
            shifted = fixtures.assign(date=fixtures["date"] - timedelta(days=days - 1))
            n_then = asof_before(shifted, counts, by=by)["n"].fillna(0)
            out[f"{side}_matches_last{days}d"] = n_now - n_then
        prev = asof_before(fixtures, cal, by=by)
        nxt = asof_before(fixtures, cal, by=by, direction="forward")
        out[f"{side}_prev_european"] = prev["european"]
        out[f"{side}_days_to_next"] = (nxt["ref_date"] - fixtures["date"]).dt.days
        out[f"{side}_next_european"] = nxt["european"]
        out[f"{side}_next_knockout"] = nxt["knockout"]
        out[f"{side}_next_known"] = nxt["ref_date"].notna().astype(int)
        # Bandera simple de rotación: liga entre semana europea
        soon_eu = (nxt["european"] == 1) & (out[f"{side}_days_to_next"] <= ROTATION_DAYS)
        out[f"{side}_rotation_calendar"] = (soon_eu & (this_eu == 0)).astype(int)
    out["is_european"] = this_eu
    out["is_knockout"] = fixtures["round"].map(is_knockout).astype(int)
    return out.join(kickoff_local(fixtures))
