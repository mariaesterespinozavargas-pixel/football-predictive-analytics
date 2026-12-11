"""openfootball (dominio público): Champions League y Europa League.

Lee el formato de texto "Football.TXT" de github.com/openfootball/champions-league.
Ejemplo de línea:
    21:00  Real Madrid CF (ESP)    v VfB Stuttgart (GER)      3-1 (0-0)
    18:00  PSG (FRA) v Arsenal FC (ENG)  4-3 pen. 1-1 a.e.t. (1-1, 0-1)
Los goles que se guardan como resultado son los de los 90 minutos.
"""
from __future__ import annotations

import logging
import re
from datetime import date, datetime
from pathlib import Path

import pandas as pd

from src.seasons import openfootball_season_dir, season_label
from src.sources.http import DownloadError, fetch

log = logging.getLogger(__name__)

BASE = "https://raw.githubusercontent.com/openfootball/champions-league/master"
SOURCE = "openfootball"

COMPETITIONS = {
    "UCL": ("cl", "UEFA Champions League"),
    "UEL": ("el", "UEFA Europa League"),
}

# Código de país de openfootball -> nombre de país usado en Football-Data
COUNTRY_CODES = {
    "ENG": "England", "ESP": "Spain", "GER": "Germany", "ITA": "Italy", "FRA": "France",
    "NED": "Netherlands", "POR": "Portugal", "BEL": "Belgium", "TUR": "Turkey",
    "SCO": "Scotland", "GRE": "Greece", "AUT": "Austria", "SUI": "Switzerland",
    "DEN": "Denmark", "NOR": "Norway", "SWE": "Sweden", "POL": "Poland", "ROU": "Romania",
    "RUS": "Russia", "UKR": "Ukraine", "CRO": "Croatia", "SRB": "Serbia", "CZE": "Czech Republic",
    "SVK": "Slovakia", "SVN": "Slovenia", "HUN": "Hungary", "BUL": "Bulgaria", "CYP": "Cyprus",
    "ISR": "Israel", "AZE": "Azerbaijan", "KAZ": "Kazakhstan", "BLR": "Belarus", "MDA": "Moldova",
    "FIN": "Finland", "IRL": "Ireland", "NIR": "Northern Ireland", "WAL": "Wales", "ISL": "Iceland",
    "LUX": "Luxembourg", "ARM": "Armenia", "GEO": "Georgia", "ALB": "Albania", "KOS": "Kosovo",
    "MKD": "North Macedonia", "BIH": "Bosnia and Herzegovina", "MNE": "Montenegro",
    "LVA": "Latvia", "LTU": "Lithuania", "EST": "Estonia", "MLT": "Malta", "FRO": "Faroe Islands",
    "GIB": "Gibraltar", "AND": "Andorra", "SMR": "San Marino",
}

MONTHS = {m: i for i, m in enumerate(
    ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"], 1)}

RE_DATE = re.compile(r"^\s*(?:Mon|Tue|Wed|Thu|Fri|Sat|Sun)\s+([A-Z][a-z]{2})\s+(\d{1,2})(?:\s+(\d{4}))?\s*$")
RE_ROUND = re.compile(r"^\s*▪\s*(.+?)\s*$")
RE_MATCH = re.compile(
    r"^\s*(?:(?P<time>\d{1,2}:\d{2})\s+)?"
    r"(?P<home>.+?)\s+v\s+(?P<away>.+?)"
    r"(?:\s{2,}|\s+(?=\d+-\d+|\[))(?P<rest>.*)$"
)
RE_TEAM = re.compile(r"^(?P<name>.+?)\s*\((?P<cc>[A-Z]{3})\)\s*$")
RE_SCORE_PEN = re.compile(r"^(\d+)-(\d+)\s+pen\.\s+(\d+)-(\d+)\s+a\.e\.t\.\s*\((\d+)-(\d+),\s*(\d+)-(\d+)\)")
RE_SCORE_AET = re.compile(r"^(\d+)-(\d+)\s+a\.e\.t\.\s*\((\d+)-(\d+),\s*(\d+)-(\d+)\)")
RE_SCORE_FT = re.compile(r"^(\d+)-(\d+)(?:\s*\((\d+)-(\d+)\))?")

OUTPUT_COLS = [
    "competition_code", "season", "date", "time", "round", "home_team", "home_country",
    "away_team", "away_country", "neutral", "home_goals", "away_goals", "ht_home_goals",
    "ht_away_goals", "aet_home_goals", "aet_away_goals", "pen_home", "pen_away", "status",
]


def file_url(comp_code: str, start_year: int) -> str:
    return f"{BASE}/{openfootball_season_dir(start_year)}/{COMPETITIONS[comp_code][0]}.txt"


def _split_team(raw: str) -> tuple[str, str | None]:
    m = RE_TEAM.match(raw.strip())
    if not m:
        return raw.strip(), None
    return m.group("name").strip(), COUNTRY_CODES.get(m.group("cc"), m.group("cc"))


def parse_score(rest: str) -> dict:
    """Interpreta la parte del marcador. Devuelve goles a 90', medio tiempo, prórroga y penales."""
    rest = rest.strip()
    out = dict(home_goals=None, away_goals=None, ht_home_goals=None, ht_away_goals=None,
               aet_home_goals=None, aet_away_goals=None, pen_home=None, pen_away=None,
               status="played")
    low = rest.lower()
    if not rest:
        out["status"] = "scheduled"
        return out
    if "[cancelled]" in low or "[canceled]" in low or "[postponed]" in low:
        out["status"] = "cancelled"
        return out
    if m := RE_SCORE_PEN.match(rest):
        p = list(map(int, m.groups()))
        out.update(pen_home=p[0], pen_away=p[1], aet_home_goals=p[2], aet_away_goals=p[3],
                   home_goals=p[4], away_goals=p[5], ht_home_goals=p[6], ht_away_goals=p[7])
    elif m := RE_SCORE_AET.match(rest):
        p = list(map(int, m.groups()))
        out.update(aet_home_goals=p[0], aet_away_goals=p[1], home_goals=p[2], away_goals=p[3],
                   ht_home_goals=p[4], ht_away_goals=p[5])
    elif m := RE_SCORE_FT.match(rest):
        p = m.groups()
        out.update(home_goals=int(p[0]), away_goals=int(p[1]))
        if p[2] is not None:
            out.update(ht_home_goals=int(p[2]), ht_away_goals=int(p[3]))
    else:
        out["status"] = "scheduled"
        return out
    if "[awarded]" in low:
        out["status"] = "awarded"
    return out


def parse_txt(text: str, comp_code: str, start_year: int) -> pd.DataFrame:
    """Convierte un archivo .txt de openfootball en una tabla de partidos."""
    rows, current_date, current_round, current_time = [], None, None, None
    for line in text.splitlines():
        if not line.strip() or line.lstrip().startswith(("#", "=")):
            continue
        if m := RE_ROUND.match(line):
            current_round = m.group(1)
            continue
        if m := RE_DATE.match(line):
            mon, day, year = MONTHS[m.group(1)], int(m.group(2)), m.group(3)
            # Sin año: julio-diciembre es el año de inicio; enero-junio, el siguiente.
            y = int(year) if year else (start_year if mon >= 7 else start_year + 1)
            d = date(y, mon, day)
            # Los archivos van en orden. Si una fecha sin año cae meses antes de la
            # anterior, es del año siguiente: la Champions 2019/20 terminó en agosto
            # de 2020 (pandemia) y antes quedaba fechada en agosto de 2019.
            if not year and current_date is not None and (current_date - d).days > 60:
                d = date(y + 1, mon, day)
            current_date, current_time = d, None
            continue
        if " v " not in line or current_date is None:
            continue
        m = RE_MATCH.match(line)
        if not m:
            log.debug("Línea no reconocida: %s", line)
            continue
        if m.group("time"):
            current_time = m.group("time").zfill(5)
        home, hc = _split_team(m.group("home"))
        away, ac = _split_team(m.group("away"))
        is_final = bool(current_round) and current_round.strip().lower().endswith(", final") \
            or (current_round or "").strip().lower() == "final"
        rows.append({
            "competition_code": comp_code,
            "season": season_label(start_year),
            "date": current_date,
            "time": current_time,
            "round": current_round,
            "home_team": home,
            "home_country": hc,
            "away_team": away,
            "away_country": ac,
            "neutral": int(is_final),
            **parse_score(m.group("rest")),
        })
    return pd.DataFrame(rows, columns=OUTPUT_COLS)


def download(start_years: list[int], raw_dir: Path, refresh_current: bool = True) -> tuple[pd.DataFrame, list[str]]:
    frames, warnings = [], []
    current = max(start_years)
    for code in COMPETITIONS:
        for y in start_years:
            cache = raw_dir / "openfootball" / openfootball_season_dir(y) / f"{COMPETITIONS[code][0]}.txt"
            try:
                raw = fetch(file_url(code, y), cache, refresh=refresh_current and y == current,
                            min_interval=0.3)
            except DownloadError as e:
                warnings.append(f"openfootball {code} {season_label(y)}: no disponible ({e})")
                continue
            frames.append(parse_txt(raw.decode("utf-8"), code, y))
    if not frames:
        return pd.DataFrame(columns=OUTPUT_COLS), warnings
    return pd.concat(frames, ignore_index=True), warnings
