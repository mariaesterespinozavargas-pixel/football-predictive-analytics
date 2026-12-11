"""Football-Data.co.uk: resultados, estadísticas y cuotas de ligas nacionales.

Dos tipos de archivo:
- Ligas principales (mmz4281/<temporada>/<código>.csv): un CSV por temporada,
  con tiros, córners, faltas, tarjetas y cuotas.
- Ligas extra (new/<código>.csv): un solo CSV con todas las temporadas,
  solo resultado y cuotas (sin córners ni tiros).
"""
from __future__ import annotations

import io
import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from src.seasons import fd_season_code, normalize_season, season_label
from src.sources.http import DownloadError, fetch

log = logging.getLogger(__name__)

BASE = "https://www.football-data.co.uk"
SOURCE = "football-data"


@dataclass(frozen=True)
class League:
    code: str
    name: str
    country: str
    level: int  # 1 = completo (5 grandes), 2 = básico
    extra: bool = False  # True = formato "new/" (año calendario o temporada, sin estadísticas)


MAIN_LEAGUES = [
    League("E0", "Premier League", "England", 1),
    League("E1", "Championship", "England", 2),
    League("E2", "League One", "England", 2),
    League("E3", "League Two", "England", 2),
    League("EC", "National League", "England", 2),
    League("SC0", "Scottish Premiership", "Scotland", 2),
    League("SC1", "Scottish Championship", "Scotland", 2),
    League("SC2", "Scottish League One", "Scotland", 2),
    League("SC3", "Scottish League Two", "Scotland", 2),
    League("D1", "Bundesliga", "Germany", 1),
    League("D2", "2. Bundesliga", "Germany", 2),
    League("I1", "Serie A", "Italy", 1),
    League("I2", "Serie B", "Italy", 2),
    League("SP1", "LaLiga", "Spain", 1),
    League("SP2", "LaLiga 2", "Spain", 2),
    League("F1", "Ligue 1", "France", 1),
    League("F2", "Ligue 2", "France", 2),
    League("N1", "Eredivisie", "Netherlands", 2),
    League("B1", "Jupiler Pro League", "Belgium", 2),
    League("P1", "Primeira Liga", "Portugal", 2),
    League("T1", "Süper Lig", "Turkey", 2),
    League("G1", "Super League Greece", "Greece", 2),
]

EXTRA_LEAGUES = [
    League("ARG", "Liga Profesional", "Argentina", 2, True),
    League("AUT", "Bundesliga Austria", "Austria", 2, True),
    League("BRA", "Brasileirão Serie A", "Brazil", 2, True),
    League("CHN", "Super League China", "China", 2, True),
    League("DNK", "Superliga", "Denmark", 2, True),
    League("FIN", "Veikkausliiga", "Finland", 2, True),
    League("IRL", "Premier Division", "Ireland", 2, True),
    League("JPN", "J1 League", "Japan", 2, True),
    League("MEX", "Liga MX", "Mexico", 2, True),
    League("NOR", "Eliteserien", "Norway", 2, True),
    League("POL", "Ekstraklasa", "Poland", 2, True),
    League("ROU", "Liga I", "Romania", 2, True),
    League("RUS", "Premier League Rusia", "Russia", 2, True),
    League("SWE", "Allsvenskan", "Sweden", 2, True),
    League("SWZ", "Super League Suiza", "Switzerland", 2, True),
    League("USA", "MLS", "USA", 2, True),
]

ALL_LEAGUES = {lg.code: lg for lg in MAIN_LEAGUES + EXTRA_LEAGUES}

# Nombre de columna en el CSV -> nombre en la base
STAT_COLS = {
    "HS": "home_shots",
    "AS": "away_shots",
    "HST": "home_shots_target",
    "AST": "away_shots_target",
    "HC": "home_corners",
    "AC": "away_corners",
    "HF": "home_fouls",
    "AF": "away_fouls",
    "HY": "home_yellow",
    "AY": "away_yellow",
    "HR": "home_red",
    "AR": "away_red",
}

# Cuotas: se toma la primera columna disponible de cada lista (los nombres
# cambiaron con los años en Football-Data).
ODDS_PREFS = {
    "odds_home": ["AvgH", "BbAvH", "PSH", "B365H"],
    "odds_draw": ["AvgD", "BbAvD", "PSD", "B365D"],
    "odds_away": ["AvgA", "BbAvA", "PSA", "B365A"],
    "odds_close_home": ["AvgCH", "PSCH", "B365CH"],
    "odds_close_draw": ["AvgCD", "PSCD", "B365CD"],
    "odds_close_away": ["AvgCA", "PSCA", "B365CA"],
    "odds_over25": ["Avg>2.5", "BbAv>2.5", "B365>2.5"],
    "odds_under25": ["Avg<2.5", "BbAv<2.5", "B365<2.5"],
}

OUTPUT_COLS = [
    "competition_code", "season", "date", "time", "home_team", "away_team",
    "home_goals", "away_goals", "ht_home_goals", "ht_away_goals", "status", "referee",
    *STAT_COLS.values(), *ODDS_PREFS.keys(),
]


def main_url(code: str, start_year: int) -> str:
    return f"{BASE}/mmz4281/{fd_season_code(start_year)}/{code}.csv"


def extra_url(code: str) -> str:
    return f"{BASE}/new/{code}.csv"


def _read_csv(raw: bytes) -> pd.DataFrame:
    for enc in ("utf-8-sig", "latin-1"):
        try:
            text = raw.decode(enc)
            break
        except UnicodeDecodeError:
            continue
    # Algunas filas traen más comas que el encabezado: se ignoran las sobrantes.
    df = pd.read_csv(io.StringIO(text), on_bad_lines="skip", engine="python")
    df.columns = [str(c).strip() for c in df.columns]
    df = df.loc[:, [c for c in df.columns if c and not c.startswith("Unnamed")]]
    return df


def _parse_dates(s: pd.Series) -> pd.Series:
    s = s.astype(str).str.strip()
    out = pd.to_datetime(s, format="%d/%m/%Y", errors="coerce")
    short = out.isna()
    out[short] = pd.to_datetime(s[short], format="%d/%m/%y", errors="coerce")
    return out.dt.date


def _first_available(df: pd.DataFrame, candidates: list[str]) -> pd.Series:
    result = pd.Series(np.nan, index=df.index, dtype="float64")
    for c in candidates:
        if c in df.columns:
            vals = pd.to_numeric(df[c], errors="coerce")
            result = result.fillna(vals)
    return result


def _to_int(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s, errors="coerce").astype("Int64")


def parse_main_csv(raw: bytes, league: League, start_year: int) -> pd.DataFrame:
    df = _read_csv(raw)
    df = df.dropna(subset=[c for c in ("HomeTeam", "AwayTeam", "Date") if c in df.columns])
    if df.empty:
        return pd.DataFrame(columns=OUTPUT_COLS)
    out = pd.DataFrame(
        {
            "competition_code": league.code,
            "season": season_label(start_year),
            "date": _parse_dates(df["Date"]),
            "time": df["Time"].astype(str).str.strip().str[:5] if "Time" in df.columns else None,
            "home_team": df["HomeTeam"].astype(str).str.strip(),
            "away_team": df["AwayTeam"].astype(str).str.strip(),
            "home_goals": _to_int(df.get("FTHG")),
            "away_goals": _to_int(df.get("FTAG")),
            "ht_home_goals": _to_int(df["HTHG"]) if "HTHG" in df.columns else pd.NA,
            "ht_away_goals": _to_int(df["HTAG"]) if "HTAG" in df.columns else pd.NA,
            "referee": df["Referee"].astype(str).str.strip() if "Referee" in df.columns else None,
        }
    )
    for src, dst in STAT_COLS.items():
        out[dst] = _to_int(df[src]) if src in df.columns else pd.NA
    for dst, cands in ODDS_PREFS.items():
        out[dst] = _first_available(df, cands)
    out["status"] = np.where(out["home_goals"].isna(), "scheduled", "played")
    out = out.dropna(subset=["date"])
    return out.reindex(columns=OUTPUT_COLS)


def parse_extra_csv(raw: bytes, league: League, min_start_year: int | None = None) -> pd.DataFrame:
    df = _read_csv(raw)
    df = df.dropna(subset=["Home", "Away", "Date"])
    out = pd.DataFrame(
        {
            "competition_code": league.code,
            "season": df["Season"].map(normalize_season),
            "date": _parse_dates(df["Date"]),
            "time": df["Time"].astype(str).str.strip().str[:5] if "Time" in df.columns else None,
            "home_team": df["Home"].astype(str).str.strip(),
            "away_team": df["Away"].astype(str).str.strip(),
            "home_goals": _to_int(df["HG"]),
            "away_goals": _to_int(df["AG"]),
            "ht_home_goals": pd.NA,
            "ht_away_goals": pd.NA,
            "referee": None,
        }
    )
    for dst in STAT_COLS.values():
        out[dst] = pd.NA
    extra_odds = {
        "odds_home": ["AvgH", "PSH", "B365H"],
        "odds_draw": ["AvgD", "PSD", "B365D"],
        "odds_away": ["AvgA", "PSA", "B365A"],
        "odds_close_home": ["AvgCH", "PSCH", "B365CH"],
        "odds_close_draw": ["AvgCD", "PSCD", "B365CD"],
        "odds_close_away": ["AvgCA", "PSCA", "B365CA"],
        "odds_over25": [],
        "odds_under25": [],
    }
    for dst, cands in extra_odds.items():
        out[dst] = _first_available(df, cands)
    out["status"] = np.where(out["home_goals"].isna(), "scheduled", "played")
    out = out.dropna(subset=["date"])
    if min_start_year is not None:
        out = out[pd.to_datetime(out["date"]) >= pd.Timestamp(min_start_year, 7, 1)]
    return out.reindex(columns=OUTPUT_COLS)


def download(
    start_years: list[int],
    raw_dir: Path,
    leagues: list[str] | None = None,
    refresh_current: bool = True,
) -> tuple[pd.DataFrame, list[str]]:
    """Descarga y une todas las ligas pedidas. Devuelve (partidos, avisos).

    Los archivos de temporadas pasadas se guardan en caché y no se vuelven a
    bajar. La temporada vigente y las ligas extra se refrescan siempre.
    """
    codes = leagues or list(ALL_LEAGUES)
    current = max(start_years)
    frames, warnings = [], []
    for code in codes:
        league = ALL_LEAGUES[code]
        if league.extra:
            cache = raw_dir / "football_data" / "extra" / f"{code}.csv"
            try:
                raw = fetch(extra_url(code), cache, refresh=refresh_current)
                frames.append(parse_extra_csv(raw, league, min(start_years)))
            except DownloadError as e:
                warnings.append(str(e))
            continue
        for y in start_years:
            cache = raw_dir / "football_data" / fd_season_code(y) / f"{code}.csv"
            try:
                raw = fetch(main_url(code, y), cache, refresh=refresh_current and y == current)
                frames.append(parse_main_csv(raw, league, y))
            except DownloadError as e:
                warnings.append(str(e))
            except Exception as e:  # archivo dañado o con formato inesperado
                warnings.append(f"{code} {y}: no se pudo leer ({e})")
    if not frames:
        return pd.DataFrame(columns=OUTPUT_COLS), warnings
    return pd.concat(frames, ignore_index=True), warnings


# --- Próximos partidos con cuotas -------------------------------------------
# Football-Data publica cada semana los partidos de los próximos días con sus
# cuotas (solo ligas, no Champions). Se cargan como partidos "scheduled":
# cuando se juegan, el archivo de la temporada trae el resultado y la fila
# se actualiza.

FIXTURES_URL = f"{BASE}/fixtures.csv"
EXTRA_FIXTURES_URL = f"{BASE}/new_league_fixtures.csv"
EXTRA_BY_COUNTRY = {lg.country: lg for lg in EXTRA_LEAGUES}
EXTRA_BY_COUNTRY["United States"] = ALL_LEAGUES["USA"]


def parse_fixtures(raw: bytes, extra_raw: bytes | None, existing: pd.DataFrame) -> pd.DataFrame:
    """Une los dos archivos de próximos partidos en el formato de OUTPUT_COLS.

    La temporada de las ligas extra se copia del último partido de esa liga
    en `existing` (cada liga extra nombra sus temporadas a su manera).
    """
    from src.seasons import season_start_year

    frames = []
    df = _read_csv(raw)
    if "Div" in df.columns:
        for code, part in df.groupby("Div"):
            league = ALL_LEAGUES.get(str(code).strip())
            if league is None or league.extra:
                continue
            dates = _parse_dates(part["Date"]).dropna()
            if dates.empty:
                continue
            y = season_start_year(pd.Timestamp(dates.iloc[0]).date())
            part = part.assign(FTHG=np.nan, FTAG=np.nan)
            frames.append(parse_main_csv(part.to_csv(index=False).encode(), league, y))
    if extra_raw:
        ex = _read_csv(extra_raw)
        if "Country" in ex.columns:
            last_season = (existing.sort_values("date").groupby("competition_code")["season"].last()
                           if len(existing) else pd.Series(dtype=object))
            for country, part in ex.groupby("Country"):
                league = EXTRA_BY_COUNTRY.get(str(country).strip())
                if league is None or league.code not in last_season.index:
                    continue
                part = part.assign(Season=last_season[league.code], HG=np.nan, AG=np.nan)
                frames.append(parse_extra_csv(part.to_csv(index=False).encode(), league))
    if not frames:
        return pd.DataFrame(columns=OUTPUT_COLS)
    out = pd.concat(frames, ignore_index=True)
    out["status"] = "scheduled"
    return out


def download_fixtures(raw_dir: Path, existing: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Próximos partidos con cuotas. Siempre se refresca (cambia cada semana)."""
    warnings = []
    try:
        raw = fetch(FIXTURES_URL, raw_dir / "football_data" / "fixtures.csv", refresh=True)
    except DownloadError as e:
        return pd.DataFrame(columns=OUTPUT_COLS), [str(e)]
    try:
        extra = fetch(EXTRA_FIXTURES_URL, raw_dir / "football_data" / "new_league_fixtures.csv", refresh=True)
    except DownloadError as e:
        extra, warnings = None, [str(e)]
    return parse_fixtures(raw, extra, existing), warnings
