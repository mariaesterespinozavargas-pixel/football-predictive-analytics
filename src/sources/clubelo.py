"""ClubElo (api.clubelo.com): rating Elo de clubes europeos.

Cada consulta por fecha devuelve un CSV con columnas
Rank,Club,Country,Level,Elo,From,To. "From" y "To" indican el período en
que ese valor estuvo vigente, así que con una consulta por semana se
reconstruye la historia completa sin huecos.
"""
from __future__ import annotations

import io
import logging
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

from src.sources.http import DownloadError, fetch

log = logging.getLogger(__name__)

BASE = "http://api.clubelo.com"
SOURCE = "clubelo"

# Código de país de ClubElo -> nombre usado en Football-Data
COUNTRY_CODES = {
    "ENG": "England", "ESP": "Spain", "GER": "Germany", "ITA": "Italy", "FRA": "France",
    "NED": "Netherlands", "POR": "Portugal", "BEL": "Belgium", "TUR": "Turkey",
    "SCO": "Scotland", "GRE": "Greece", "AUT": "Austria", "SUI": "Switzerland",
    "DEN": "Denmark", "NOR": "Norway", "SWE": "Sweden", "POL": "Poland", "ROM": "Romania",
    "RUS": "Russia", "UKR": "Ukraine", "CRO": "Croatia", "SRB": "Serbia", "CZE": "Czech Republic",
    "SVK": "Slovakia", "SLO": "Slovenia", "HUN": "Hungary", "BUL": "Bulgaria", "CYP": "Cyprus",
    "ISR": "Israel", "AZE": "Azerbaijan", "KAZ": "Kazakhstan", "BLR": "Belarus", "MOL": "Moldova",
    "FIN": "Finland", "IRL": "Ireland", "NIR": "Northern Ireland", "WAL": "Wales", "ISL": "Iceland",
    "LUX": "Luxembourg", "ARM": "Armenia", "GEO": "Georgia", "ALB": "Albania", "KOS": "Kosovo",
    "MKD": "North Macedonia", "BOS": "Bosnia and Herzegovina", "MNE": "Montenegro",
    "LAT": "Latvia", "LTU": "Lithuania", "EST": "Estonia", "MLT": "Malta", "FAR": "Faroe Islands",
    "GIB": "Gibraltar", "AND": "Andorra",
}

OUTPUT_COLS = ["club", "country", "elo", "valid_from", "valid_to"]


def snapshot_url(d: date) -> str:
    return f"{BASE}/{d.isoformat()}"


def parse_snapshot(raw: bytes | str) -> pd.DataFrame:
    text = raw.decode("utf-8") if isinstance(raw, bytes) else raw
    df = pd.read_csv(io.StringIO(text))
    if df.empty or "Club" not in df.columns:
        return pd.DataFrame(columns=OUTPUT_COLS)
    out = pd.DataFrame({
        "club": df["Club"].astype(str).str.strip(),
        "country": df["Country"].map(lambda c: COUNTRY_CODES.get(str(c), str(c))),
        "elo": pd.to_numeric(df["Elo"], errors="coerce"),
        "valid_from": pd.to_datetime(df["From"], errors="coerce").dt.date,
        "valid_to": pd.to_datetime(df["To"], errors="coerce").dt.date,
    })
    return out.dropna(subset=["elo", "valid_from", "valid_to"])


def weekly_dates(start: date, end: date) -> list[date]:
    out, d = [], start
    while d <= end:
        out.append(d)
        d += timedelta(days=7)
    if out and out[-1] != end:
        out.append(end)
    return out


def download(start: date, end: date, raw_dir: Path, refresh_last: bool = True) -> tuple[pd.DataFrame, list[str]]:
    """Baja una foto por semana entre start y end y une los períodos sin duplicados."""
    frames, warnings, failures = [], [], 0
    dates = weekly_dates(start, end)
    for i, d in enumerate(dates):
        cache = raw_dir / "clubelo" / f"{d.isoformat()}.csv"
        try:
            raw = fetch(snapshot_url(d), cache, refresh=refresh_last and i == len(dates) - 1,
                        min_interval=1.0, retries=2, timeout=40)
            frames.append(parse_snapshot(raw))
            failures = 0
        except DownloadError as e:
            failures += 1
            warnings.append(f"ClubElo {d}: {e}")
            if failures >= 3:
                warnings.append("ClubElo no responde: se detiene la descarga de Elo.")
                break
    if not frames:
        return pd.DataFrame(columns=OUTPUT_COLS), warnings
    df = pd.concat(frames, ignore_index=True)
    df = df.drop_duplicates(subset=["club", "country", "valid_from"]).sort_values(["club", "valid_from"])
    return df.reset_index(drop=True), warnings
