"""Estadísticas de jugadores por temporada (goles, minutos, tiros).

Fuente principal: FBref mediante la librería soccerdata (FBref bloquea
descargas desde servidores en la nube, así que se corre desde la PC).
Respaldo: Understat (5 grandes ligas, incluye xG).

Ambas devuelven la misma tabla:
player_id, player, team, league_code, season, position, games, minutes,
goals, assists, shots, xg, source
"""
from __future__ import annotations

import codecs
import json
import logging
import re
from pathlib import Path

import pandas as pd

from src.seasons import season_label
from src.sources.http import DownloadError, fetch

log = logging.getLogger(__name__)

OUTPUT_COLS = ["player_id", "player", "team", "league_code", "season", "position", "games",
               "minutes", "goals", "assists", "shots", "xg", "source"]

# ---------------------------------------------------------------- Understat
UNDERSTAT_LEAGUES = {"E0": "EPL", "SP1": "La_liga", "D1": "Bundesliga", "I1": "Serie_A", "F1": "Ligue_1"}
UNDERSTAT_BASE = "https://understat.com"


def parse_understat_players(players: list[dict], league_code: str, start_year: int) -> pd.DataFrame:
    df = pd.DataFrame(players)
    if df.empty:
        return pd.DataFrame(columns=OUTPUT_COLS)
    num = lambda c: pd.to_numeric(df.get(c), errors="coerce")  # noqa: E731
    out = pd.DataFrame({
        "player_id": df["id"].astype(str),
        "player": df["player_name"].astype(str),
        # Un jugador traspasado aparece como "Equipo A,Equipo B": se toma el último.
        "team": df["team_title"].astype(str).str.split(",").str[-1].str.strip(),
        "league_code": league_code,
        "season": season_label(start_year),
        "position": df.get("position"),
        "games": num("games").astype("Int64"),
        "minutes": num("time").astype("Int64"),
        "goals": num("goals").astype("Int64"),
        "assists": num("assists").astype("Int64"),
        "shots": num("shots").astype("Int64"),
        "xg": num("xG"),
        "source": "understat",
    })
    return out[OUTPUT_COLS]


def _extract_embedded_json(html: str, var: str) -> list[dict]:
    """Formato antiguo de Understat: var playersData = JSON.parse('\\x5B...')."""
    m = re.search(rf"var\s+{var}\s*=\s*JSON\.parse\('(.+?)'\)", html, re.S)
    if not m:
        raise ValueError(f"No se encontró {var} en la página")
    return json.loads(codecs.decode(m.group(1), "unicode_escape"))


def download_understat(start_years: list[int], raw_dir: Path) -> tuple[pd.DataFrame, list[str]]:
    frames, warnings = [], []
    current = max(start_years)
    for code, slug in UNDERSTAT_LEAGUES.items():
        for y in start_years:
            cache = raw_dir / "understat" / f"{slug}_{y}.json"
            url = f"{UNDERSTAT_BASE}/getLeagueData/{slug}/{y}"
            try:
                raw = fetch(url, cache, refresh=y == current, min_interval=2.0, headers={
                    "X-Requested-With": "XMLHttpRequest",
                    "Referer": f"{UNDERSTAT_BASE}/league/{slug}/{y}",
                })
                try:
                    players = json.loads(raw)["players"]
                except (ValueError, KeyError):
                    html = fetch(f"{UNDERSTAT_BASE}/league/{slug}/{y}", None, min_interval=2.0).decode("utf-8")
                    players = _extract_embedded_json(html, "playersData")
                    cache.write_text(json.dumps({"players": players}), encoding="utf-8")
                frames.append(parse_understat_players(players, code, y))
            except (DownloadError, ValueError) as e:
                if cache.exists():
                    cache.unlink()  # no guardar páginas de error
                warnings.append(f"Understat {slug} {y}: {e}")
                if len(warnings) >= 3 and not frames:
                    warnings.append("Understat no responde: se detiene.")
                    return pd.DataFrame(columns=OUTPUT_COLS), warnings
    if not frames:
        return pd.DataFrame(columns=OUTPUT_COLS), warnings
    return pd.concat(frames, ignore_index=True), warnings


# ---------------------------------------------------------------- FBref (soccerdata)
FBREF_LEAGUES = {"E0": "ENG-Premier League", "SP1": "ESP-La Liga", "D1": "GER-Bundesliga",
                 "I1": "ITA-Serie A", "F1": "FRA-Ligue 1"}


def _flat(col) -> str:
    if isinstance(col, tuple):
        parts = [str(p) for p in col if p and not str(p).startswith("Unnamed")]
        return "_".join(parts)
    return str(col)


def parse_fbref_standard(df: pd.DataFrame) -> pd.DataFrame:
    """Aplana la tabla 'standard' de soccerdata.FBref.read_player_season_stats."""
    if df.empty:
        return pd.DataFrame(columns=OUTPUT_COLS)
    df = df.reset_index()
    df.columns = [_flat(c) for c in df.columns]
    rev = {v: k for k, v in FBREF_LEAGUES.items()}

    def pick(*names):
        for n in names:
            if n in df.columns:
                return pd.to_numeric(df[n], errors="coerce")
        return pd.Series(pd.NA, index=df.index)

    season = df["season"].astype(str).map(lambda s: f"20{s[:2]}/{s[2:]}" if len(s) == 4 else s)
    out = pd.DataFrame({
        "player_id": df["player"].astype(str) + "|" + df["team"].astype(str),
        "player": df["player"].astype(str),
        "team": df["team"].astype(str),
        "league_code": df["league"].map(rev),
        "season": season,
        "position": df.get("pos"),
        "games": pick("Playing Time_MP", "MP").astype("Int64"),
        "minutes": pick("Playing Time_Min", "Min").astype("Int64"),
        "goals": pick("Performance_Gls", "Gls").astype("Int64"),
        "assists": pick("Performance_Ast", "Ast").astype("Int64"),
        "shots": pick("Standard_Sh", "Sh").astype("Int64"),
        "xg": pick("Expected_xG", "xG"),
        "source": "fbref",
    })
    return out[OUTPUT_COLS]


def download_fbref(start_years: list[int]) -> tuple[pd.DataFrame, list[str]]:
    try:
        import soccerdata as sd  # instalación opcional
    except ImportError:
        return pd.DataFrame(columns=OUTPUT_COLS), [
            "FBref: falta la librería soccerdata (pip install soccerdata)."]
    try:
        fb = sd.FBref(leagues=list(FBREF_LEAGUES.values()), seasons=[f"{y}-{y + 1}" for y in start_years])
        df = fb.read_player_season_stats(stat_type="standard")
        return parse_fbref_standard(df), []
    except Exception as e:  # bloqueo de Cloudflare, cambios en la web, etc.
        return pd.DataFrame(columns=OUTPUT_COLS), [f"FBref: no se pudo descargar ({e})"]
