"""Descarga y actualiza todos los datos del proyecto.

Uso (desde la carpeta del proyecto):
    python scripts/update_data.py                 # todo, últimas 11 temporadas
    python scripts/update_data.py --seasons 5     # menos temporadas
    python scripts/update_data.py --only football-data openfootball
    python scripts/update_data.py --offline       # usa solo los archivos ya descargados

Lo que no se pueda descargar (por ejemplo, si un sitio está caído) se
avisa al final y el resto se carga igual.
"""
from __future__ import annotations

import argparse
import logging
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402

from src import database as db  # noqa: E402
from src import etl_pipeline  # noqa: E402
from src.seasons import recent_start_years, season_label  # noqa: E402
from src.sources import clubelo, football_data, openfootball, players  # noqa: E402

SOURCES = ["football-data", "openfootball", "clubelo", "understat", "fbref"]
RAW_DIR = ROOT / "data" / "raw"
REPORT = ROOT / "data" / "reports" / "team_name_matches.csv"


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Actualiza los datos de fútbol")
    p.add_argument("--seasons", type=int, default=22,
                   help="temporadas hacia atrás, incluida la actual (22 = desde 2005/06)")
    p.add_argument("--only", nargs="+", choices=SOURCES, help="descargar solo estas fuentes")
    p.add_argument("--leagues", nargs="+", help="códigos de liga de Football-Data (ej. E0 SP1)")
    p.add_argument("--offline", action="store_true", help="no descargar; usar la caché de data/raw")
    p.add_argument("--rebuild", action="store_true",
                   help="borrar y volver a crear la base (usar si se cambian alias de equipos)")
    p.add_argument("--jugadores", type=Path,
                   help="CSV de scripts/descargar_jugadores.py (descargado en la PC) para cargar en la base")
    p.add_argument("--db", help="URL de base de datos (por defecto data/futbol.db o DATABASE_URL)")
    args = p.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    years = recent_start_years(args.seasons)
    wanted = set(args.only or SOURCES)
    refresh = not args.offline
    warnings: list[str] = []
    print(f"Temporadas: {season_label(years[0])} a {season_label(years[-1])}")

    fd_df = pd.DataFrame(columns=football_data.OUTPUT_COLS)
    # Football-Data siempre se lee: sus nombres de equipo son la referencia
    fd_df, w = football_data.download(years, RAW_DIR, args.leagues, refresh_current=refresh)
    warnings += w
    print(f"Football-Data: {len(fd_df):,} partidos")
    if refresh:
        fx_df, w = football_data.download_fixtures(RAW_DIR, fd_df)
        warnings += w
        if len(fx_df):
            # Un partido que ya está en los archivos de temporada no se duplica
            key = ["competition_code", "date", "home_team", "away_team"]
            known = fd_df[key].astype(str).agg("|".join, axis=1)
            fx_df = fx_df[~fx_df[key].astype(str).agg("|".join, axis=1).isin(set(known))]
            fd_df = pd.concat([fd_df, fx_df], ignore_index=True)
        print(f"Football-Data, próximos partidos con cuotas: {len(fx_df):,}")

    of_df = None
    if "openfootball" in wanted:
        of_df, w = openfootball.download(years, RAW_DIR, refresh_current=refresh)
        warnings += w
        print(f"openfootball (Champions/Europa): {len(of_df):,} partidos")

    elo_df = None
    if "clubelo" in wanted:
        start = date(years[0], 7, 1)
        elo_df, w = clubelo.download(start, date.today(), RAW_DIR, refresh_last=refresh)
        warnings += w
        print(f"ClubElo: {len(elo_df):,} períodos de rating")

    player_frames = []
    if "fbref" in wanted:
        df, w = players.download_fbref(years)
        warnings += w
        player_frames.append(df)
    if "understat" in wanted:
        df, w = players.download_understat(years, RAW_DIR)
        warnings += w
        player_frames.append(df)
    if args.jugadores:
        player_frames.append(pd.read_csv(args.jugadores, dtype={"player_id": str}))
    player_df = pd.concat([f for f in player_frames if not f.empty], ignore_index=True) \
        if any(not f.empty for f in player_frames) else None
    print(f"Jugadores: {0 if player_df is None else len(player_df):,} filas")

    engine = db.get_engine(args.db)
    if args.rebuild:
        db.metadata.drop_all(engine)
    result = etl_pipeline.run(engine, fd_df, of_df, elo_df, player_df)
    for source, n in result.counts.items():
        db.log_update(engine, source, f"{season_label(years[0])}-{season_label(years[-1])}", n, "ok")
    for w in warnings:
        db.log_update(engine, "aviso", "descarga", 0, "warning", w)
    etl_pipeline.save_report(result.report, REPORT)

    print("\nCargado en la base:", ", ".join(f"{k}={v:,}" for k, v in result.counts.items()))
    print(f"Reporte de nombres de equipos: {REPORT.relative_to(ROOT)}")
    if warnings:
        print(f"\nAvisos ({len(warnings)}):")
        for w in warnings[:40]:
            print(" -", w)
        if len(warnings) > 40:
            print(f" ... y {len(warnings) - 40} más (guardados en la tabla data_updates)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
