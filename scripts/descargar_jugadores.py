"""Descarga las estadísticas de jugadores en la PC y las deja en un CSV.

FBref y Understat bloquean las descargas que salen de servidores en la
nube, pero desde una casa funcionan. Este script solo descarga y guarda
un archivo: no necesita la base ni los modelos. Después el CSV se carga
en la base con:

    python scripts/update_data.py --offline --seasons 3 --jugadores data/jugadores.csv

Uso (en la carpeta del proyecto):
    pip install pandas requests soccerdata
    python scripts/descargar_jugadores.py                  # temporada actual y la anterior
    python scripts/descargar_jugadores.py --seasons 3
    python scripts/descargar_jugadores.py --solo understat # si FBref falla
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402

from src.seasons import recent_start_years  # noqa: E402
from src.sources import players  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Descarga goles, minutos y tiros por jugador")
    p.add_argument("--seasons", type=int, default=2, help="cuántas temporadas (la actual incluida)")
    p.add_argument("--solo", choices=["fbref", "understat"], help="usar una sola fuente")
    p.add_argument("--salida", type=Path, default=ROOT / "data" / "jugadores.csv")
    args = p.parse_args(argv)

    years = recent_start_years(args.seasons)
    frames, avisos = [], []
    if args.solo in (None, "fbref"):
        print("Descargando FBref (puede tardar 10-20 minutos: la web pide ir despacio)...", flush=True)
        df, w = players.download_fbref(years)
        frames.append(df)
        avisos += w
        print(f"  FBref: {len(df):,} filas")
    if args.solo in (None, "understat"):
        print("Descargando Understat (5 grandes ligas, con xG)...", flush=True)
        df, w = players.download_understat(years, ROOT / "data" / "raw")
        frames.append(df)
        avisos += w
        print(f"  Understat: {len(df):,} filas")
    for a in avisos[:10]:
        print(" aviso:", a)
    datos = [f for f in frames if not f.empty]
    if not datos:
        print("\nNo se descargó nada. Revisa los avisos de arriba.")
        return 1
    out = pd.concat(datos, ignore_index=True)
    args.salida.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.salida, index=False, encoding="utf-8")
    print(f"\nListo: {len(out):,} filas en {args.salida}")
    print("Ese archivo es el que hay que subir al chat del proyecto.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
