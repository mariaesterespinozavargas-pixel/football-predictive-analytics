"""Calcula las variables de todos los partidos jugados y las guarda.

Uso (desde la carpeta del proyecto, después de update_data.py):
    python scripts/build_features.py               # tabla completa -> data/features.csv.gz
    python scripts/build_features.py --check 20    # además revisa fuga de datos en 20 fechas al azar

La revisión de fuga borra los resultados desde una fecha en adelante,
vuelve a calcular las variables de esa fecha y comprueba que salen
idénticas. Si algo cambia, una variable estaba mirando el futuro.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src import database as db  # noqa: E402
from src.features.build import build_features, feature_columns, training_table  # noqa: E402
from src.features.data import load_matches, played_mask  # noqa: E402

OUTPUT = ROOT / "data" / "features.csv.gz"
RESULT_COLS = ["home_goals", "away_goals", "home_shots", "away_shots", "home_shots_target",
               "away_shots_target", "home_corners", "away_corners", "home_fouls", "away_fouls",
               "home_yellow", "away_yellow", "home_red", "away_red"]


def check_leakage(engine, table: pd.DataFrame, n_dates: int, seed: int = 0) -> int:
    m = load_matches(engine)
    clubelo = db.read_table(engine, db.elo_ratings)
    stadiums = db.read_table(engine, db.stadiums)
    cols = feature_columns(table)
    rng = np.random.default_rng(seed)
    dates = rng.choice(table["date"].unique(), size=n_dates, replace=False)
    bad = 0
    for d in sorted(dates):
        hidden = m.copy()
        future = hidden["date"] >= d
        hidden.loc[future, RESULT_COLS] = np.nan
        hidden.loc[future, "status"] = "scheduled"
        target = m[(m["date"] == d) & played_mask(m)]
        again = build_features(hidden, target, clubelo, stadiums).set_index("match_id")[cols]
        before = table.set_index("match_id").loc[again.index, cols]
        diff = ~np.isclose(before.astype(float), again.astype(float), equal_nan=True)
        if diff.any():
            bad += 1
            wrong = sorted({cols[j] for j in np.where(diff)[1]})
            print(f"  {pd.Timestamp(d).date()}: CAMBIAN {wrong}")
        else:
            print(f"  {pd.Timestamp(d).date()}: ok ({len(target)} partidos)")
    return bad


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Calcula las variables de los partidos")
    p.add_argument("--check", type=int, default=0, help="fechas al azar para revisar fuga de datos")
    p.add_argument("--output", type=Path, default=OUTPUT)
    args = p.parse_args(argv)

    engine = db.get_engine()
    t0 = time.time()
    table = training_table(engine)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.output, index=False)
    n_feat = len(feature_columns(table))
    print(f"{len(table):,} partidos, {n_feat} variables, {time.time() - t0:.0f} s -> {args.output}")
    if args.check:
        print(f"Revisión de fuga de datos en {args.check} fechas:")
        bad = check_leakage(engine, table, args.check)
        print("Sin fuga de datos." if bad == 0 else f"ATENCIÓN: {bad} fechas con diferencias.")
        return 1 if bad else 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
