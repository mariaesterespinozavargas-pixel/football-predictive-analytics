"""Analiza un partido desde la terminal (mientras no exista la app).

Uso:
    python scripts/predict_match.py E0 Arsenal Liverpool 2026-12-20 --hora 17:30
    python scripts/predict_match.py SP1 "Real Madrid" Barcelona 2027-01-10 --cuotas 2.1 3.5 3.4

Los nombres son los de Football-Data (ver la tabla teams de la base).
"""
from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")

from sqlalchemy import text  # noqa: E402

from src import database as db  # noqa: E402
from src.models.predict import predict_match  # noqa: E402


def team_id(engine, name: str) -> int:
    with engine.connect() as conn:
        rows = conn.execute(text("SELECT id, name FROM teams WHERE lower(name) = lower(:n)"), {"n": name}).all()
        if not rows:
            rows = conn.execute(text("SELECT id, name FROM teams WHERE lower(name) LIKE lower(:n)"),
                                {"n": f"%{name}%"}).all()
    if len(rows) != 1:
        options = ", ".join(r.name for r in rows[:10]) or "ninguno"
        raise SystemExit(f"No se encontró un único equipo para '{name}' (opciones: {options})")
    return rows[0].id


def pct(x: float) -> str:
    return f"{100 * x:.1f} %"


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Analiza un partido futuro")
    p.add_argument("liga", help="código de la competición (E0, SP1, UCL...)")
    p.add_argument("local")
    p.add_argument("visitante")
    p.add_argument("fecha", help="AAAA-MM-DD")
    p.add_argument("--hora", help="hora local HH:MM")
    p.add_argument("--neutral", action="store_true", help="campo neutral")
    p.add_argument("--cuotas", nargs=3, type=float, metavar=("L", "E", "V"), help="cuotas 1X2 si ya existen")
    a = p.parse_args(argv)

    engine = db.get_engine()
    h, v = team_id(engine, a.local), team_id(engine, a.visitante)
    r = predict_match(engine, a.liga, h, v, a.fecha, time=a.hora, neutral=a.neutral,
                      odds=tuple(a.cuotas) if a.cuotas else None)
    s = r["simulation"]
    print(f"\n{a.local} vs {a.visitante} · {a.fecha} · modelo: {r['model']}\n")
    print(f"  Gana {a.local:<20s} {pct(r['p_home']):>8s}   (90 %: {pct(s['p90_low'][0])} a {pct(s['p90_high'][0])})")
    print(f"  Empate {'':<18s} {pct(r['p_draw']):>8s}")
    print(f"  Gana {a.visitante:<20s} {pct(r['p_away']):>8s}   (90 %: {pct(s['p90_low'][2])} a {pct(s['p90_high'][2])})")
    print(f"\n  Goles esperados: {r['expected_goals_home']:.2f} - {r['expected_goals_away']:.2f}")
    print(f"  Marcador más probable: {r['most_likely_score']} ({pct(r['most_likely_score_prob'])})")
    print(f"  Más de 2,5 goles: {pct(r['over_25'])} · Ambos marcan: {pct(r['btts'])}")
    print(f"  Confianza: {s['confidence']} · Probabilidad de sorpresa: {pct(s['upset_prob'])}")
    if r["corners"]:
        c = r["corners"]
        print(f"  Córners esperados: {c['expected_total']:.1f} · Más de 9,5: {pct(c['over_95'])}")
    else:
        print("  Córners: sin datos para esta competición")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
