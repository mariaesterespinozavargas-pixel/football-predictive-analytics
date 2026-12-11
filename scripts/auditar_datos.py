"""Auditoría de la base de partidos.

Revisa lo que puede ensuciar los modelos sin que se note: partidos
repetidos, equipos que "juegan" dos veces el mismo día, resultados
imposibles, estadísticas en cero que en realidad faltan, cuotas sin
sentido y cobertura de cada competición.

No cambia nada en la base: solo informa. El resultado queda en
reports/auditoria_datos.json y se resume en docs/DATOS.md.

Uso:  python scripts/auditar_datos.py
"""
from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src import database as db  # noqa: E402
from src.features.data import load_matches, played_mask  # noqa: E402

SALIDA = ROOT / "reports" / "auditoria_datos.json"
STATS = ["shots", "shots_target", "corners", "fouls", "yellow", "red"]


def auditar(m: pd.DataFrame) -> dict:
    p = m[played_mask(m)]
    out: dict = {"partidos": int(len(m)), "jugados": int(len(p)),
                 "estados": {k: int(v) for k, v in m["status"].value_counts().items()}}

    # 1. Identidad: el mismo partido dos veces (misma fecha y mismos equipos)
    clave = ["date", "home_team_id", "away_team_id"]
    dup = m[m.duplicated(clave, keep=False)].sort_values(clave)
    out["duplicados_misma_fecha_y_equipos"] = int(dup.duplicated(clave).sum())
    out["duplicados_ejemplos"] = dup.head(6)[["match_id", "competition_code", "date", "home_team_id",
                                              "away_team_id", "source"]].astype(str).to_dict("records")
    # El mismo cruce con un día de diferencia en dos fuentes (fecha corrida por zona horaria)
    s = p.sort_values(["home_team_id", "away_team_id", "date"])
    gap = s.groupby(["home_team_id", "away_team_id"])["date"].diff().dt.days
    out["mismo_cruce_a_1_dia"] = int((gap <= 1).sum())

    # 2. Un equipo con dos partidos el mismo día
    long = pd.concat([p[["date", "home_team_id"]].rename(columns={"home_team_id": "t"}),
                      p[["date", "away_team_id"]].rename(columns={"away_team_id": "t"})])
    out["equipo_dos_partidos_mismo_dia"] = int(long.duplicated().sum())

    # 3. Resultados
    gh, ga = p["home_goals"], p["away_goals"]
    out["goles_negativos"] = int(((gh < 0) | (ga < 0)).sum())
    out["goles_mayores_a_10"] = int(((gh > 10) | (ga > 10)).sum())
    ht = p.dropna(subset=["home_goals"])
    out["entretiempo_mayor_que_final"] = 0  # no está en la tabla cargada; ver abajo con SQL
    out["local_igual_visitante"] = int((m["home_team_id"] == m["away_team_id"]).sum())
    out["jugados_en_el_futuro"] = int((p["date"] > pd.Timestamp.today()).sum())

    # 4. Estadísticas: cero real o dato que falta
    ceros = {}
    for st in STATS:
        h, a = p[f"home_{st}"], p[f"away_{st}"]
        con = h.notna() & a.notna()
        ceros[st] = {"con_dato": int(con.sum()),
                     "ambos_en_cero": int(((h == 0) & (a == 0) & con).sum())}
    out["estadisticas"] = ceros
    tiros = p["home_shots"].notna() & p["home_shots_target"].notna()
    out["tiros_a_puerta_mayor_que_tiros"] = int(
        ((p["home_shots_target"] > p["home_shots"]) & tiros).sum()
        + ((p["away_shots_target"] > p["away_shots"]) & tiros).sum())
    # Partido con goles pero 0 tiros a puerta registrados: el cero es "sin dato"
    out["goles_sin_tiros_a_puerta"] = int(((p["home_goals"] > 0) & (p["home_shots_target"] == 0)).sum()
                                          + ((p["away_goals"] > 0) & (p["away_shots_target"] == 0)).sum())

    # 5. Cuotas
    for tipo, cols in (("apertura", ["odds_home", "odds_draw", "odds_away"]),
                       ("cierre", ["odds_close_home", "odds_close_draw", "odds_close_away"])):
        o = p[cols].astype(float)
        ok = o.notna().all(axis=1)
        margen = (1 / o[ok]).sum(axis=1)
        out[f"cuotas_{tipo}"] = {
            "partidos": int(ok.sum()),
            "cuota_menor_a_1_01": int((o[ok] < 1.01).any(axis=1).sum()),
            "margen_fuera_de_0_98_a_1_30": int(((margen < 0.98) | (margen > 1.30)).sum()),
            "margen_mediano": round(float(margen.median()), 4) if len(margen) else None,
        }

    # 6. Cobertura por competición
    cob = p.groupby("competition_code").agg(partidos=("match_id", "size"), desde=("date", "min"),
                                            hasta=("date", "max"), temporadas=("season", "nunique"),
                                            con_corners=("home_corners", lambda s: float(s.notna().mean())),
                                            con_cuotas=("odds_close_home", lambda s: float(s.notna().mean())))
    cob["desde"] = cob["desde"].dt.date.astype(str)
    cob["hasta"] = cob["hasta"].dt.date.astype(str)
    out["cobertura"] = cob.round(3).reset_index().to_dict("records")

    # 7. Equipos con poca historia (el modelo sabe poco de ellos)
    n = long.groupby("t").size()
    out["equipos_con_menos_de_20_partidos"] = int((n < 20).sum())
    out["equipos"] = int(len(n))
    return out


def main() -> int:
    engine = db.get_engine()
    m = load_matches(engine)
    res = auditar(m)
    with engine.connect() as conn:
        ht = pd.read_sql("SELECT ht_home_goals, ht_away_goals, home_goals, away_goals FROM matches "
                         "WHERE ht_home_goals IS NOT NULL AND home_goals IS NOT NULL", conn)
    res["entretiempo_mayor_que_final"] = int(((ht.ht_home_goals > ht.home_goals)
                                              | (ht.ht_away_goals > ht.away_goals)).sum())
    SALIDA.write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str))
    resumen = {k: v for k, v in res.items() if k not in ("cobertura", "duplicados_ejemplos")}
    print(json.dumps(resumen, ensure_ascii=False, indent=1, default=str))
    print(f"\nDetalle en {SALIDA.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
