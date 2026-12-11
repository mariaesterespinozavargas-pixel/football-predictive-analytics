"""¿Cuánta historia necesita la app publicada en Render?

El plan gratuito de Render da 512 MB de memoria. Con los 232.000 partidos
desde 2005 la API llega a unos 950 MB durante un análisis, así que en la
nube se cargan solo los partidos desde una fecha (HISTORIA_DESDE).

Las variables que miran lejos son el Elo propio (arranca en 1500 y necesita
partidos para "calentarse") y el historial directo. Este experimento toma
partidos ya jugados del último mes, los predice como si fueran futuros con
toda la historia y con ventanas más cortas, y compara:

- la diferencia máxima y media en las probabilidades 1X2,
- la memoria máxima del proceso (cada ventana corre en un proceso aparte).

Uso:  python scripts/experimento_historia_render.py   (unos 5 minutos)
"""
from __future__ import annotations

import json
import resource
import subprocess
import sys
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")

VENTANAS = [None, "2012-07-01", "2016-07-01", "2019-07-01"]
LIGAS = ["E0", "SP1", "I1", "D1", "F1", "N1", "P1", "E1", "ARG", "BRA"]
POR_LIGA = 4
SALIDA = ROOT / "reports" / "experimento_historia_render.csv"


def muestra() -> list[dict]:
    """Los últimos partidos jugados de varias ligas (antes del último día con datos)."""
    from src import database as db
    from src.features.data import load_matches, played_mask

    m = load_matches(db.get_engine(), since="2026-07-01")
    m = m[played_mask(m) & m["competition_code"].isin(LIGAS)]
    filas = m.sort_values("date").groupby("competition_code").tail(POR_LIGA)
    return [{"competicion": r.competition_code, "equipo_local_id": int(r.home_team_id),
             "equipo_visitante_id": int(r.away_team_id), "fecha": r.date.date().isoformat(),
             "simulaciones": 2000, "guardar": False} for r in filas.itertuples()]


def correr(desde: str | None, pedidos: list[dict]) -> dict:
    """Corre en un proceso nuevo para medir la memoria de cada ventana por separado."""
    from src.api.service import Analyzer

    a = Analyzer(history_since=desde)
    probs = []
    for p in pedidos:
        r = a.analyze(p)["probabilidades"]
        probs.append([r["local"], r["empate"], r["visitante"]])
    pico = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    return {"desde": desde, "partidos_cargados": len(a.matches), "pico_mb": round(pico), "probs": probs}


def main() -> int:
    if len(sys.argv) == 3 and sys.argv[1] == "--hijo":
        args = json.loads(sys.argv[2])
        print("RESULTADO" + json.dumps(correr(args["desde"], args["pedidos"])))
        return 0

    import numpy as np
    import pandas as pd

    pedidos = muestra()
    print(f"{len(pedidos)} partidos de prueba")
    res = []
    for desde in VENTANAS:
        out = subprocess.run([sys.executable, __file__, "--hijo", json.dumps({"desde": desde, "pedidos": pedidos})],
                             capture_output=True, text=True, check=True).stdout
        res.append(json.loads(out.split("RESULTADO", 1)[1]))
        print(f"desde {desde or 'todo'}: {res[-1]['partidos_cargados']} partidos, pico {res[-1]['pico_mb']} MB")

    base = np.array(res[0]["probs"])
    filas = []
    for r in res:
        dif = np.abs(np.array(r["probs"]) - base)
        filas.append({"historia_desde": r["desde"] or "2005 (todo)", "partidos_cargados": r["partidos_cargados"],
                      "pico_memoria_mb": r["pico_mb"], "dif_max_pp": round(100 * dif.max(), 2),
                      "dif_media_pp": round(100 * dif.mean(), 2)})
    tabla = pd.DataFrame(filas)
    tabla.to_csv(SALIDA, index=False)
    print(tabla.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
