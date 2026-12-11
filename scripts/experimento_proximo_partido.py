"""¿Qué pasa cuando no se conoce el próximo partido de cada equipo?

En la base solo hay partidos jugados. Para un partido futuro casi nunca se
sabe cuál es el siguiente partido de cada equipo, pero en el entrenamiento
eso faltaba en menos del 0,3 % de los casos. Este experimento toma los
partidos que los modelos no vieron (desde la fecha de calibración) y los
predice de tres formas:

1. Con el próximo partido real (como en la evaluación de la Fase 3).
2. Como si no se conociera (lo que pasaba en la app).
3. Sin conocerlo, pero con un calendario típico (la mediana del
   entrenamiento), que es lo que hace ahora src/models/predict.py.

Uso:  python scripts/experimento_proximo_partido.py   (unos 2 minutos)
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.models.dataset import load_table  # noqa: E402
from src.models.metrics import log_loss  # noqa: E402
from src.models.predict import NEXT_COLS, ensemble_probabilities, load_bundle, training_medians  # noqa: E402


def main() -> int:
    bundle = load_bundle()
    models = bundle["models"]
    medians = training_medians(models)
    df = load_table()
    df = df[df["date"] >= pd.Timestamp(bundle["calibrated_until"])].reset_index(drop=True)
    y = np.select([df.home_goals > df.away_goals, df.home_goals == df.away_goals], [0, 1], 2)

    unknown = df.copy()
    for s in ("home", "away"):
        for c in ("days_to_next", "next_european", "next_knockout"):
            unknown[f"{s}_{c}"] = np.nan
        unknown[f"{s}_next_known"] = 0
        unknown[f"{s}_rotation_calendar"] = 0
        unknown[f"{s}_rotation_risk"] = unknown[f"{s}_nothing_to_play"].fillna(0).astype(int)
    typical = unknown.copy()
    for s in ("home", "away"):
        for c in NEXT_COLS:
            typical[f"{s}_{c}"] = medians[f"{s}_{c}"]

    print(f"{len(df)} partidos desde {bundle['calibrated_until']}; el local ganó el {np.mean(y == 0):.1%}\n")
    print(f"{'Caso':<42s}{'Log-Loss':>9s}{'P(local) media':>16s}")
    for name, d in (("Próximo partido conocido", df), ("Próximo partido desconocido", unknown),
                    ("Desconocido + calendario típico", typical)):
        p = ensemble_probabilities(models, d, "sin_cuotas")
        print(f"{name:<42s}{log_loss(p, y):>9.4f}{p[:, 0].mean():>16.1%}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
