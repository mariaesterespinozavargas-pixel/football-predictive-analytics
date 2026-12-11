"""Predicción de un partido que todavía no se jugó (lo que usa la app).

Junta todo lo de la Fase 3:
1. Variables del partido (src/features/build.py::fixture_features).
2. Dixon-Coles ajustado con todos los partidos anteriores a hoy.
3. Modelos guardados por scripts/train_models.py (models/modelos.pkl).
4. Ensamble calibrado para el 1X2, tabla de marcadores, córners y
   simulación Monte Carlo.

Si el partido tiene cuotas publicadas se usa el ensamble "con_cuotas";
si no, el "sin_cuotas". La respuesta dice cuál se usó.
"""
from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from src.models.dataset import DC_COLS
from src.models.ensemble import combine
from src.models.scores import align_matrix, goal_markets, outcome_probs, score_matrix
from src.models.simulate import simulate_match

MODELS_FILE = Path(__file__).resolve().parents[2] / "models" / "modelos.pkl"


def load_bundle(path: Path | str = MODELS_FILE) -> dict:
    with open(path, "rb") as fh:
        return pickle.load(fh)


def add_dc_columns(feats: pd.DataFrame, dc_pred: pd.DataFrame) -> pd.DataFrame:
    """dc_pred: salida de DixonColes.predict para las mismas filas."""
    feats = feats.copy()
    feats["dc_lambda_home"] = dc_pred["dc_lambda_home"].to_numpy()
    feats["dc_lambda_away"] = dc_pred["dc_lambda_away"].to_numpy()
    ok = feats["dc_lambda_home"].notna().to_numpy()
    probs = np.full((len(feats), 3), np.nan)
    if ok.any():
        probs[ok] = outcome_probs(score_matrix(feats.loc[ok, "dc_lambda_home"], feats.loc[ok, "dc_lambda_away"],
                                               dc_pred.loc[ok, "dc_rho"].to_numpy()))
    feats["dc_p_home"], feats["dc_p_draw"], feats["dc_p_away"] = probs.T
    return feats


CONFIDENCE_LEVELS = ((0.60, "alta"), (0.45, "media"), (0.0, "baja"))


def confidence(p: np.ndarray, bands: list[dict] | None = None) -> dict:
    """Qué tan seguro está el modelo, definido por la probabilidad del favorito.

    alta: el favorito tiene 60 % o más; media: entre 45 y 60 %; baja: menos
    de 45 %. Si el paquete de modelos trae el acierto medido en las
    temporadas de prueba, se devuelve también (así "alta" tiene un número
    real detrás, no una impresión)."""
    top = float(np.max(p))
    nivel = next(name for lo, name in CONFIDENCE_LEVELS if top >= lo)
    out = {"nivel": nivel, "prob_favorito": top}
    for b in bands or []:
        if b["desde"] <= top < b["hasta"] or (top >= b["desde"] and b["hasta"] >= 1.0):
            out.update({"acierto_historico": b["acierto"], "partidos_historicos": b["partidos"],
                        "tramo": [b["desde"], b["hasta"]]})
            break
    return out


def align_simulation(sim: dict, p: np.ndarray) -> dict:
    """La simulación sale del modelo de goles; el 1X2 final, del ensamble. Se
    centran los rangos en el 1X2 final para que la app muestre números coherentes."""
    sim = dict(sim)
    base = np.array([sim["p_home"], sim["p_draw"], sim["p_away"]])
    shift = p - base
    sim["p90_low"] = np.clip(np.array(sim["p90_low"]) + shift, 0, 1).tolist()
    sim["p90_high"] = np.clip(np.array(sim["p90_high"]) + shift, 0, 1).tolist()
    sim["p_home"], sim["p_draw"], sim["p_away"] = map(float, p)
    fav = 0 if p[0] >= p[2] else 2
    sim["upset_prob"] = float(p[2 - fav])
    sim["confidence"] = confidence(p)["nivel"]
    return sim


NEXT_COLS = ("days_to_next", "next_european", "next_knockout", "next_known")


def training_medians(models: dict) -> pd.Series:
    """Mediana de cada variable en el entrenamiento.

    La regresión logística ya la guardó para rellenar vacíos (SimpleImputer),
    así que no hace falta volver a leer la tabla de entrenamiento.
    """
    out = {}
    for key, m in models.items():
        if key.startswith("logreg_"):
            out.update(dict(zip(m.features, m.model[0].statistics_)))
    return pd.Series(out, dtype=float)


def fill_unknown_next(feats: pd.DataFrame, medians: pd.Series) -> list[str]:
    """Rellena el "próximo partido" cuando no se conoce. Devuelve los lados rellenados.

    En la base solo hay partidos ya jugados, así que para un partido futuro
    casi nunca se sabe cuál es el siguiente de cada equipo. En el
    entrenamiento eso faltaba en menos del 0,3 % de los partidos (casi
    todos de final de temporada) y los modelos aprendieron algo raro de ese
    caso: sin este ajuste el local ganaba hasta 8 puntos de más. Se usa un
    calendario típico (la mediana del entrenamiento).
    """
    filled = []
    for side in ("home", "away"):
        known = feats.get(f"{side}_next_known")
        if known is None or known.iloc[0] == 1:
            continue
        for c in NEXT_COLS:
            col = f"{side}_{c}"
            if col in medians.index:
                feats[col] = medians[col]
        filled.append(side)
    return filled


def choose_variant(models: dict, has_odds: bool) -> str:
    return "con_cuotas" if has_odds and "ensemble_con_cuotas" in models else "sin_cuotas"


def ensemble_probabilities(models: dict, feats: pd.DataFrame, variant: str,
                           goal_p: np.ndarray | None = None, dc_p: np.ndarray | None = None) -> np.ndarray:
    """1X2 final (ensamble calibrado) de las filas de feats.

    goal_p y dc_p se pueden pasar ya calculados; si no, se calculan aquí.
    """
    ens = models[f"ensemble_{variant}"]
    if goal_p is None:
        gm = models["goals"]
        lh, la = gm.expected_goals(feats)
        goal_p = outcome_probs(score_matrix(lh, la, gm.rho))
    if dc_p is None:
        dc_p = feats[["dc_p_home", "dc_p_draw", "dc_p_away"]].to_numpy(float)
    members = []
    for name in ens["names"]:
        if name == "goles":
            members.append(goal_p)
        elif name == "dixon_coles":
            members.append(dc_p)
        else:
            members.append(models[f"{name}_{variant}"].predict_proba(feats))
    return ens["calibrator"].transform(combine(members, ens["weights"]))


def predict_fixtures(bundle: dict, feats: pd.DataFrame, n_sims: int = 10_000) -> list[dict]:
    """feats: variables de uno o más partidos futuros, con las columnas de Dixon-Coles."""
    models = bundle["models"]
    for c in DC_COLS:
        if c not in feats:
            feats[c] = np.nan
    gm = models["goals"]
    lh, la = gm.expected_goals(feats)
    mat = score_matrix(lh, la, gm.rho)
    goal_p = outcome_probs(mat)
    dc_p = feats[["dc_p_home", "dc_p_draw", "dc_p_away"]].to_numpy(float)
    has_odds = feats.get("market_known", pd.Series(0, index=feats.index)).fillna(0).to_numpy() == 1

    results = []
    for i in range(len(feats)):
        variant = choose_variant(models, bool(has_odds[i]))
        row = feats.iloc[[i]]
        p = ensemble_probabilities(models, row, variant, goal_p[[i]], dc_p[[i]])[0]
        sim = align_simulation(simulate_match(float(lh[i]), float(la[i]), gm.rho, n_sims=n_sims), p)
        # La tabla de marcadores se ajusta al 1X2 final para que todo cuadre
        mat_i = align_matrix(mat[i], p)
        markets = {k: v[0] for k, v in goal_markets(mat_i[None]).items()}
        out = {
            "model": f"ensamble_{variant}",
            "p_home": float(p[0]), "p_draw": float(p[1]), "p_away": float(p[2]),
            "expected_goals_home": float(lh[i]), "expected_goals_away": float(la[i]),
            "most_likely_score": f"{int(markets['top_home'])}-{int(markets['top_away'])}",
            "most_likely_score_prob": float(markets["top_prob"]),
            "over_25": float(markets["over_25"]), "btts": float(markets["btts"]),
            "score_matrix": mat_i,
            "simulation": sim,
            "confidence": confidence(p, bundle.get("confianza_tramos")),
            "model_version": bundle.get("version"),
        }
        if "corners" in models and not np.isnan(row.get("home_avg10_corners_f", pd.Series([np.nan])).iloc[0]):
            ph, pa, tot = models["corners"].distributions(row)
            k = np.arange(tot.shape[1])
            out["corners"] = {"expected_home": float((ph[0] * np.arange(ph.shape[1])).sum()),
                              "expected_away": float((pa[0] * np.arange(pa.shape[1])).sum()),
                              "expected_total": float((tot[0] * k).sum()),
                              "over_95": float(tot[0, 10:].sum()), "over_105": float(tot[0, 11:].sum())}
        else:
            out["corners"] = None  # sin datos de córners para esta competición
        results.append(out)
    return results


def dixon_coles_for(engine, fixtures: pd.DataFrame, matches: pd.DataFrame | None = None) -> pd.DataFrame:
    """Ajusta Dixon-Coles con todos los partidos anteriores a cada fecha, por país.

    matches: la tabla de partidos ya cargada (la API la guarda en memoria).
    """
    from src.features.data import load_matches, played_mask
    from src.models.dixon_coles import DixonColes

    m = load_matches(engine) if matches is None else matches
    out = pd.DataFrame(np.nan, index=fixtures.index, columns=["dc_lambda_home", "dc_lambda_away", "dc_rho"])
    countries = m.drop_duplicates("competition_code").set_index("competition_code")["competition_country"]
    by_country: dict[str, pd.DataFrame] = {}
    for (code, d), fx in fixtures.groupby(["competition_code", "date"]):
        if code in ("UCL", "UEL") or code not in countries.index:
            continue
        country = countries[code]
        if country not in by_country:
            # Primero el país y después el resto de filtros: no copia la tabla entera
            c = m[m["competition_country"] == country]
            by_country[country] = c[played_mask(c) & ~c["competition_code"].isin(["UCL", "UEL"])]
        model = DixonColes().fit(by_country[country], pd.Timestamp(d))
        out.loc[fx.index] = model.predict(fx).to_numpy()
    return out


def match_features(engine, competition_code: str, home_team_id: int, away_team_id: int, match_date,
                   matches: pd.DataFrame | None = None, **kwargs) -> pd.DataFrame:
    """Variables del partido con las columnas de Dixon-Coles ya puestas."""
    from src.features.build import fixture_features

    feats = fixture_features(engine, competition_code, home_team_id, away_team_id, match_date,
                             matches=matches, **kwargs)
    return add_dc_columns(feats, dixon_coles_for(engine, feats, matches))


def predict_match(engine, competition_code: str, home_team_id: int, away_team_id: int, match_date,
                  bundle: dict | None = None, matches: pd.DataFrame | None = None, **kwargs) -> dict:
    """Todo el análisis de un partido futuro. kwargs pasa a fixture_features
    (hora, campo neutral, cuotas, alineaciones, bajas...)."""
    bundle = bundle or load_bundle()
    feats = match_features(engine, competition_code, home_team_id, away_team_id, match_date, matches, **kwargs)
    fill_unknown_next(feats, training_medians(bundle["models"]))
    return predict_fixtures(bundle, feats)[0]
