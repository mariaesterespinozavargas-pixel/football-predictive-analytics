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
from src.models.scores import goal_markets, outcome_probs, score_matrix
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
    top2 = np.sort(p)[-2:]
    margin = top2[1] - top2[0]
    sim["confidence"] = "alta" if margin >= 0.25 else "media" if margin >= 0.10 else "baja"
    return sim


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
    markets = goal_markets(mat)
    has_odds = feats.get("market_known", pd.Series(0, index=feats.index)).fillna(0).to_numpy() == 1

    results = []
    for i in range(len(feats)):
        variant = "con_cuotas" if has_odds[i] and "ensemble_con_cuotas" in models else "sin_cuotas"
        ens = models[f"ensemble_{variant}"]
        row = feats.iloc[[i]]
        members = []
        for name in ens["names"]:
            if name == "goles":
                members.append(goal_p[[i]])
            elif name == "dixon_coles":
                members.append(dc_p[[i]])
            else:
                members.append(models[f"{name}_{variant}"].predict_proba(row))
        p = ens["calibrator"].transform(combine(members, ens["weights"]))[0]
        sim = align_simulation(simulate_match(float(lh[i]), float(la[i]), gm.rho, n_sims=n_sims), p)
        out = {
            "model": f"ensamble_{variant}",
            "p_home": float(p[0]), "p_draw": float(p[1]), "p_away": float(p[2]),
            "expected_goals_home": float(lh[i]), "expected_goals_away": float(la[i]),
            "most_likely_score": f"{int(markets['top_home'][i])}-{int(markets['top_away'][i])}",
            "most_likely_score_prob": float(markets["top_prob"][i]),
            "over_25": float(markets["over_25"][i]), "btts": float(markets["btts"][i]),
            "score_matrix": mat[i],
            "simulation": sim,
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


def dixon_coles_for(engine, fixtures: pd.DataFrame) -> pd.DataFrame:
    """Ajusta Dixon-Coles con todos los partidos anteriores a cada fecha, por país."""
    from src.features.data import load_matches, played_mask
    from src.models.dixon_coles import DixonColes

    m = load_matches(engine)
    played = m[played_mask(m) & ~m["competition_code"].isin(["UCL", "UEL"])]
    out = pd.DataFrame(np.nan, index=fixtures.index, columns=["dc_lambda_home", "dc_lambda_away", "dc_rho"])
    countries = m.drop_duplicates("competition_code").set_index("competition_code")["competition_country"]
    for (code, d), fx in fixtures.groupby(["competition_code", "date"]):
        if code in ("UCL", "UEL") or code not in countries.index:
            continue
        country = countries[code]
        model = DixonColes().fit(played[played["competition_country"] == country], pd.Timestamp(d))
        out.loc[fx.index] = model.predict(fx).to_numpy()
    return out


def predict_match(engine, competition_code: str, home_team_id: int, away_team_id: int, match_date,
                  bundle: dict | None = None, **kwargs) -> dict:
    """Todo el análisis de un partido futuro. kwargs pasa a fixture_features
    (hora, campo neutral, cuotas, alineaciones, bajas...)."""
    from src.features.build import fixture_features

    bundle = bundle or load_bundle()
    feats = fixture_features(engine, competition_code, home_team_id, away_team_id, match_date, **kwargs)
    feats = add_dc_columns(feats, dixon_coles_for(engine, feats))
    return predict_fixtures(bundle, feats)[0]
