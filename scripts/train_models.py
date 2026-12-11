"""Entrena y evalúa todos los modelos de la Fase 3.

Uso (después de build_features.py):
    python scripts/train_models.py                 # evaluación completa + modelos finales
    python scripts/train_models.py --quick         # solo XGBoost y el ensamble (más rápido)
    python scripts/train_models.py --no-save       # evaluar sin guardar los modelos finales

Qué hace:
1. Calcula Dixon-Coles semana a semana para todos los partidos (se guarda
   en data/dixon_coles.csv.gz y solo se recalcula si falta).
2. Para cada temporada de prueba (2024/25, 2025/26 y lo que va de 2026/27)
   entrena con los años anteriores, calibra y pondera con el año previo a
   la prueba, y mide con la temporada de prueba.
3. Compara con las cuotas de las casas de apuestas.
4. Guarda resultados en reports/ y gráficos en docs/img/.
5. Guarda los modelos del último corte en models/ (los usa la app).
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.models.calibration import Calibrator  # noqa: E402
from src.models.corners import CornerModel, nb_loglik  # noqa: E402
from src.models.dataset import (DC_FILE, FEATURES_FILE, FIRST_TRAIN_DATE, TEST_YEARS, Fold,  # noqa: E402
                                feature_sets, load_table, market_probs)
from src.models.ensemble import combine, fit_weights  # noqa: E402
from src.models.goals import GoalModel  # noqa: E402
from src.models.metrics import calibration_table, confidence_bands, confidence_table, summarize  # noqa: E402
from src.models.outcome import OutcomeModel  # noqa: E402
from src.models.scores import align_matrix, goal_markets, outcome_probs, score_log_loss  # noqa: E402

REPORTS = ROOT / "reports"
IMG = ROOT / "docs" / "img"
MODELS = ROOT / "models"
VARIANTS = ["solo_estadisticas", "sin_cuotas", "con_cuotas"]
KINDS = ["logreg", "xgb", "catboost"]
CORNER_FEATURES_EXTRA = ["elo_diff", "elo_exp_home", "dc_lambda_home", "dc_lambda_away"]


def ensure_dixon_coles(dc_path: Path, db_url: str | None) -> None:
    if dc_path.exists():
        return
    from src import database as db
    from src.features.data import load_matches, played_mask
    from src.models.dixon_coles import rolling_dixon_coles
    print("Calculando Dixon-Coles semana a semana (unos 15 minutos)...")
    m = load_matches(db.get_engine(db_url))
    t = m[played_mask(m)]
    r = rolling_dixon_coles(m, t)
    r["match_id"] = t["match_id"].values
    r.to_csv(dc_path, index=False)


def model_version(features_path: Path) -> str:
    """Fecha de entrenamiento + commit + huella de la tabla de variables.
    Se guarda con cada análisis para saber con qué modelo se hizo."""
    import hashlib
    import subprocess
    try:
        commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True,
                                text=True, check=True).stdout.strip()
    except Exception:  # noqa: BLE001 - sin git (por ejemplo en Render)
        commit = "sin-git"
    h = hashlib.sha256()
    with open(features_path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return f"{time.strftime('%Y-%m-%d')}-{commit}-{h.hexdigest()[:8]}"


def corner_features(df: pd.DataFrame) -> list[str]:
    cols = [c for c in df.columns if "corner" in c and c not in ("home_corners", "away_corners")]
    cols += [c for c in df.columns if ("sot" in c or "shots" in c) and c not in ("home_shots", "away_shots")]
    cols += [c for c in CORNER_FEATURES_EXTRA + ["league_goals", "home_att_adj10", "away_att_adj10",
                                                 "diff_mkt_rating", "home_mkt_rating", "away_mkt_rating"]
             if c in df.columns]
    return list(dict.fromkeys(cols))


def run_fold(df: pd.DataFrame, fold: Fold, sets: dict, kinds: list[str], variants: list[str],
             first_train: pd.Timestamp, log) -> dict:
    train, valid, test = fold.split(df, first_train)
    log(f"\n== Prueba {fold.name}: entrenamiento {len(train):,} · validación {len(valid):,} · prueba {len(test):,}")
    yv, yt = valid["y"].to_numpy(), test["y"].to_numpy()
    out = {"fold": fold.name, "test_index": test.index.to_numpy(), "probs": {}, "summary": [],
           "weights": {}, "calibration": {}, "models": {}}

    # Goles: XGBoost de Poisson + rho de Dixon-Coles
    t0 = time.time()
    gm = GoalModel(sets["sin_cuotas"]).fit(train).fit_rho(valid)
    mat_v, mat_t = gm.score_matrix(valid), gm.score_matrix(test)
    goal_v, goal_t = outcome_probs(mat_v), outcome_probs(mat_t)
    out["models"]["goals"] = gm
    out["goal_matrix_test"] = mat_t
    out["goal_scores"] = {
        "score_log_loss_goals_model": score_log_loss(mat_t, test["home_goals"], test["away_goals"]),
        "rho": gm.rho,
    }
    dc_cols = ["dc_p_home", "dc_p_draw", "dc_p_away"]
    dc_v, dc_t = valid[dc_cols].to_numpy(float), test[dc_cols].to_numpy(float)
    has_dc = ~np.isnan(dc_t).any(axis=1)
    if has_dc.any():
        from src.models.scores import score_matrix
        dmat = score_matrix(test.loc[has_dc, "dc_lambda_home"], test.loc[has_dc, "dc_lambda_away"],
                            test.loc[has_dc, "dc_rho"] if "dc_rho" in test else 0.0)
        out["goal_scores"]["score_log_loss_dixon_coles"] = score_log_loss(
            dmat, test.loc[has_dc, "home_goals"], test.loc[has_dc, "away_goals"])
        out["goal_scores"]["score_log_loss_goals_model_same"] = score_log_loss(
            mat_t[has_dc], test.loc[has_dc, "home_goals"], test.loc[has_dc, "away_goals"])
    log(f"  goles: rho={gm.rho:.3f} ({time.time() - t0:.0f} s)")
    out["probs"]["goles"] = goal_t
    out["probs"]["dixon_coles"] = dc_t

    for variant in variants:
        members_v, members_t, names = [], [], []
        for kind in kinds:
            t0 = time.time()
            model = OutcomeModel(kind, sets[variant]).fit(train)
            pv, pt = model.predict_proba(valid), model.predict_proba(test)
            out["probs"][f"{kind}_{variant}"] = pt
            out["models"][f"{kind}_{variant}"] = model
            members_v.append(pv)
            members_t.append(pt)
            names.append(kind)
            log(f"  {variant:18s} {kind:8s} log-loss {summarize(pt, yt)['log_loss']:.4f} "
                f"árboles={model.n_trees} ({time.time() - t0:.0f} s)")
        members_v += [goal_v, dc_v]
        members_t += [goal_t, dc_t]
        names += ["goles", "dixon_coles"]
        # Elegir la calibración sin trampa: pesos con la 1.ª mitad de la
        # validación, calibradores con la 1.ª mitad, medir en la 2.ª mitad.
        # Si los pesos se ajustaran con toda la validación, la 2.ª mitad ya
        # estaría "vista" y la calibración parecería innecesaria.
        half = len(yv) // 2
        first = [m[:half] for m in members_v]
        second = [m[half:] for m in members_v]
        w_half = fit_weights(first, yv[:half])
        cal = Calibrator()
        chosen = cal.select(combine(first, w_half), yv[:half], combine(second, w_half), yv[half:])
        # Modelo final: pesos y calibración con toda la validación
        w = fit_weights(members_v, yv)
        ens_v, ens_t = combine(members_v, w), combine(members_t, w)
        cal.fit(ens_v, yv, chosen=chosen)
        final_t = cal.transform(ens_t)
        out["probs"][f"ensamble_{variant}_sin_calibrar"] = ens_t
        out["probs"][f"ensamble_{variant}"] = final_t
        out["weights"][variant] = dict(zip(names, map(float, w)))
        out["calibration"][variant] = {"method": cal.chosen, "temperature": cal.temperature,
                                       "vector_a": cal.vec_a.tolist(), "vector_b": cal.vec_b.tolist(),
                                       "scores": getattr(cal, "scores", {})}
        out["models"][f"ensemble_{variant}"] = {"names": names, "weights": w, "calibrator": cal}
        log(f"  {variant:18s} ENSAMBLE log-loss {summarize(final_t, yt)['log_loss']:.4f} "
            f"pesos={ {k: round(v, 2) for k, v in out['weights'][variant].items()} } calibración={cal.chosen}")

    # Coherencia: la tabla de marcadores ajustada al 1X2 final, ¿predice mejor?
    main = "sin_cuotas" if "sin_cuotas" in variants else variants[0]
    aligned = align_matrix(mat_t, out["probs"][f"ensamble_{main}"])
    out["goal_matrix_test_aligned"] = aligned
    out["goal_scores"]["score_log_loss_aligned"] = score_log_loss(aligned, test["home_goals"], test["away_goals"])
    log(f"  marcadores: log-loss {out['goal_scores']['score_log_loss_goals_model']:.4f} → "
        f"{out['goal_scores']['score_log_loss_aligned']:.4f} ajustando al 1X2 del ensamble")

    # Córners (solo ligas con córners)
    t0 = time.time()
    cf = corner_features(df)
    ctr = train[train["home_corners"].notna()]
    cva, cte = valid[valid["home_corners"].notna()], test[test["home_corners"].notna()]
    if len(ctr) and len(cte):
        cm = CornerModel(cf).fit(ctr).fit_dispersion(cva)
        mh, ma = cm.expected(cte)
        yh, ya = cte["home_corners"].to_numpy(), cte["away_corners"].to_numpy()
        out["models"]["corners"] = cm
        _, _, tot = cm.distributions(cte)
        total = yh + ya
        over95 = tot[:, 10:].sum(axis=1)
        avg_total = ctr["home_corners"].add(ctr["away_corners"]).mean()
        out["corners"] = {
            "n": int(len(cte)), "alpha_home": cm.alpha["home"], "alpha_away": cm.alpha["away"],
            "loglik_nb": (nb_loglik(yh, mh, cm.alpha["home"]) + nb_loglik(ya, ma, cm.alpha["away"])) / 2,
            "loglik_poisson": (nb_loglik(yh, mh, 0) + nb_loglik(ya, ma, 0)) / 2,
            "mae_total": float(np.mean(np.abs(mh + ma - total))),
            "mae_total_baseline": float(np.mean(np.abs(avg_total - total))),
            "brier_over95": float(np.mean((over95 - (total > 9.5)) ** 2)),
            "brier_over95_baseline": float(np.mean(((total > 9.5).mean() - (total > 9.5)) ** 2)),
        }
        log(f"  córners: alpha={cm.alpha['home']:.3f}/{cm.alpha['away']:.3f} "
            f"MAE total {out['corners']['mae_total']:.2f} vs {out['corners']['mae_total_baseline']:.2f} "
            f"({time.time() - t0:.0f} s)")
    return out


def plot_calibration(p: np.ndarray, y: np.ndarray, path: Path, title: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    t = calibration_table(p, y, bins=10)
    fig, ax = plt.subplots(figsize=(5.2, 5))
    ax.plot([0, 1], [0, 1], color="#999999", lw=1, ls="--", label="calibración perfecta")
    colors = {"H": "#1f6feb", "D": "#8b949e", "A": "#d1495b"}
    names = {"H": "gana local", "D": "empate", "A": "gana visitante"}
    for k in ("H", "D", "A"):
        s = t[(t["outcome"] == k) & (t["n"] >= 30)]
        ax.plot(s["predicted"], s["observed"], "o-", color=colors[k], label=names[k], ms=4)
    ax.set_xlabel("probabilidad que dio el modelo")
    ax.set_ylabel("frecuencia real")
    ax.set_title(title, fontsize=11)
    ax.set_xlim(0, 0.9)
    ax.set_ylim(0, 0.9)
    ax.grid(alpha=0.3)
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_importance(imp: pd.Series, path: Path, n: int = 20) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    s = imp.head(n)[::-1]
    fig, ax = plt.subplots(figsize=(6.5, 6))
    ax.barh(s.index, s.values * 100, color="#1f6feb")
    ax.set_xlabel("% de la ganancia total de los árboles")
    ax.set_title("Variables más usadas por XGBoost (sin cuotas)", fontsize=11)
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Entrena y evalúa los modelos")
    p.add_argument("--features", type=Path, default=FEATURES_FILE)
    p.add_argument("--dc", type=Path, default=DC_FILE)
    p.add_argument("--db", help="URL de la base (solo para calcular Dixon-Coles si falta)")
    p.add_argument("--first-train", default=str(FIRST_TRAIN_DATE.date()),
                   help="primera fecha de entrenamiento (AAAA-MM-DD)")
    p.add_argument("--quick", action="store_true", help="solo XGBoost")
    p.add_argument("--variants", nargs="+", default=VARIANTS, choices=VARIANTS)
    p.add_argument("--tag", default="", help="sufijo para los archivos de resultados")
    p.add_argument("--no-save", action="store_true")
    args = p.parse_args(argv)

    REPORTS.mkdir(exist_ok=True)
    IMG.mkdir(parents=True, exist_ok=True)
    tag = f"_{args.tag}" if args.tag else ""
    log_lines: list[str] = []

    def log(msg: str) -> None:
        print(msg, flush=True)
        log_lines.append(msg)

    ensure_dixon_coles(args.dc, args.db)
    df = load_table(args.features, args.dc)
    sets = feature_sets(df)
    kinds = ["xgb"] if args.quick else KINDS
    log(f"{len(df):,} partidos · variables: " + ", ".join(f"{k}={len(v)}" for k, v in sets.items()))

    folds = [run_fold(df, Fold(y), sets, kinds, args.variants, pd.Timestamp(args.first_train), log)
             for y in TEST_YEARS]

    # Resultados de todos los cortes juntos
    idx = np.concatenate([f["test_index"] for f in folds])
    test = df.loc[idx]
    y = test["y"].to_numpy()
    names = folds[0]["probs"].keys()
    probs = {k: np.concatenate([f["probs"][k] for f in folds]) for k in names}
    mk_pre, mk_close = market_probs(test), market_probs(test, closing=True)
    has_mk = ~np.isnan(mk_pre).any(axis=1)
    has_close = ~np.isnan(mk_close).any(axis=1)
    has_dc = ~np.isnan(probs["dixon_coles"]).any(axis=1)

    rows = []
    freq = np.tile(np.bincount(df.loc[df["date"] < Fold(TEST_YEARS[0]).test_start, "y"], minlength=3)
                   / (df["date"] < Fold(TEST_YEARS[0]).test_start).sum(), (len(y), 1))
    candidates = {"frecuencias_historicas": freq, **probs,
                  "mercado_apertura": mk_pre, "mercado_cierre": mk_close}
    for name, pr in candidates.items():
        for subset, mask in (("todos", np.ones(len(y), bool)), ("con_cuotas", has_mk & has_close),
                             ("con_dixon_coles", has_dc & has_mk & has_close)):
            ok = mask & ~np.isnan(pr).any(axis=1)
            if ok.sum() < len(y) * 0.5 and subset == "todos":
                continue
            if ok.sum() == 0:
                continue
            rows.append({"modelo": name, "partidos": subset, **summarize(pr[ok], y[ok])})
    summary = pd.DataFrame(rows)
    summary.to_csv(REPORTS / f"resultados_1x2{tag}.csv", index=False)
    log("\nResumen (prueba 2024/25 a 2026/27, partidos con cuotas):")
    log(summary[summary["partidos"] == "con_cuotas"].sort_values("log_loss").to_string(index=False))

    per_fold = []
    for f in folds:
        yt = df.loc[f["test_index"], "y"].to_numpy()
        for k, pr in f["probs"].items():
            ok = ~np.isnan(pr).any(axis=1)
            per_fold.append({"prueba": f["fold"], "modelo": k, **summarize(pr[ok], yt[ok])})
        mk = market_probs(df.loc[f["test_index"]])
        ok = ~np.isnan(mk).any(axis=1)
        per_fold.append({"prueba": f["fold"], "modelo": "mercado_apertura", **summarize(mk[ok], yt[ok])})
    pd.DataFrame(per_fold).to_csv(REPORTS / f"resultados_por_temporada{tag}.csv", index=False)

    main_key = "ensamble_sin_cuotas" if "ensamble_sin_cuotas" in probs else f"ensamble_{args.variants[0]}"
    extra = {
        "pesos": {f["fold"]: f["weights"] for f in folds},
        "calibracion": {f["fold"]: f["calibration"] for f in folds},
        "goles": {f["fold"]: f["goal_scores"] for f in folds},
        "corners": {f["fold"]: f.get("corners") for f in folds},
    }
    (REPORTS / f"detalles{tag}.json").write_text(json.dumps(extra, indent=2, ensure_ascii=False, default=float))

    # Predicciones fuera de muestra (una fila por partido de prueba), para
    # poder revisar o recalcular cualquier métrica sin reentrenar
    pred_cols = {}
    for k in [main_key, "ensamble_con_cuotas", f"{main_key}_sin_calibrar"]:
        if k in probs:
            for j, o in enumerate(("local", "empate", "visitante")):
                pred_cols[f"{k}_{o}"] = probs[k][:, j]
    for j, o in enumerate(("local", "empate", "visitante")):
        pred_cols[f"mercado_apertura_{o}"] = mk_pre[:, j]
    preds = pd.DataFrame({"match_id": test["match_id"].to_numpy(), "fecha": test["date"].dt.date.to_numpy(),
                          "competicion": test["competition_code"].to_numpy(), "resultado": test["result"].to_numpy(),
                          **pred_cols})
    preds.to_csv(REPORTS / f"predicciones_prueba{tag}.csv.gz", index=False)
    bands = confidence_bands(probs[main_key], y)
    (REPORTS / f"confianza_tramos{tag}.json").write_text(json.dumps(bands, indent=2))
    log("\nConfianza (favorito del ensamble): " + "; ".join(
        f"{b['desde']:.0%}-{b['hasta']:.0%}: acierto {b['acierto']:.1%} en {b['partidos']:,}" for b in bands))

    if not args.tag:
        # Por liga, confianza, calibración, mercados de goles e importancia
        by_league = []
        for code, g in test.groupby("competition_code"):
            ii = test.index.get_indexer(g.index)
            ok = has_mk[ii] & has_close[ii]
            if ok.sum() < 100:
                continue
            yy = y[ii][ok]
            by_league.append({"liga": code, "partidos": int(ok.sum()),
                              "log_loss_modelo": summarize(probs[main_key][ii][ok], yy)["log_loss"],
                              "log_loss_mercado": summarize(mk_pre[ii][ok], yy)["log_loss"],
                              "acierto_modelo": summarize(probs[main_key][ii][ok], yy)["accuracy"],
                              "acierto_mercado": summarize(mk_pre[ii][ok], yy)["accuracy"]})
        pd.DataFrame(by_league).sort_values("liga").to_csv(REPORTS / "resultados_por_liga.csv", index=False)
        conf = []
        for k in [main_key, "ensamble_con_cuotas", "mercado_apertura"]:
            pr = candidates.get(k)
            if pr is None:
                continue
            ok = has_mk & ~np.isnan(pr).any(axis=1)
            conf.append(confidence_table(pr[ok], y[ok]).assign(modelo=k))
        pd.concat(conf).to_csv(REPORTS / "acierto_por_confianza.csv", index=False)
        for k, title in ((main_key, "Ensamble sin cuotas del partido"), ("mercado_apertura", "Casas de apuestas")):
            pr = candidates[k]
            ok = has_mk & ~np.isnan(pr).any(axis=1)
            plot_calibration(pr[ok], y[ok], IMG / f"calibracion_{k}.png", f"{title} · 2024-2026")
        raw = probs.get("xgb_sin_cuotas")
        if raw is not None:
            ok = has_mk
            plot_calibration(raw[ok], y[ok], IMG / "calibracion_xgb_sin_cuotas.png", "XGBoost sin calibrar · 2024-2026")
        imp = folds[-1]["models"].get("xgb_sin_cuotas")
        if imp is not None:
            s = imp.importance()
            s.to_csv(REPORTS / "importancia_variables.csv", header=["ganancia"])
            plot_importance(s, IMG / "importancia_variables.png")
        # Goles: más de 2,5 y ambos marcan, del modelo de goles
        mat = np.concatenate([f["goal_matrix_test"] for f in folds])
        gmk = goal_markets(mat)
        tg = test["total_goals"].to_numpy()
        btts = ((test["home_goals"] > 0) & (test["away_goals"] > 0)).to_numpy()
        amk = goal_markets(np.concatenate([f["goal_matrix_test_aligned"] for f in folds]))
        goals_rep = {
            "aligned_over25_brier": float(np.mean((amk["over_25"] - (tg > 2.5)) ** 2)),
            "aligned_btts_brier": float(np.mean((amk["btts"] - btts) ** 2)),
            "aligned_exact_score_hit": float(np.mean((amk["top_home"] == test["home_goals"].to_numpy())
                                                     & (amk["top_away"] == test["away_goals"].to_numpy()))),
            "over25_brier": float(np.mean((gmk["over_25"] - (tg > 2.5)) ** 2)),
            "over25_brier_base": float(np.mean(((tg > 2.5).mean() - (tg > 2.5)) ** 2)),
            "over25_accuracy": float(np.mean((gmk["over_25"] > 0.5) == (tg > 2.5))),
            "btts_brier": float(np.mean((gmk["btts"] - btts) ** 2)),
            "btts_brier_base": float(np.mean((btts.mean() - btts) ** 2)),
            "exact_score_hit": float(np.mean((gmk["top_home"] == test["home_goals"].to_numpy())
                                             & (gmk["top_away"] == test["away_goals"].to_numpy()))),
            "exp_total_mae": float(np.mean(np.abs((mat * (np.arange(mat.shape[1])[:, None]
                                                         + np.arange(mat.shape[1])[None, :])).sum((1, 2)) - tg))),
        }
        (REPORTS / "mercados_goles.json").write_text(json.dumps(goals_rep, indent=2))
        log("\nGoles: " + json.dumps({k: round(v, 4) for k, v in goals_rep.items()}))

    (REPORTS / f"entrenamiento{tag}.log").write_text("\n".join(log_lines), encoding="utf-8")

    if not args.no_save and not args.tag:
        MODELS.mkdir(exist_ok=True)
        last = folds[-1]
        bundle = {"models": last["models"], "feature_sets": sets, "version": model_version(args.features),
                   "confianza_tramos": bands, "trained_until": str(Fold(TEST_YEARS[-1]).valid_start.date()),
                  "calibrated_until": str(Fold(TEST_YEARS[-1]).test_start.date()), "corner_features": corner_features(df)}
        with open(MODELS / "modelos.pkl", "wb") as fh:
            pickle.dump(bundle, fh)
        log(f"Modelos guardados en {MODELS / 'modelos.pkl'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
