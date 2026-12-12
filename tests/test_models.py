import numpy as np
import pandas as pd
import pytest

from src.models import metrics
from src.models.calibration import Calibrator
from src.models.corners import nb_loglik, nb_pmf
from src.models.dataset import Fold
from src.models.dixon_coles import DixonColes, rolling_dixon_coles
from src.models.ensemble import combine, fit_weights
from src.models.scorers import scorer_probabilities
from src.models.scores import goal_markets, outcome_probs, score_matrix, tau
from src.models.simulate import simulate_match


# --- Métricas -------------------------------------------------------------

def test_metrics_known_values():
    p = np.array([[0.5, 0.3, 0.2], [0.2, 0.3, 0.5]])
    y = np.array([0, 1])
    assert metrics.log_loss(p, y) == pytest.approx(-(np.log(0.5) + np.log(0.3)) / 2)
    assert metrics.brier(p, y) == pytest.approx(((0.25 + 0.09 + 0.04) + (0.04 + 0.49 + 0.25)) / 2)
    assert metrics.accuracy(p, y) == 0.5
    # RPS de una predicción perfecta = 0
    assert metrics.rps(np.eye(3), np.arange(3)) == pytest.approx(0, abs=1e-9)


def test_rps_prefers_draw_over_opposite_result():
    y = np.array([0])
    near = np.array([[0.1, 0.8, 0.1]])
    far = np.array([[0.1, 0.1, 0.8]])
    assert metrics.rps(near, y) < metrics.rps(far, y)


# --- Calibración ----------------------------------------------------------

def test_temperature_fixes_overconfident_model():
    rng = np.random.default_rng(0)
    true = rng.dirichlet([4, 3, 3], size=6000)
    y = np.array([rng.choice(3, p=p) for p in true])
    # Modelo exagerado: eleva las probabilidades al cuadrado
    over = true ** 2.5 / (true ** 2.5).sum(axis=1, keepdims=True)
    cal = Calibrator("temperature").fit(over, y)
    assert cal.temperature > 1.5
    assert metrics.log_loss(cal.transform(over), y) < metrics.log_loss(over, y)


def test_auto_calibration_keeps_good_probabilities():
    rng = np.random.default_rng(1)
    true = rng.dirichlet([4, 3, 3], size=4000)
    y = np.array([rng.choice(3, p=p) for p in true])
    cal = Calibrator().fit(true, y)
    out = cal.transform(true)
    assert np.allclose(out.sum(axis=1), 1)
    assert metrics.log_loss(out, y) <= metrics.log_loss(true, y) + 0.01


# --- Marcadores y Dixon-Coles ---------------------------------------------

def test_score_matrix_sums_to_one_and_tau_moves_low_scores():
    m0 = score_matrix([1.4], [1.1], 0.0)
    m1 = score_matrix([1.4], [1.1], -0.1)
    assert m0.sum() == pytest.approx(1)
    assert m1.sum() == pytest.approx(1)
    assert m1[0, 0, 0] > m0[0, 0, 0]  # rho negativo => más 0-0
    assert m1[0, 1, 1] > m0[0, 1, 1]
    assert tau(2, 3, 1.4, 1.1, -0.1) == 1


def test_outcome_probs_and_markets():
    mat = score_matrix([2.5, 0.6], [0.6, 2.5], 0.0)
    p = outcome_probs(mat)
    assert np.allclose(p.sum(axis=1), 1)
    assert p[0, 0] > 0.6 and p[1, 2] > 0.6
    assert p[0, 0] == pytest.approx(p[1, 2])
    gm = goal_markets(mat)
    assert gm["over_25"][0] == pytest.approx(gm["over_25"][1])
    assert gm["top_home"][0] == 2 and gm["top_away"][0] == 0


def _dc_league(seed=0, weeks=60):
    """Liga con fuerzas conocidas: el equipo 1 es el mejor y el 6 el peor."""
    rng = np.random.default_rng(seed)
    att = np.array([0.4, 0.2, 0.0, 0.0, -0.2, -0.4])
    dfn = np.array([0.3, 0.1, 0.0, 0.0, -0.1, -0.3])
    rows, mid = [], 1
    d0 = pd.Timestamp("2022-08-01")
    for w in range(weeks):
        order = rng.permutation(6)
        for k in range(3):
            h, a = order[2 * k], order[2 * k + 1]
            lh = np.exp(0.1 + 0.25 + att[h] - dfn[a])
            la = np.exp(0.1 + att[a] - dfn[h])
            rows.append({"match_id": mid, "date": d0 + pd.Timedelta(days=7 * w), "competition_code": "E0",
                         "competition_country": "England", "home_team_id": h + 1, "away_team_id": a + 1,
                         "home_goals": rng.poisson(lh), "away_goals": rng.poisson(la), "neutral": 0})
            mid += 1
    return pd.DataFrame(rows)


def test_dixon_coles_recovers_team_order():
    m = _dc_league()
    model = DixonColes(xi=0.0).fit(m, m["date"].max() + pd.Timedelta(days=1))
    att = model.att[[model.team_idx[t] for t in range(1, 7)]]
    assert att[0] > att[5]
    assert model.home[0] > 0
    fx = pd.DataFrame({"home_team_id": [1, 6], "away_team_id": [6, 1], "competition_code": ["E0", "E0"],
                       "neutral": [0, 0]})
    pred = model.predict(fx)
    assert pred.loc[0, "dc_lambda_home"] > pred.loc[1, "dc_lambda_home"]


def test_dixon_coles_rolling_never_uses_the_future():
    m = _dc_league(weeks=30)
    targets = m[m["date"] >= m["date"].iloc[-30]]
    before = rolling_dixon_coles(m, targets, processes=1)
    changed = m.copy()
    changed.loc[targets.index, ["home_goals", "away_goals"]] = [[9, 0]] * len(targets)
    after = rolling_dixon_coles(changed, targets, processes=1)
    # Los partidos de la primera semana de targets no pueden ver ningún cambio de su propia semana
    first_week = targets["date"] < targets["date"].min() + pd.Timedelta(days=7)
    pd.testing.assert_frame_equal(before[first_week], after[first_week])


# --- Ensamble -------------------------------------------------------------

def test_ensemble_prefers_better_model_and_handles_missing():
    rng = np.random.default_rng(2)
    true = rng.dirichlet([4, 3, 3], size=3000)
    y = np.array([rng.choice(3, p=p) for p in true])
    noisy = rng.dirichlet(np.ones(3), size=3000)
    w = fit_weights([true, noisy], y)
    assert w[0] > 0.8
    missing = noisy.copy()
    missing[:10] = np.nan
    out = combine([true, missing], w)
    assert np.allclose(out[:10], true[:10])
    assert np.allclose(out.sum(axis=1), 1)


# --- Córners, simulación y goleadores -------------------------------------

def test_negative_binomial_recovers_dispersion():
    rng = np.random.default_rng(3)
    mu, alpha = 5.0, 0.08
    n = 1 / alpha
    y = rng.negative_binomial(n, n / (n + mu), size=20000)
    assert nb_pmf(np.arange(60), mu, alpha).sum() == pytest.approx(1, abs=1e-6)
    ll = {a: nb_loglik(y, np.full(len(y), mu), a) for a in (0.0, 0.08, 0.3)}
    assert ll[0.08] > ll[0.0] and ll[0.08] > ll[0.3]


def test_simulation_matches_exact_probabilities():
    sim = simulate_match(1.6, 1.0, rho=-0.05, sigma=0.0, n_sims=20000)
    exact = outcome_probs(score_matrix([1.6], [1.0], -0.05))[0]
    assert sim["p_home"] == pytest.approx(exact[0], abs=0.015)
    assert sim["p_draw"] == pytest.approx(exact[1], abs=0.015)
    assert sim["upset_prob"] == pytest.approx(sim["p_away"])
    assert sim["confidence"] in {"alta", "media", "baja"}


def test_model_uncertainty_widens_ranges():
    narrow = simulate_match(1.5, 1.2, sigma=0.0)
    wide = simulate_match(1.5, 1.2, sigma=0.3)
    width = lambda s: s["p90_high"][0] - s["p90_low"][0]  # noqa: E731
    assert width(wide) > width(narrow)


def test_scorers_rank_strikers_first_and_shrink_small_samples():
    stats = pd.DataFrame({
        "player_id": range(1, 13),
        "name": [f"J{i}" for i in range(1, 13)],
        "position": ["FW", "FW", "MF", "MF", "MF", "DF", "DF", "DF", "DF", "GK", "MF", "FW"],
        "minutes": [2500, 2400, 2600, 2500, 2000, 2700, 2700, 2600, 2500, 2800, 1500, 90],
        "goals": [18, 9, 5, 3, 2, 1, 1, 0, 0, 0, 1, 2],
    })
    r = scorer_probabilities(stats, team_expected_goals=1.8, top=None)
    assert r.iloc[0]["name"] == "J1"
    assert (r["p_score"] < 1).all() and (r["p_score"] >= 0).all()
    assert r["exp_goals"].sum() == pytest.approx(1.8)
    # El suplente con 2 goles en 90 minutos no entra al once habitual
    assert "J12" not in set(r["name"])
    assert r.loc[r["name"] == "J10", "p_score"].iloc[0] == pytest.approx(0, abs=1e-9)


def test_fold_blocks_are_in_order():
    dates = pd.date_range("2021-07-01", "2026-12-01", freq="7D")
    df = pd.DataFrame({"date": dates})
    tr, va, te = Fold(2024).split(df)
    assert tr["date"].max() < va["date"].min()
    assert va["date"].max() < te["date"].min()
    assert te["date"].max() < pd.Timestamp("2025-07-01")


# --- Mejoras de calibración y coherencia (guía de diciembre) ---------------

def test_vector_scaling_fixes_overconfident_draw():
    rng = np.random.default_rng(3)
    true = rng.dirichlet([4, 3, 3], size=6000)
    y = np.array([rng.choice(3, p=p) for p in true])
    bad = true.copy()
    bad[:, 1] *= 0.6  # el modelo subestima siempre el empate
    bad /= bad.sum(axis=1, keepdims=True)
    cal = Calibrator("vector").fit(bad, y)
    assert cal.chosen == "vector"
    assert cal.vec_b[1] > 0.2  # sube el empate
    assert metrics.log_loss(cal.transform(bad), y) < metrics.log_loss(bad, y) - 0.005


def test_select_prefers_simplest_on_tie():
    rng = np.random.default_rng(4)
    true = rng.dirichlet([4, 3, 3], size=3000)
    y = np.array([rng.choice(3, p=p) for p in true])
    cal = Calibrator()
    best = cal.select(true[:1500], y[:1500], true[1500:], y[1500:])
    assert best in ("none", "temperature")
    assert set(cal.scores) == set(Calibrator.METHODS)


def test_top_label_ece_and_confidence_bands():
    p = np.array([[0.7, 0.2, 0.1]] * 10 + [[0.4, 0.35, 0.25]] * 10)
    y = np.array([0] * 7 + [1] * 3 + [0] * 4 + [2] * 6)
    assert metrics.top_label_ece(p, y) == pytest.approx(0.0)
    bands = metrics.confidence_bands(p, y)
    assert [b["partidos"] for b in bands] == [10, 10]
    assert bands[0]["acierto"] == pytest.approx(0.4) and bands[1]["acierto"] == pytest.approx(0.7)
    assert "ece_favorito" in metrics.summarize(p, y)


def test_align_matrix_matches_ensemble_and_keeps_shape():
    from src.models.scores import align_matrix
    m = score_matrix([1.6, 0.9], [1.0, 1.3], -0.05)
    p = np.array([[0.5, 0.3, 0.2], [0.25, 0.3, 0.45]])
    a = align_matrix(m, p)
    assert np.allclose(outcome_probs(a), p)
    # Dentro de los empates se conserva la proporción 0-0 / 1-1
    assert a[0, 0, 0] / a[0, 1, 1] == pytest.approx(m[0, 0, 0] / m[0, 1, 1])
    assert align_matrix(m[0], p[0]).shape == m[0].shape


def test_confidence_levels_and_history():
    from src.models.predict import confidence
    bands = [{"desde": 0.0, "hasta": 0.45, "partidos": 100, "acierto": 0.41},
             {"desde": 0.45, "hasta": 0.60, "partidos": 200, "acierto": 0.52},
             {"desde": 0.60, "hasta": 1.0, "partidos": 50, "acierto": 0.70}]
    assert confidence(np.array([0.40, 0.32, 0.28]))["nivel"] == "baja"
    c = confidence(np.array([0.50, 0.30, 0.20]), bands)
    assert c["nivel"] == "media" and c["acierto_historico"] == 0.52
    c = confidence(np.array([0.80, 0.15, 0.05]), bands)
    assert c["nivel"] == "alta" and c["partidos_historicos"] == 50


def test_goleadores_con_xg_vacio_de_fbref():
    # FBref no trae xG: la columna llega con None (tipo object) desde la base
    stats = pd.DataFrame({"player_id": [1, 2, 3], "name": ["A", "B", "C"], "position": ["FW", "MF", "DF"],
                          "minutes": [900, 800, 900], "goals": [6, 2, 0], "xg": [None, None, None]})
    r = scorer_probabilities(stats, 1.8, top=None)
    assert r["exp_goals"].sum() == pytest.approx(1.8)
    assert r.iloc[0]["name"] == "A" and 0 < r.iloc[0]["p_score"] < 1
