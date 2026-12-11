import numpy as np
import pandas as pd
import pytest

from src.features import lineup as lu
from src.features.build import build_features, feature_columns
from src.features.data import prepare_matches
from src.features.elo import compute_internal_elo, expected_score, goal_multiplier
from src.features.schedule import kickoff_local
from tests.feature_data import _row, synthetic_league


@pytest.fixture(scope="module")
def league():
    return synthetic_league()


@pytest.fixture(scope="module")
def feats(league):
    return build_features(league, league[league.status == "played"])


# --- Prueba anti fuga de datos -------------------------------------------

def test_no_future_results_used(league, feats):
    """Si se borran los resultados desde una fecha, las variables de esa fecha no cambian."""
    cut = league["date"].sort_values().unique()[5]
    hidden = league.copy()
    future = hidden["date"] >= cut
    hidden.loc[future, ["home_goals", "away_goals", "home_shots", "away_shots",
                        "home_corners", "away_corners"]] = np.nan
    hidden.loc[future, "status"] = "scheduled"
    target = league[league["date"] == cut]
    again = build_features(hidden, target)
    cols = feature_columns(feats)
    pd.testing.assert_frame_equal(
        feats.loc[target.index, cols].reset_index(drop=True),
        again[cols].reset_index(drop=True),
        check_dtype=False,
    )


def test_own_result_does_not_change_own_features(league, feats):
    changed = league.copy()
    i = changed.index[20]
    changed.loc[i, ["home_goals", "away_goals"]] = [9, 0]
    again = build_features(changed, changed.loc[[i]])
    cols = feature_columns(feats)
    pd.testing.assert_series_equal(feats.loc[i, cols], again.iloc[0][cols], check_names=False,
                                   check_dtype=False)


# --- Valores conocidos ----------------------------------------------------

def _mini():
    d = pd.Timestamp("2024-08-03")
    rows = [
        _row(1, "E0", "England", d, 1, 2, 2, 0),
        _row(2, "E0", "England", d + pd.Timedelta(days=7), 3, 1, 0, 1),
        _row(3, "E0", "England", d + pd.Timedelta(days=14), 1, 4, 3, 3),
        _row(4, "E0", "England", d + pd.Timedelta(days=17), 2, 1, np.nan, np.nan),
    ]
    m = prepare_matches(pd.DataFrame(rows))
    m.loc[m.match_id == 4, "status"] = "scheduled"
    return m


def test_form_and_rest_values():
    m = _mini()
    f = build_features(m, m[m.match_id == 4]).iloc[0]
    # Equipo 1 (visitante en el partido 4): G, G, E
    assert f["away_form5_ppg"] == pytest.approx(7 / 3)
    assert f["away_form5_gf"] == pytest.approx(2.0)
    assert f["away_streak_unbeaten"] == 3
    assert f["away_streak_win"] == 0
    assert f["away_days_rest"] == 3
    assert f["away_matches_last14d"] == 2  # partidos del día 7 y 14 (el del día 0 queda fuera)
    # Como visitante solo jugó el partido 2 (ganó 0-1)
    assert f["away_venue_ppg"] == 3 and f["away_venue_n"] == 1
    # Equipo 2: una derrota
    assert f["home_form5_ppg"] == 0 and f["home_streak_loss"] == 1


def test_h2h_with_and_without_history():
    m = _mini()
    f = build_features(m, m[m.match_id == 4]).iloc[0]
    # 2 recibe a 1; único enfrentamiento previo: 1 ganó 2-0 → para el local (2) vale 0
    assert f["h2h_n"] == 1 and f["h2h_score"] == 0 and f["h2h_gd"] == -2
    assert f["h2h_reliable"] == 0
    # Sin enfrentamientos, el valor ajustado es solo el respaldo (entre 0 y 1)
    f3 = build_features(m, m[m.match_id == 3]).iloc[0]
    assert f3["h2h_n"] == 0 and np.isnan(f3["h2h_score"])
    assert 0 < f3["h2h_score_adj"] < 1


def test_standings_before_match():
    m = _mini()
    f = build_features(m, m[m.match_id == 4]).iloc[0]
    # Antes del partido 4: equipo 1 tiene 7 pts (1.º), equipo 2 tiene 0 pts
    assert f["away_position"] == 1 and f["away_season_points"] == 7
    assert f["home_season_points"] == 0 and f["home_season_played"] == 1


def test_elo_is_zero_sum_and_rewards_winner():
    assert goal_multiplier(1) == 1 and goal_multiplier(2) == 1.5 and goal_multiplier(4) == 15 / 8
    assert expected_score(1500, 1500, neutral=1) == pytest.approx(0.5)
    assert expected_score(1500, 1500) > 0.5
    states = compute_internal_elo(_mini())
    first = states.iloc[:2]
    assert first["elo"].sum() == pytest.approx(3000)
    assert first.set_index("team_id").loc[1, "elo"] > 1500


def test_market_probabilities_sum_to_one(feats):
    s = feats[["market_p_home", "market_p_draw", "market_p_away"]].sum(axis=1)
    assert np.allclose(s, 1)


def test_rotation_flag_before_european_midweek(league):
    feats = build_features(league, league[league.status == "played"])
    ucl_date = league.loc[league.competition_code == "UCL", "date"].iloc[0]
    before = league[(league.date == ucl_date - pd.Timedelta(days=4)) &
                    ((league.home_team_id == 1) | (league.away_team_id == 1))]
    row = feats.loc[before.index[0]]
    side = "home" if before.iloc[0]["home_team_id"] == 1 else "away"
    assert row[f"{side}_next_european"] == 1 and row[f"{side}_rotation_calendar"] == 1


def test_kickoff_uk_time_converted_to_local():
    fx = prepare_matches(pd.DataFrame([
        {**_row(1, "D1", "Germany", pd.Timestamp("2025-01-18"), 1, 2, 0, 0), "time": "14:30",
         "home_country": "Germany", "away_country": "Germany"},
        {**_row(2, "UCL", None, pd.Timestamp("2025-01-22"), 1, 2, 0, 0, source="openfootball"),
         "time": "21:00", "home_country": "Germany"},
    ]))
    k = kickoff_local(fx)
    assert list(k["kickoff_hour"]) == [15.5, 21.0]
    assert list(k["is_weekday"]) == [0, 1]


# --- Alineación y bajas ---------------------------------------------------

def _squad():
    stats = pd.DataFrame({
        "player_id": range(1, 15),
        "name": [f"Jugador {i}" for i in range(1, 15)],
        "minutes": [1500] * 11 + [300, 200, 100],
        "goals": [10, 5, 2] + [0] * 8 + [0, 0, 0],
        "shots": [40, 20, 10] + [5] * 8 + [2, 1, 0],
    })
    return lu.player_values(stats)


def test_lineup_without_player_data_is_empty():
    f = lu.lineup_features(None)
    assert f["player_data_known"] == 0 and np.isnan(f["lineup_attack_ratio"])


def test_absent_top_scorer_lowers_attack():
    sq = _squad()
    full = lu.lineup_features(sq, lineup_ids=list(range(1, 12)))
    assert full["lineup_attack_ratio"] == pytest.approx(1.0)
    assert full["absent_starters"] == 0
    without = lu.lineup_features(sq, absent_ids=[1])
    assert without["lineup_attack_ratio"] < 0.8
    assert without["absent_starters"] == 1


def test_names_matched_with_typos():
    sq = _squad()
    assert lu.match_names(["jugadr 1", "Jugador 12"], sq) == [1, 12]


# --- Partido futuro desde la base -----------------------------------------

def test_fixture_features_from_database(tmp_path):
    from sqlalchemy import text

    from src import etl_pipeline
    from src.features.build import fixture_features
    from tests.test_etl_pipeline import build

    engine, fd, of, elo = build(tmp_path)
    etl_pipeline.run(engine, fd, of, elo)
    with engine.connect() as c:
        ids = dict(c.execute(text("SELECT name, id FROM teams WHERE country = 'England'")).all())
    f = fixture_features(engine, "E0", ids["Liverpool"], ids["Arsenal"], "2025-12-02", "20:00")
    assert len(f) == 1
    r = f.iloc[0]
    assert r["season"] == "2025/26"
    # Liverpool solo jugó en Ipswich (ganó). Arsenal: Wolves (liga) y Athletic (Champions);
    # la final de mayo de 2026 es posterior y no debe contar.
    assert r["home_form5_n"] == 1 and r["home_form5_ppg"] == 3
    assert r["away_form5_n"] == 2
    assert r["kickoff_hour"] == 20 and r["market_known"] == 0
    # Arsenal no tiene ClubElo en el archivo de prueba -> se usa el Elo propio para los dos
    assert r["elo_is_clubelo"] == 0
    assert r["home_player_data_known"] == 0  # sin datos de jugadores no se inventa nada


# --- Modo liviano (lo que usa la API en Render) --------------------------

def _two_leagues() -> pd.DataFrame:
    """Dos ligas sin equipos en común: el modo liviano debe ignorar la otra liga."""
    eng = synthetic_league(seed=0)
    esp = synthetic_league(seed=1)
    esp = esp[esp["competition_code"] == "E0"].assign(
        competition_code="SP1", competition_country="Spain", home_country="Spain", away_country="Spain",
        home_team_id=lambda d: d["home_team_id"] + 10, away_team_id=lambda d: d["away_team_id"] + 10,
        match_id=lambda d: d["match_id"] + 1000)
    return prepare_matches(pd.concat([eng, esp], ignore_index=True))


def test_lean_mode_gives_identical_features():
    m = _two_leagues()
    elo = compute_internal_elo(m)
    late = m[m["date"] >= m["date"].sort_values().unique()[-4]]
    cols = None
    for idx in late.index:
        fx = m.loc[[idx]]
        before = m[m["date"] < fx["date"].iloc[0]]
        full = build_features(before, fx)
        lean = build_features(before, fx, elo_states=elo, lean=True)
        cols = cols or feature_columns(full)
        pd.testing.assert_frame_equal(full[cols], lean[cols], check_dtype=False)


def test_lean_views_leave_out_unrelated_league():
    from src.features.build import lean_views

    m = _two_leagues()
    fx = m[(m["competition_code"] == "SP1")].tail(1)
    v = lean_views(m[m["date"] < fx["date"].iloc[0]], fx)
    assert set(v["competition"]["competition_code"]) == {"SP1"}
    assert not v["teams"]["home_team_id"].isin(range(1, 7)).any()


def test_prepare_matches_same_date_unit_and_order():
    """PostgreSQL devuelve fechas en segundos; SQLite en microsegundos. Deben quedar iguales."""
    from datetime import date

    rows = [_row(2, "E0", "England", date(2024, 8, 10), 1, 2, 1, 0),
            _row(1, "E0", "England", date(2024, 8, 3), 2, 1, 0, 0)]
    out = prepare_matches(pd.DataFrame(rows))
    assert str(out["date"].dtype) == "datetime64[us]"
    assert list(out["match_id"]) == [1, 2]


def test_clean_stats_blanks_impossible_values():
    from src.features.data import clean_stats
    df = pd.DataFrame({
        "home_goals": [1, 2, 0], "away_goals": [0, 1, 0],
        "home_shots": [5, 10, 8], "away_shots": [7, 9, 6],
        "home_shots_target": [6, 0, 3], "away_shots_target": [2, 0, 2],
        "home_corners": [4, 0, 5], "away_corners": [3, 0, 2],
        "home_fouls": [10, 0, 12], "away_fouls": [11, 0, 9],
        "odds_close_home": [2.0, 1.5, 2.0], "odds_close_draw": [3.4, 4.0, 3.3],
        "odds_close_away": [3.8, 6.0, 9.0],
    })
    out = clean_stats(df.copy())
    assert out.loc[0, ["home_shots", "home_shots_target"]].isna().all()  # más a puerta que tiros
    assert out.loc[1, ["home_shots_target", "away_shots_target"]].isna().all()  # goles sin tiros a puerta
    assert out.loc[1, ["home_corners", "away_fouls"]].isna().all()  # todo en cero
    assert out.loc[1, "home_shots"] == 10  # lo demás queda
    # margen 0,91: no son cuotas reales; margen 1,06: sí
    assert out.loc[2, ["odds_close_home", "odds_close_draw", "odds_close_away"]].isna().all()
    assert out.loc[0, "odds_close_home"] == 2.0
