import pandas as pd

from src.sources.openfootball import parse_score, parse_txt
from tests.conftest import FIXTURES


def load():
    return parse_txt((FIXTURES / "openfootball_sample.txt").read_text(encoding="utf-8"), "UCL", 2025)


def test_parse_basic_lines():
    df = load()
    assert len(df) == 7
    first = df.iloc[0]
    assert (first.home_team, first.home_country) == ("Athletic Club", "Spain")
    assert (first.away_team, first.away_country) == ("Arsenal FC", "England")
    assert (first.home_goals, first.away_goals, first.ht_home_goals) == (0, 2, 0)
    assert first.time == "18:45"
    # la hora se mantiene para las líneas siguientes sin hora
    assert df.iloc[1].time == "18:45"
    assert df.iloc[1].away_team == "Royale Union Saint-Gilloise"


def test_dates_without_year_follow_season():
    df = load()
    assert str(df.iloc[3].date) == "2025-09-17"
    assert str(df.iloc[5].date) == "2026-04-07"


def test_extra_time_and_penalties():
    df = load()
    qf = df.iloc[5]
    assert (qf.home_goals, qf.away_goals) == (1, 2)  # 90 minutos
    assert (qf.aet_home_goals, qf.aet_away_goals) == (4, 2)
    final = df.iloc[6]
    assert (final.home_goals, final.away_goals, final.pen_home, final.pen_away) == (1, 1, 4, 3)
    assert final.neutral == 1 and df.iloc[0].neutral == 0


def test_cancelled_and_no_halftime():
    df = load()
    assert df.iloc[4].status == "cancelled" and pd.isna(df.iloc[4].home_goals)
    assert pd.isna(df.iloc[3].ht_home_goals) and df.iloc[3].home_goals == 2


def test_parse_score_scheduled():
    assert parse_score("")["status"] == "scheduled"
