import pandas as pd

from src.sources.football_data import ALL_LEAGUES, main_url, parse_extra_csv, parse_main_csv
from tests.conftest import FIXTURES


def test_parse_main_csv():
    df = parse_main_csv((FIXTURES / "fd_main_sample.csv").read_bytes(), ALL_LEAGUES["E0"], 2024)
    assert len(df) == 3  # la fila vacía se descarta
    row = df.iloc[0]
    assert row.season == "2024/25"
    assert str(row.date) == "2024-08-16"
    assert (row.home_team, row.away_team, row.home_goals, row.away_goals) == ("Man United", "Fulham", 1, 0)
    assert row.home_corners == 7 and row.away_corners == 8
    assert row.odds_home == 1.62  # prefiere el promedio del mercado a una sola casa
    assert row.odds_close_away == 5.4
    assert row.status == "played"
    # fecha con año de dos dígitos
    assert str(df.iloc[2].date) == "2024-08-17"
    # sin cuota de cierre -> vacío, no inventado
    assert pd.isna(df.iloc[2].odds_close_home)


def test_parse_extra_csv_filters_old_seasons():
    raw = (FIXTURES / "fd_extra_sample.csv").read_bytes()
    df = parse_extra_csv(raw, ALL_LEAGUES["ARG"], min_start_year=2016)
    assert list(df.home_team) == ["River Plate", "Boca Juniors"]
    assert df.iloc[0].season == "2025"
    assert df.iloc[0].odds_close_home == 1.41
    assert pd.isna(df.iloc[0].home_corners)  # las ligas extra no traen córners
    assert df.iloc[1].status == "scheduled"


def test_urls():
    assert main_url("SP1", 2023).endswith("/mmz4281/2324/SP1.csv")
