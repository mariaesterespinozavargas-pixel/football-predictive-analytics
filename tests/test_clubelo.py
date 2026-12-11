from datetime import date

from src.sources.clubelo import parse_snapshot, weekly_dates
from tests.conftest import FIXTURES


def test_parse_snapshot():
    df = parse_snapshot((FIXTURES / "clubelo_snapshot.csv").read_bytes())
    assert len(df) == 4
    real = df[df.club == "Real Madrid"].iloc[0]
    assert real.country == "Spain" and real.elo == 1980.2
    assert real.valid_from == date(2025, 11, 29)
    assert df[df.club == "Ludogorets"].iloc[0].country == "Bulgaria"


def test_weekly_dates_includes_end():
    d = weekly_dates(date(2026, 1, 1), date(2026, 1, 20))
    assert d[0] == date(2026, 1, 1) and d[-1] == date(2026, 1, 20) and len(d) == 4
