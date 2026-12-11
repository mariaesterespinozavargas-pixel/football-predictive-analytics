from datetime import date

from src.seasons import (fd_season_code, normalize_season, openfootball_season_dir,
                         recent_start_years, season_for_date, season_start_year)


def test_season_changes_in_july():
    assert season_for_date(date(2027, 3, 15)) == "2026/27"
    assert season_for_date(date(2026, 6, 30)) == "2025/26"
    assert season_for_date(date(2026, 7, 1)) == "2026/27"
    assert season_for_date("2026-12-11") == "2026/27"


def test_calendar_year_leagues():
    assert season_for_date(date(2026, 3, 1), calendar_year=True) == "2026"


def test_codes():
    assert fd_season_code(2016) == "1617"
    assert fd_season_code(2099) == "9900"
    assert openfootball_season_dir(2025) == "2025-26"
    assert season_start_year(date(2027, 1, 5)) == 2026


def test_normalize_season():
    assert normalize_season("2012/2013") == "2012/13"
    assert normalize_season("2012-13") == "2012/13"
    assert normalize_season("2025") == "2025"
    assert normalize_season(2025.0) == "2025"


def test_recent_start_years():
    assert recent_start_years(11, date(2026, 12, 11)) == list(range(2016, 2027))
    assert recent_start_years(1, date(2026, 5, 1)) == [2025]
