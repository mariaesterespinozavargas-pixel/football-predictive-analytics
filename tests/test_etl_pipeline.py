import pandas as pd
from sqlalchemy import func, select

from src import database as db
from src import etl_pipeline
from src.sources.clubelo import parse_snapshot
from src.sources.football_data import ALL_LEAGUES, parse_main_csv
from src.sources.openfootball import parse_txt
from tests.conftest import FIXTURES


def build(tmp_path):
    engine = db.get_engine(f"sqlite:///{tmp_path / 't.db'}")
    fd = parse_main_csv((FIXTURES / "fd_main_sample.csv").read_bytes(), ALL_LEAGUES["E0"], 2024)
    of = parse_txt((FIXTURES / "openfootball_sample.txt").read_text(encoding="utf-8"), "UCL", 2025)
    elo = parse_snapshot((FIXTURES / "clubelo_snapshot.csv").read_bytes())
    return engine, fd, of, elo


def count(engine, table):
    with engine.connect() as c:
        return c.execute(select(func.count()).select_from(table)).scalar()


def test_full_load_and_idempotent(tmp_path):
    engine, fd, of, elo = build(tmp_path)
    res = etl_pipeline.run(engine, fd, of, elo)
    assert res.counts["football_data"] == 3
    assert res.counts["openfootball"] == 7
    n_matches, n_teams = count(engine, db.matches), count(engine, db.teams)
    # Cargar dos veces no duplica nada
    etl_pipeline.run(engine, fd, of, elo)
    assert count(engine, db.matches) == n_matches
    assert count(engine, db.teams) == n_teams


def test_same_team_across_sources(tmp_path):
    engine, fd, of, elo = build(tmp_path)
    etl_pipeline.run(engine, fd, of, elo)
    teams = db.read_table(engine, db.teams)
    # "Arsenal FC (ENG)" de openfootball es el mismo "Arsenal" de Football-Data
    assert len(teams[(teams.name.str.contains("Arsenal")) & (teams.country == "England")]) == 1
    aliases = db.read_table(engine, db.team_aliases)
    arsenal_id = teams[(teams.name == "Arsenal") & (teams.country == "England")].id.iloc[0]
    assert set(aliases[aliases.team_id == arsenal_id].alias) >= {"Arsenal", "Arsenal FC"}


def test_match_values_stored(tmp_path):
    engine, fd, of, elo = build(tmp_path)
    etl_pipeline.run(engine, fd, of, elo)
    m = db.read_table(engine, db.matches)
    final = m[m["round"] == "Finals, Final"].iloc[0]
    assert (final.home_goals, final.pen_home, final.neutral) == (1, 4, 1)
    assert m.home_corners.notna().sum() == 3  # solo Football-Data trae córners
    assert count(engine, db.elo_ratings) == 4


def test_database_url_uses_psycopg2(monkeypatch):
    from src import database as db

    assert db.normalize_url("postgres://u:p@h:5432/x") == "postgresql+psycopg2://u:p@h:5432/x"
    assert db.normalize_url("postgresql://u:p@h/x") == "postgresql+psycopg2://u:p@h/x"
    assert db.normalize_url("sqlite:///a.db") == "sqlite:///a.db"
    monkeypatch.setenv("DATABASE_URL", "postgres://u:p@h/x")
    assert db.database_url().startswith("postgresql+psycopg2://")
