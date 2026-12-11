"""Esquema de la base de datos y utilidades de conexión.

Local: SQLite en data/futbol.db. Nube: PostgreSQL (Supabase) con la
variable de entorno DATABASE_URL. El mismo código sirve para ambos.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Iterable

import pandas as pd
from sqlalchemy import (
    JSON,
    Column,
    Date,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    MetaData,
    String,
    Table,
    UniqueConstraint,
    create_engine,
    func,
    select,
)
from sqlalchemy.engine import Engine

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SQLITE = ROOT / "data" / "futbol.db"

metadata = MetaData()

competitions = Table(
    "competitions",
    metadata,
    Column("id", Integer, primary_key=True),
    Column("code", String(16), nullable=False, unique=True),  # E0, SP1, UCL, ARG...
    Column("name", String(100), nullable=False),
    Column("country", String(60)),  # None para torneos europeos
    Column("level", Integer, nullable=False, default=2),  # 1 = completo, 2 = básico
    Column("calendar_year", Integer, nullable=False, default=0),  # 1 si la temporada es un año
    Column("source", String(30), nullable=False),
)

teams = Table(
    "teams",
    metadata,
    Column("id", Integer, primary_key=True),
    Column("name", String(100), nullable=False),
    Column("country", String(60), nullable=False),
    UniqueConstraint("name", "country", name="uq_team_name_country"),
)

# Cada nombre que usa una fuente para un equipo apunta al equipo canónico.
team_aliases = Table(
    "team_aliases",
    metadata,
    Column("id", Integer, primary_key=True),
    Column("team_id", Integer, ForeignKey("teams.id"), nullable=False),
    Column("alias", String(120), nullable=False),
    Column("source", String(30), nullable=False),
    Column("method", String(20), nullable=False),  # exact, manual, normalized, fuzzy, new
    Column("score", Float),
    UniqueConstraint("alias", "source", name="uq_alias_source"),
)

stadiums = Table(
    "stadiums",
    metadata,
    Column("id", Integer, primary_key=True),
    Column("team_id", Integer, ForeignKey("teams.id")),
    Column("name", String(120), nullable=False),
    Column("city", String(80)),
    Column("country", String(60)),
    Column("latitude", Float),
    Column("longitude", Float),
    Column("capacity", Integer),
)

matches = Table(
    "matches",
    metadata,
    Column("id", Integer, primary_key=True),
    Column("competition_id", Integer, ForeignKey("competitions.id"), nullable=False),
    Column("season", String(10), nullable=False),
    Column("date", Date, nullable=False),
    Column("time", String(5)),
    Column("round", String(60)),
    Column("home_team_id", Integer, ForeignKey("teams.id"), nullable=False),
    Column("away_team_id", Integer, ForeignKey("teams.id"), nullable=False),
    Column("neutral", Integer, nullable=False, default=0),
    # Goles a los 90 minutos (lo que usan los modelos)
    Column("home_goals", Integer),
    Column("away_goals", Integer),
    Column("ht_home_goals", Integer),
    Column("ht_away_goals", Integer),
    # Prórroga y penales (solo copas)
    Column("aet_home_goals", Integer),
    Column("aet_away_goals", Integer),
    Column("pen_home", Integer),
    Column("pen_away", Integer),
    Column("status", String(20), nullable=False, default="played"),  # played, scheduled, cancelled, awarded
    # Estadísticas (solo Football-Data)
    Column("home_shots", Integer),
    Column("away_shots", Integer),
    Column("home_shots_target", Integer),
    Column("away_shots_target", Integer),
    Column("home_corners", Integer),
    Column("away_corners", Integer),
    Column("home_fouls", Integer),
    Column("away_fouls", Integer),
    Column("home_yellow", Integer),
    Column("away_yellow", Integer),
    Column("home_red", Integer),
    Column("away_red", Integer),
    Column("referee", String(60)),
    # Cuotas promedio del mercado (antes del partido y de cierre)
    Column("odds_home", Float),
    Column("odds_draw", Float),
    Column("odds_away", Float),
    Column("odds_close_home", Float),
    Column("odds_close_draw", Float),
    Column("odds_close_away", Float),
    Column("odds_over25", Float),
    Column("odds_under25", Float),
    Column("source", String(30), nullable=False),
    UniqueConstraint("competition_id", "date", "home_team_id", "away_team_id", name="uq_match"),
)

players = Table(
    "players",
    metadata,
    Column("id", Integer, primary_key=True),
    Column("name", String(120), nullable=False),
    Column("source", String(30), nullable=False),
    Column("source_id", String(40), nullable=False),
    UniqueConstraint("source", "source_id", name="uq_player_source"),
)

player_season_stats = Table(
    "player_season_stats",
    metadata,
    Column("id", Integer, primary_key=True),
    Column("player_id", Integer, ForeignKey("players.id"), nullable=False),
    Column("team_id", Integer, ForeignKey("teams.id"), nullable=False),
    Column("competition_id", Integer, ForeignKey("competitions.id"), nullable=False),
    Column("season", String(10), nullable=False),
    Column("position", String(20)),
    Column("games", Integer),
    Column("minutes", Integer),
    Column("goals", Integer),
    Column("assists", Integer),
    Column("shots", Integer),
    Column("xg", Float),
    Column("source", String(30), nullable=False),
    UniqueConstraint("player_id", "team_id", "competition_id", "season", name="uq_player_season"),
)

elo_ratings = Table(
    "elo_ratings",
    metadata,
    Column("id", Integer, primary_key=True),
    Column("team_id", Integer, ForeignKey("teams.id"), nullable=False),
    Column("elo", Float, nullable=False),
    Column("valid_from", Date, nullable=False),
    Column("valid_to", Date, nullable=False),
    UniqueConstraint("team_id", "valid_from", name="uq_elo_team_from"),
)

analyses = Table(
    "analyses",
    metadata,
    Column("id", Integer, primary_key=True),
    Column("created_at", DateTime, server_default=func.now(), nullable=False),
    Column("competition_id", Integer, ForeignKey("competitions.id")),
    Column("home_team_id", Integer, ForeignKey("teams.id")),
    Column("away_team_id", Integer, ForeignKey("teams.id")),
    Column("match_date", Date),
    Column("match_time", String(5)),
    Column("stadium", String(120)),
    Column("neutral", Integer, default=0),
    Column("lineup", JSON),
    Column("result", JSON),  # probabilidades, factores, etc.
)

# Registro de cada descarga para saber qué hay y de cuándo es.
data_updates = Table(
    "data_updates",
    metadata,
    Column("id", Integer, primary_key=True),
    Column("run_at", DateTime, server_default=func.now(), nullable=False),
    Column("source", String(30), nullable=False),
    Column("item", String(80), nullable=False),
    Column("rows", Integer, nullable=False),
    Column("status", String(20), nullable=False),
    Column("message", String(300)),
)


def normalize_url(url: str) -> str:
    """Supabase y Render dan "postgres://" o "postgresql://"; aquí se usa psycopg2."""
    for prefix in ("postgres://", "postgresql://"):
        if url.startswith(prefix):
            return "postgresql+psycopg2://" + url[len(prefix):]
    return url


def database_url() -> str:
    url = os.environ.get("DATABASE_URL")
    if url:
        return normalize_url(url)
    DEFAULT_SQLITE.parent.mkdir(parents=True, exist_ok=True)
    return f"sqlite:///{DEFAULT_SQLITE}"


def get_engine(url: str | None = None) -> Engine:
    url = normalize_url(url) if url else database_url()
    # pool_pre_ping: el pooler de Supabase cierra conexiones inactivas
    return create_engine(url, future=True, pool_pre_ping=url.startswith("postgresql"))


def init_db(engine: Engine) -> None:
    metadata.create_all(engine)


def _insert_for(engine: Engine):
    if engine.dialect.name == "postgresql":
        from sqlalchemy.dialects.postgresql import insert
    else:
        from sqlalchemy.dialects.sqlite import insert
    return insert


def upsert(engine: Engine, table: Table, rows: Iterable[dict], key_cols: list[str]) -> int:
    """Inserta filas; si ya existen (según key_cols) las actualiza."""
    rows = list(rows)
    if not rows:
        return 0
    insert = _insert_for(engine)
    # Lotes para no superar el límite de parámetros de SQLite
    n_cols = len(rows[0])
    batch = max(1, 30000 // max(n_cols, 1))
    with engine.begin() as conn:
        for i in range(0, len(rows), batch):
            chunk = rows[i : i + batch]
            stmt = insert(table).values(chunk)
            update_cols = {c: stmt.excluded[c] for c in chunk[0] if c not in key_cols and c != "id"}
            if update_cols:
                stmt = stmt.on_conflict_do_update(index_elements=key_cols, set_=update_cols)
            else:
                stmt = stmt.on_conflict_do_nothing(index_elements=key_cols)
            conn.execute(stmt)
    return len(rows)


def read_table(engine: Engine, table: Table) -> pd.DataFrame:
    with engine.connect() as conn:
        return pd.read_sql(select(table), conn)


def log_update(engine: Engine, source: str, item: str, rows: int, status: str, message: str = "") -> None:
    with engine.begin() as conn:
        conn.execute(
            data_updates.insert().values(
                source=source, item=item, rows=rows, status=status, message=message[:300]
            )
        )
