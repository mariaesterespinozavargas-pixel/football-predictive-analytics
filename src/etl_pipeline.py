"""Limpieza, unificación y carga de todas las fuentes en la base de datos."""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd
from sqlalchemy import select
from sqlalchemy.engine import Engine

from src import database as db
from src.sources import football_data as fd
from src.sources import openfootball as of
from src.sources.players import OUTPUT_COLS as PLAYER_COLS
from src.team_names import TeamResolver

log = logging.getLogger(__name__)

UEFA_COMPETITIONS = [
    {"code": "UCL", "name": "UEFA Champions League", "country": None, "level": 1,
     "calendar_year": 0, "source": of.SOURCE},
    {"code": "UEL", "name": "UEFA Europa League", "country": None, "level": 2,
     "calendar_year": 0, "source": of.SOURCE},
]

MATCH_DB_COLS = [c.name for c in db.matches.columns if c.name != "id"]


@dataclass
class LoadResult:
    counts: dict[str, int] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    report: pd.DataFrame | None = None


def competition_rows() -> list[dict]:
    rows = [
        {"code": lg.code, "name": lg.name, "country": lg.country, "level": lg.level,
         "calendar_year": int(lg.code in {"ARG", "BRA", "CHN", "FIN", "IRL", "JPN", "NOR", "SWE", "USA"}),
         "source": fd.SOURCE}
        for lg in fd.ALL_LEAGUES.values()
    ]
    return rows + UEFA_COMPETITIONS


def _clean(v):
    """Convierte NaN/NA de pandas en None para la base."""
    if v is None:
        return None
    try:
        if pd.isna(v):
            return None
    except (TypeError, ValueError):
        pass
    if hasattr(v, "item"):
        return v.item()
    return v


def _records(df: pd.DataFrame, cols: list[str]) -> list[dict]:
    return [{c: _clean(r[c]) for c in cols} for r in df[cols].to_dict("records")]


def build_resolver(fd_matches: pd.DataFrame) -> TeamResolver:
    """Los nombres de Football-Data son los canónicos."""
    resolver = TeamResolver.from_files()
    for code, group in fd_matches.groupby("competition_code"):
        country = fd.ALL_LEAGUES[code].country
        for name in pd.unique(group[["home_team", "away_team"]].values.ravel()):
            resolver.add_canonical(str(name), country)
    return resolver


def resolve_openfootball(of_matches: pd.DataFrame, resolver: TeamResolver) -> pd.DataFrame:
    df = of_matches.copy()
    for side in ("home", "away"):
        res = [resolver.resolve(n, c, of.SOURCE) for n, c in zip(df[f"{side}_team"], df[f"{side}_country"])]
        df[f"{side}_alias"] = df[f"{side}_team"]
        df[f"{side}_team"] = [m.team for m in res]
        df[f"{side}_country"] = [m.country for m in res]
        df[f"{side}_method"] = [m.method for m in res]
    return df


class Loader:
    """Escribe en la base manteniendo un mapa (equipo, país) -> id."""

    def __init__(self, engine: Engine):
        self.engine = engine
        db.init_db(engine)
        self._team_ids: dict[tuple[str, str], int] = {}
        self._comp_ids: dict[str, int] = {}

    def load_competitions(self) -> None:
        db.upsert(self.engine, db.competitions, competition_rows(), ["code"])
        with self.engine.connect() as c:
            self._comp_ids = dict(c.execute(select(db.competitions.c.code, db.competitions.c.id)).all())

    def team_ids(self, pairs: set[tuple[str, str]]) -> dict[tuple[str, str], int]:
        new = [{"name": n, "country": c} for n, c in pairs if (n, c) not in self._team_ids]
        if new:
            db.upsert(self.engine, db.teams, new, ["name", "country"])
            with self.engine.connect() as c:
                rows = c.execute(select(db.teams.c.name, db.teams.c.country, db.teams.c.id)).all()
            self._team_ids = {(n, ct): i for n, ct, i in rows}
        return self._team_ids

    def load_aliases(self, rows: list[dict]) -> None:
        if not rows:
            return
        ids = self.team_ids({(r["team"], r["country"]) for r in rows})
        recs = [{"team_id": ids[(r["team"], r["country"])], "alias": r["alias"], "source": r["source"],
                 "method": r["method"], "score": r.get("score")} for r in rows]
        recs = list({(r["alias"], r["source"]): r for r in recs}.values())
        db.upsert(self.engine, db.team_aliases, recs, ["alias", "source"])

    def load_matches(self, df: pd.DataFrame, source: str) -> int:
        if df.empty:
            return 0
        df = df.copy()
        pairs = set(zip(df["home_team"], df["home_country"])) | set(zip(df["away_team"], df["away_country"]))
        ids = self.team_ids(pairs)
        df["home_team_id"] = [ids[p] for p in zip(df["home_team"], df["home_country"])]
        df["away_team_id"] = [ids[p] for p in zip(df["away_team"], df["away_country"])]
        df["competition_id"] = df["competition_code"].map(self._comp_ids)
        df["source"] = source
        for c in MATCH_DB_COLS:
            if c not in df.columns:
                df[c] = None
        df["neutral"] = df["neutral"].fillna(0).astype(int)
        # Un mismo partido no puede repetirse (a veces el CSV trae duplicados)
        df = df.drop_duplicates(subset=["competition_id", "date", "home_team_id", "away_team_id"], keep="last")
        return db.upsert(self.engine, db.matches, _records(df, MATCH_DB_COLS),
                         ["competition_id", "date", "home_team_id", "away_team_id"])

    def load_elo(self, df: pd.DataFrame, resolver: TeamResolver) -> int:
        if df.empty:
            return 0
        clubs = df[["club", "country"]].drop_duplicates()
        mapping, alias_rows = {}, []
        for club, country in clubs.itertuples(index=False):
            m = resolver.resolve(club, country, "clubelo")
            mapping[(club, country)] = (m.team, m.country)
            alias_rows.append({"team": m.team, "country": m.country, "alias": club, "source": "clubelo",
                               "method": m.method, "score": m.score})
        self.load_aliases(alias_rows)
        ids = self.team_ids(set(mapping.values()))
        df = df.copy()
        df["team_id"] = [ids[mapping[(c, ct)]] for c, ct in zip(df["club"], df["country"])]
        df = df.drop_duplicates(subset=["team_id", "valid_from"], keep="last")
        return db.upsert(self.engine, db.elo_ratings,
                         _records(df, ["team_id", "elo", "valid_from", "valid_to"]), ["team_id", "valid_from"])

    def load_players(self, df: pd.DataFrame, resolver: TeamResolver) -> int:
        if df.empty:
            return 0
        df = df.copy()
        df["country"] = df["league_code"].map(lambda c: fd.ALL_LEAGUES[c].country)
        alias_rows, teams = [], []
        for team, country, source in zip(df["team"], df["country"], df["source"]):
            m = resolver.resolve(team, country, source)
            teams.append((m.team, m.country))
            alias_rows.append({"team": m.team, "country": m.country, "alias": team, "source": source,
                               "method": m.method, "score": m.score})
        self.load_aliases(alias_rows)
        ids = self.team_ids(set(teams))
        df["team_id"] = [ids[t] for t in teams]
        df["competition_id"] = df["league_code"].map(self._comp_ids)
        prow = df[["player", "source", "player_id"]].drop_duplicates(["source", "player_id"])
        db.upsert(self.engine, db.players,
                  [{"name": p, "source": s, "source_id": i} for p, s, i in prow.itertuples(index=False)],
                  ["source", "source_id"])
        with self.engine.connect() as c:
            pid = {(s, i): k for s, i, k in c.execute(
                select(db.players.c.source, db.players.c.source_id, db.players.c.id)).all()}
        df["player_id"] = [pid[(s, i)] for s, i in zip(df["source"], df["player_id"])]
        cols = ["player_id", "team_id", "competition_id", "season", "position", "games", "minutes",
                "goals", "assists", "shots", "xg", "source"]
        df = df.drop_duplicates(subset=["player_id", "team_id", "competition_id", "season"], keep="last")
        return db.upsert(self.engine, db.player_season_stats, _records(df, cols),
                         ["player_id", "team_id", "competition_id", "season"])


def run(
    engine: Engine,
    fd_matches: pd.DataFrame,
    of_matches: pd.DataFrame | None = None,
    elo: pd.DataFrame | None = None,
    player_stats: pd.DataFrame | None = None,
) -> LoadResult:
    """Carga todo en la base. Cada argumento es la salida de su módulo en src/sources."""
    result = LoadResult()
    loader = Loader(engine)
    loader.load_competitions()
    resolver = build_resolver(fd_matches)

    fdm = fd_matches.copy()
    fdm["home_country"] = fdm["competition_code"].map(lambda c: fd.ALL_LEAGUES[c].country)
    fdm["away_country"] = fdm["home_country"]
    fdm["neutral"] = 0
    result.counts["football_data"] = loader.load_matches(fdm, fd.SOURCE)
    loader.load_aliases([
        {"team": n, "country": c, "alias": n, "source": fd.SOURCE, "method": "exact", "score": 100.0}
        for n, c in set(zip(fdm["home_team"], fdm["home_country"])) | set(zip(fdm["away_team"], fdm["away_country"]))
    ])

    if of_matches is not None and not of_matches.empty:
        ofm = resolve_openfootball(of_matches, resolver)
        alias_rows = []
        for side in ("home", "away"):
            for alias, team, country, method in ofm[[f"{side}_alias", f"{side}_team", f"{side}_country",
                                                     f"{side}_method"]].drop_duplicates().itertuples(index=False):
                alias_rows.append({"team": team, "country": country, "alias": alias, "source": of.SOURCE,
                                   "method": method, "score": None})
        loader.load_aliases(alias_rows)
        result.counts["openfootball"] = loader.load_matches(ofm, of.SOURCE)

    if elo is not None and not elo.empty:
        result.counts["clubelo"] = loader.load_elo(elo, resolver)

    if player_stats is not None and not player_stats.empty:
        result.counts["players"] = loader.load_players(player_stats.reindex(columns=PLAYER_COLS), resolver)

    result.report = pd.DataFrame(resolver.report)
    return result


def save_report(report: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if report is None or report.empty:
        path.write_text("source,alias,country,matched,method,score,suggestion\n", encoding="utf-8")
    else:
        report.drop_duplicates(subset=["source", "alias", "country"]).sort_values(
            ["method", "country", "alias"]).to_csv(path, index=False)
