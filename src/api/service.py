"""Lógica de la API, separada de FastAPI para poder probarla sin servidor.

El Analyzer carga una sola vez lo que es lento de leer (los 230.000
partidos, los modelos y los nombres de equipos) y lo reutiliza en cada
consulta. Si se actualiza la base con scripts/update_data.py, hay que
llamar a reload() o reiniciar la API.
"""
from __future__ import annotations

import ctypes
import gc
import os
import threading
from datetime import date as Date
from pathlib import Path

import numpy as np
import pandas as pd
from rapidfuzz import fuzz, process, utils
from sqlalchemy import insert, text
from sqlalchemy.engine import Engine

from src import database as db
from src import nombres_es
from src.api import factors, stats
from src.features.data import EUROPEAN_CODES, load_matches, played_mask
from src.features.elo import compute_internal_elo
from src.features.lineup import FUZZY_MIN
from src.models.predict import (MODELS_FILE, choose_variant, fill_unknown_next, load_bundle, match_features,
                                predict_fixtures, training_medians)
from src.models.scorers import STARTER_MINUTES, scorer_probabilities
from src.seasons import season_for_date, season_label, season_start_year
from src.team_names import normalize

# Ligas fuera de Europa: sus equipos no juegan la Champions ni la Europa League.
NON_EUROPEAN = {"ARG", "BRA", "CHN", "JPN", "MEX", "USA"}
DOUBTFUL_SCORE = 90  # por debajo, el nombre se marca para revisar
SEARCH_MIN = 60
SCORE_GRID = 6  # el mapa de marcadores muestra de 0 a 5 goles por equipo


class AnalysisError(Exception):
    """Error que se devuelve tal cual a la interfaz (en español)."""

    def __init__(self, message: str, status: int = 422):
        super().__init__(message)
        self.message = message
        self.status = status


def _r(x: float, nd: int = 4) -> float:
    return round(float(x), nd)


PEDIDO_GUARDADO = ("competicion", "equipo_local_id", "equipo_visitante_id", "hora", "estadio", "estadio_lat",
                   "estadio_lon", "campo_neutral", "cuotas", "alineacion_local", "alineacion_visitante",
                   "bajas_local", "bajas_visitante")

NIVELES_CONFIANZA = {
    "alta": "El favorito tiene 60 % o más.",
    "media": "El favorito tiene entre 45 y 60 %.",
    "baja": "Ningún resultado llega al 45 %.",
}


def _confianza(c: dict | None) -> dict | None:
    """Confianza con su definición y, si existe, el acierto medido en las temporadas de prueba."""
    if not c:
        return None
    out = {"nivel": c["nivel"], "prob_favorito": _r(c["prob_favorito"]),
           "definicion": NIVELES_CONFIANZA[c["nivel"]],
           "acierto_historico": None, "partidos_historicos": None}
    if c.get("acierto_historico") is not None:
        out["acierto_historico"] = _r(c["acierto_historico"])
        out["partidos_historicos"] = int(c["partidos_historicos"])
    return out


def _release_memory() -> None:
    """Devuelve al sistema la memoria que quedó libre después de leer la base.

    En Linux, glibc se queda con esa memoria aunque Python ya no la use; en
    un servidor de 512 MB eso importa. En Windows o Mac no hace nada.
    """
    gc.collect()
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except (OSError, AttributeError):
        pass


class Analyzer:
    def __init__(self, engine: Engine | None = None, models_file: Path | str = MODELS_FILE,
                 today: Date | None = None, history_since: str | None = None):
        self.engine = engine or db.get_engine()
        # En Render (512 MB) se cargan solo los partidos desde HISTORIA_DESDE; ver docs/DESPLIEGUE.md
        self.history_since = history_since or os.environ.get("HISTORIA_DESDE") or None
        db.init_db(self.engine)  # crea la tabla analyses si la base es vieja
        self.models_file = Path(models_file)
        self._today = today
        self._lock = threading.Lock()
        self._bundle: dict | None = None
        self._medians: pd.Series | None = None
        self.reload()

    # ------------------------------------------------------------------ carga
    @property
    def today(self) -> Date:
        return self._today or Date.today()

    def reload(self) -> None:
        """Vuelve a leer partidos, equipos y estadísticas de jugadores."""
        with self._lock:
            self.matches = load_matches(self.engine, since=self.history_since)
            # El Elo propio recorre todos los partidos: se calcula una vez y no en cada análisis.
            self.elo_states = compute_internal_elo(self.matches)
            with self.engine.connect() as conn:
                self.competitions = pd.read_sql(text("SELECT * FROM competitions"), conn)
                self.teams = pd.read_sql(text("SELECT id, name, country FROM teams"), conn)
                self.aliases = pd.read_sql(text("SELECT team_id, alias FROM team_aliases"), conn)
                self.players = pd.read_sql(text(
                    "SELECT s.player_id, p.name, s.team_id, s.season, s.position, s.minutes, s.goals, "
                    "s.shots, s.xg FROM player_season_stats s JOIN players p ON p.id = s.player_id"), conn)
            # Nombre en español para mostrar; el original (inglés) queda en team_names_en
            self.team_names_en = dict(zip(self.teams["id"], self.teams["name"]))
            self.team_names = {tid: nombres_es.equipo(n, c) for tid, n, c in
                               zip(self.teams["id"], self.teams["name"], self.teams["country"])}
            self._search_index = self._build_search_index()
        _release_memory()

    @property
    def bundle(self) -> dict:
        if self._bundle is None:
            if not self.models_file.exists():
                raise AnalysisError(
                    "No están los modelos entrenados (models/modelos.pkl). "
                    "Hay que correr scripts/train_models.py una vez.", status=503)
            self._bundle = load_bundle(self.models_file)
            self._medians = training_medians(self._bundle["models"])
        return self._bundle

    def models_ready(self) -> bool:
        return self._bundle is not None or self.models_file.exists()

    # ------------------------------------------------------------ catálogos
    def _competition(self, code: str) -> pd.Series:
        hit = self.competitions[self.competitions["code"] == code]
        if hit.empty:
            raise AnalysisError(f"No existe la competición '{code}'.", status=404)
        return hit.iloc[0]

    def current_season(self, code: str) -> str:
        comp = self._competition(code)
        return season_for_date(self.today, bool(comp["calendar_year"]))

    def list_competitions(self) -> list[dict]:
        m = self.matches
        out = []
        for c in self.competitions.sort_values(["level", "name"]).itertuples():
            season = season_for_date(self.today, bool(c.calendar_year))
            cm = m[m["competition_code"] == c.code]
            now = cm[cm["season"] == season]
            played = now[played_mask(now)]
            out.append({
                "codigo": c.code, "nombre": nombres_es.competicion(c.code, c.name),
                "nombre_en": c.name, "pais": nombres_es.pais(c.country),
                "pais_en": c.country if isinstance(c.country, str) else None, "nivel": int(c.level),
                "temporada_vigente": season,
                "partidos_jugados_temporada": int(len(played)),
                "ultimo_partido": played["date"].max().date().isoformat() if len(played) else None,
                "tiene_corners": bool(cm["home_corners"].notna().any()),
                "tiene_cuotas": bool(cm["odds_home"].notna().any() or cm["odds_close_home"].notna().any()),
            })
        return out

    def _build_search_index(self) -> dict[int, list[str]]:
        idx: dict[int, set[str]] = {}
        for names in (self.team_names, self.team_names_en):  # español e inglés
            for tid, name in names.items():
                idx.setdefault(tid, set()).add(normalize(name))
        for tid, alias in zip(self.aliases["team_id"], self.aliases["alias"]):
            idx.setdefault(int(tid), set()).add(normalize(alias))
        return {k: sorted(s - {""}) for k, s in idx.items()}

    def _season_team_ids(self, code: str) -> tuple[set[int], str, str | None]:
        """Equipos de la temporada vigente; si todavía no hay partidos, los de la anterior."""
        comp = self._competition(code)
        cal = bool(comp["calendar_year"])
        season = season_for_date(self.today, cal)
        start = season_start_year(self.today) if not cal else self.today.year
        prev = str(start - 1) if cal else season_label(start - 1)
        m = self.matches
        for s, note in ((season, None), (prev, f"Todavía no hay partidos de {season}: se muestran los equipos de {prev}.")):
            cm = m[(m["competition_code"] == code) & (m["season"] == s)]
            ids = set(cm["home_team_id"]) | set(cm["away_team_id"])
            if ids:
                if code in EUROPEAN_CODES and note:
                    break  # para la Champions se usa la regla de abajo
                return {int(i) for i in ids}, s, note
        if code in EUROPEAN_CODES:
            # La fuente todavía no tiene esta temporada de la Champions/Europa League:
            # cualquier equipo de una liga europea puede jugarla.
            domestic = self.competitions[~self.competitions["code"].isin(EUROPEAN_CODES | NON_EUROPEAN)]
            dm = m[m["competition_code"].isin(domestic["code"])]
            dm = dm[dm["date"] >= pd.Timestamp(self.today) - pd.Timedelta(days=365)]
            ids = set(dm["home_team_id"]) | set(dm["away_team_id"])
            return ({int(i) for i in ids}, season,
                    f"La fuente todavía no tiene el calendario de {comp['name']} {season}: "
                    "se muestran todos los equipos de ligas europeas del último año.")
        return set(), season, f"No hay partidos de {comp['name']} en {season} ni en {prev}."

    def list_teams(self, code: str, search: str | None = None, limit: int = 50) -> dict:
        ids, season, note = self._season_team_ids(code)
        if search:
            q = normalize(search)
            scored = []
            for tid in ids:
                cands = self._search_index.get(tid, [])
                if not cands or not q:
                    continue
                best = max(max(fuzz.WRatio(q, c), 100 if c.startswith(q) else 0) for c in cands)
                if best >= SEARCH_MIN:
                    scored.append((best, self.team_names[tid], tid))
            scored.sort(key=lambda t: (-t[0], t[1]))
            chosen = [(tid, s) for s, _, tid in scored[:limit]]
        else:
            chosen = [(tid, None) for tid in sorted(ids, key=lambda t: self.team_names.get(t, ""))]
        teams = []
        for tid, score in chosen:
            row = self.teams[self.teams["id"] == tid].iloc[0]
            es = self.team_names[tid]
            other = sorted({a for a in self.aliases.loc[self.aliases["team_id"] == tid, "alias"]
                            if a not in (row["name"], es)})
            teams.append({"id": int(tid), "nombre": es, "nombre_en": row["name"] if row["name"] != es else None,
                          "pais": nombres_es.pais(row["country"]), "pais_en": row["country"],
                          "otros_nombres": other[:5], "coincidencia": None if score is None else int(score)})
        return {"competicion": code, "temporada": season, "aviso": note, "equipos": teams}

    def _team(self, team_id: int) -> pd.Series:
        hit = self.teams[self.teams["id"] == team_id]
        if hit.empty:
            raise AnalysisError(f"No existe el equipo con id {team_id}.", status=404)
        return hit.iloc[0]

    def team_and_aliases(self, team_id: int) -> list[str]:
        """Nombre del equipo seguido de sus otros nombres (para reconocerlo en una captura)."""
        name = self._team(team_id)["name"]
        es = self.team_names.get(team_id, name)
        others = sorted({a for a in self.aliases.loc[self.aliases["team_id"] == team_id, "alias"] if a not in (name, es)})
        return [name, *([es] if es != name else []), *others]

    def normalized_team_names(self) -> set[str]:
        """Todos los nombres y alias de equipos, normalizados."""
        return {n for names in self._search_index.values() for n in names}

    # --------------------------------------------------------- jugadores
    def squad(self, team_id: int, match_date: Date | None = None) -> tuple[pd.DataFrame, str | None]:
        """Plantilla del equipo ordenada por minutos (temporada del partido o la anterior)."""
        self._team(team_id)
        d = pd.Timestamp(match_date or self.today)
        p = self.players[self.players["team_id"] == team_id]
        for season in (season_label(season_start_year(d)), season_label(season_start_year(d) - 1),
                       str(d.year), str(d.year - 1)):
            sq = p[p["season"] == season]
            if sq["minutes"].fillna(0).sum() > 0:
                agg = (sq.groupby(["player_id", "name"], as_index=False)
                       .agg(position=("position", "first"), minutes=("minutes", "sum"),
                            goals=("goals", "sum"), shots=("shots", "sum"), xg=("xg", "sum")))
                return agg.sort_values("minutes", ascending=False).reset_index(drop=True), season
        return pd.DataFrame(columns=["player_id", "name", "position", "minutes", "goals", "shots", "xg"]), None

    def match_lineup(self, team_id: int, names: list[str], match_date: Date | None = None) -> dict:
        squad, season = self.squad(team_id, match_date)
        clean = [n.strip() for n in names if n and n.strip()]
        if squad.empty:
            return {"equipo_id": team_id, "plantilla_disponible": False, "temporada_plantilla": None,
                    "aviso": "Todavía no hay datos de jugadores de este equipo: los nombres no se pueden comprobar.",
                    "jugadores": [{"escrito": n, "jugador": None, "jugador_id": None, "coincidencia": None,
                                   "dudoso": True} for n in clean]}
        choices = dict(zip(squad["player_id"], squad["name"]))
        rows, used = [], set()
        for n in clean:
            hit = process.extractOne(n, choices, scorer=fuzz.WRatio, processor=utils.default_process)
            if hit and hit[1] >= FUZZY_MIN:
                rows.append({"escrito": n, "jugador": hit[0], "jugador_id": int(hit[2]),
                             "coincidencia": int(hit[1]), "dudoso": hit[1] < DOUBTFUL_SCORE or hit[2] in used})
                used.add(hit[2])
            else:
                rows.append({"escrito": n, "jugador": None, "jugador_id": None,
                             "coincidencia": int(hit[1]) if hit else None, "dudoso": True})
        note = None
        if len(clean) != 11:
            note = f"Se escribieron {len(clean)} nombres; una alineación tiene 11."
        return {"equipo_id": team_id, "plantilla_disponible": True, "temporada_plantilla": season,
                "aviso": note, "jugadores": rows}

    def _scorers(self, team_id: int, expected_goals: float, match_date: Date,
                 lineup_ids: list[int] | None) -> list[dict] | None:
        squad, _ = self.squad(team_id, match_date)
        if squad.empty:
            return None
        minutes = {pid: STARTER_MINUTES for pid in lineup_ids} if lineup_ids else None
        ranked = scorer_probabilities(squad, expected_goals, minutes, top=10)
        return [{"jugador": r.name, "posicion": r.position if isinstance(r.position, str) else None,
                 "goles_esperados": _r(r.exp_goals, 3), "probabilidad_marcar": _r(r.p_score)}
                for r in ranked.itertuples()]

    # ------------------------------------------------------------- análisis
    def _validate(self, req: dict) -> tuple[pd.Series, pd.Series, pd.Series, pd.Timestamp]:
        comp = self._competition(req["competicion"])
        home, away = self._team(req["equipo_local_id"]), self._team(req["equipo_visitante_id"])
        if home["id"] == away["id"]:
            raise AnalysisError("El equipo local y el visitante no pueden ser el mismo.")
        d = pd.Timestamp(str(req["fecha"]))
        cal = bool(comp["calendar_year"])
        current = season_for_date(self.today, cal)
        if season_for_date(d, cal) != current:
            raise AnalysisError(
                f"Solo se analizan partidos de la temporada vigente ({current}). "
                f"El {d.date().isoformat()} es de la temporada {season_for_date(d, cal)}.")
        if comp["country"] is not None and not pd.isna(comp["country"]):
            for t in (home, away):
                if t["country"] != comp["country"]:
                    raise AnalysisError(f"{t['name']} es de {t['country']} y {comp['name']} es de {comp['country']}.")
        return comp, home, away, d

    def _already_played(self, code: str, home_id: int, away_id: int, d: pd.Timestamp) -> dict | None:
        m = self.matches
        hit = m[(m["competition_code"] == code) & (m["home_team_id"] == home_id)
                & (m["away_team_id"] == away_id) & (m["date"] == d) & played_mask(m)]
        if hit.empty:
            return None
        r = hit.iloc[0]
        return {"goles_local": int(r["home_goals"]), "goles_visitante": int(r["away_goals"])}

    def analyze(self, req: dict) -> dict:
        comp, home, away, d = self._validate(req)
        bundle = self.bundle
        models = bundle["models"]
        code, hid, aid = comp["code"], int(home["id"]), int(away["id"])
        odds = req.get("cuotas")
        odds_t = (odds["local"], odds["empate"], odds["visitante"]) if odds else None

        lineups, lineup_ids = {}, {}
        for side, tid in (("local", hid), ("visitante", aid)):
            names = req.get(f"alineacion_{side}")
            if names:
                lineups[side] = self.match_lineup(tid, names, d.date())
                lineup_ids[side] = [j["jugador_id"] for j in lineups[side]["jugadores"] if j["jugador_id"]]

        feats = match_features(
            self.engine, code, hid, aid, d.date().isoformat(), matches=self.matches, time=req.get("hora"),
            neutral=bool(req.get("campo_neutral")), stadium_lat=req.get("estadio_lat"),
            stadium_lon=req.get("estadio_lon"), odds=odds_t,
            home_lineup=req.get("alineacion_local"), away_lineup=req.get("alineacion_visitante"),
            home_absent=req.get("bajas_local"), away_absent=req.get("bajas_visitante"),
            elo_states=self.elo_states, lean=True,
        )
        filled = fill_unknown_next(feats, self._medians)
        pred = predict_fixtures(bundle, feats, n_sims=int(req.get("simulaciones") or 10_000))[0]
        variant = choose_variant(models, pred["model"].endswith("con_cuotas"))
        impacts = factors.factor_impacts(models, feats, variant, self._medians)
        sim = pred["simulation"]
        season = season_for_date(d, bool(comp["calendar_year"]))
        names = self.team_names

        grid = np.asarray(pred["score_matrix"])[:SCORE_GRID, :SCORE_GRID]
        result = {
            "partido": {
                "competicion": code, "competicion_nombre": nombres_es.competicion(code, comp["name"]), "temporada": season,
                "local": {"id": hid, "nombre": names[hid]}, "visitante": {"id": aid, "nombre": names[aid]},
                "fecha": d.date().isoformat(), "hora": req.get("hora"), "estadio": req.get("estadio"),
                "campo_neutral": bool(req.get("campo_neutral")),
            },
            "modelo": pred["model"],
            "probabilidades": {"local": _r(pred["p_home"]), "empate": _r(pred["p_draw"]),
                               "visitante": _r(pred["p_away"])},
            "porcentajes": stats.enteros_que_suman_100({"local": pred["p_home"], "empate": pred["p_draw"],
                                                  "visitante": pred["p_away"]}),
            "confianza": _confianza(pred.get("confidence")),
            "rango_90": {k: [_r(sim["p90_low"][i]), _r(sim["p90_high"][i])]
                         for i, k in enumerate(("local", "empate", "visitante"))},
            "goles_esperados": {"local": _r(pred["expected_goals_home"], 2),
                                "visitante": _r(pred["expected_goals_away"], 2)},
            "marcador_mas_probable": {"marcador": pred["most_likely_score"],
                                      "probabilidad": _r(pred["most_likely_score_prob"])},
            "mapa_marcadores": [[_r(x) for x in row] for row in grid],
            "mercados": {"mas_de_2_5_goles": _r(pred["over_25"]), "ambos_marcan": _r(pred["btts"])},
            "corners": None if pred["corners"] is None else {
                "esperados_local": _r(pred["corners"]["expected_home"], 2),
                "esperados_visitante": _r(pred["corners"]["expected_away"], 2),
                "esperados_total": _r(pred["corners"]["expected_total"], 2),
                "mas_de_9_5": _r(pred["corners"]["over_95"]), "mas_de_10_5": _r(pred["corners"]["over_105"]),
            },
            "simulacion": {
                "partidos_simulados": sim["n_sims"], "confianza": sim["confidence"],
                "probabilidad_sorpresa": _r(sim["upset_prob"]),
                "goles_totales_90": sim["total_goals_p90"],
                "marcadores_frecuentes": [{"marcador": s, "probabilidad": _r(p)} for s, p in sim["top_scores"]],
            },
            "factores": impacts,
            "contexto": factors.context_values(feats),
            "estadisticas": {
                "local": stats.team_stats(self.matches, hid, d, season, "L", names),
                "visitante": stats.team_stats(self.matches, aid, d, season, "V", names),
                "historial_directo": stats.head_to_head(self.matches, hid, aid, d, names),
            },
            "goleadores": {
                "local": self._scorers(hid, pred["expected_goals_home"], d.date(), lineup_ids.get("local")),
                "visitante": self._scorers(aid, pred["expected_goals_away"], d.date(), lineup_ids.get("visitante")),
            },
            "alineaciones": lineups or None,
            "cuotas_usadas": None if not odds else {
                k: _r((1 / v) / sum(1 / x for x in odds_t)) for k, v in zip(("local", "empate", "visitante"), odds_t)},
            "resultado_real": self._already_played(code, hid, aid, d),
            "avisos": self._warnings(code, d, feats, pred, lineups, req, filled),
            "modelos_entrenados_hasta": str(bundle.get("calibrated_until") or bundle.get("trained_until")),
            "version_modelo": bundle.get("version"),
        }
        # El pedido tal cual, para poder abrir el análisis guardado y repetirlo con otra alineación
        result["pedido"] = {k: req.get(k) for k in PEDIDO_GUARDADO if req.get(k) not in (None, [], {})}
        result["pedido"]["fecha"] = d.date().isoformat()
        if req.get("guardar", True):
            result["analisis_id"] = self._save(comp, hid, aid, d, req, result)
        else:
            result["analisis_id"] = None
        _release_memory()
        return result

    def _warnings(self, code: str, d: pd.Timestamp, feats: pd.DataFrame, pred: dict, lineups: dict, req: dict,
                  filled_next: list[str]) -> list[str]:
        out = []
        row = feats.iloc[0]
        m = self.matches[played_mask(self.matches)]
        for side, tid in (("local", int(row["home_team_id"])), ("visitante", int(row["away_team_id"]))):
            last = m.loc[(m["home_team_id"] == tid) | (m["away_team_id"] == tid), "date"].max()
            if pd.notna(last) and (d - last).days > 10:
                out.append(f"El último partido del equipo {side} en la base es del {last.date().isoformat()}: "
                           "si jugó después, ese partido no se cuenta (descanso, forma y tabla pueden "
                           "estar desactualizados).")
        if filled_next:
            out.append("No se conoce el próximo partido de cada equipo: para el riesgo de rotación se usa "
                       "un calendario típico.")
        if self.players.empty:
            out.append("Sin datos de jugadores todavía (FBref/Understat): no hay goleadores y la "
                       "alineación no se puede comprobar.")
        if lineups or req.get("bajas_local") or req.get("bajas_visitante"):
            out.append("La alineación y las bajas cambian los goleadores, pero no el 1X2: los modelos "
                       "se entrenaron sin datos de alineaciones.")
        if pred["corners"] is None:
            out.append("Esta competición no tiene datos de córners en la fuente.")
        if code in EUROPEAN_CODES:
            out.append("En la Champions y la Europa League no se usa Dixon-Coles (mezcla ligas de "
                       "distinto nivel); pesan más el Elo y la forma.")
        if not row.get("elo_is_clubelo", 0):
            out.append("Elo calculado con nuestros propios partidos (los datos de ClubElo todavía no se descargaron).")
        if not row.get("travel_known", 0) and not req.get("campo_neutral"):
            out.append("Sin coordenadas de estadios: la distancia de viaje queda vacía.")
        for side in ("home", "away"):
            if row.get(f"{side}_form5_n", 5) < 5:
                name = "local" if side == "home" else "visitante"
                out.append(f"El equipo {name} tiene pocos partidos recientes en la base: la predicción es menos segura.")
        return out

    def _save(self, comp: pd.Series, hid: int, aid: int, d: pd.Timestamp, req: dict, result: dict) -> int | None:
        lineup = {k: req.get(k) for k in ("alineacion_local", "alineacion_visitante", "bajas_local", "bajas_visitante")
                  if req.get(k)}
        with self.engine.begin() as conn:
            r = conn.execute(insert(db.analyses).values(
                competition_id=int(comp["id"]), home_team_id=hid, away_team_id=aid, match_date=d.date(),
                match_time=req.get("hora"), stadium=req.get("estadio"), neutral=int(bool(req.get("campo_neutral"))),
                lineup=lineup or None, result=result))
            return int(r.inserted_primary_key[0])

    def list_analyses(self, limit: int = 30) -> list[dict]:
        """Los partidos analizados, el más reciente primero. Si un partido se analizó varias veces
        (por ejemplo, otra vez con la alineación), queda solo la última."""
        t = db.analyses
        q = t.select().order_by(t.c.id.desc()).limit(max(limit * 5, 100))
        with self.engine.connect() as conn:
            rows = conn.execute(q).mappings().all()
        hoy = self.today
        out, vistos = [], set()
        for row in rows:
            r = row["result"] or {}
            p = r.get("partido") or {}
            clave = (p.get("competicion"), row["home_team_id"], row["away_team_id"], str(row["match_date"]))
            if not p or clave in vistos:
                continue
            vistos.add(clave)
            pedido = r.get("pedido") or {
                "competicion": p.get("competicion"), "equipo_local_id": row["home_team_id"],
                "equipo_visitante_id": row["away_team_id"], "fecha": p.get("fecha"), "hora": p.get("hora"),
                "estadio": p.get("estadio"), "campo_neutral": bool(p.get("campo_neutral")),
                **(row["lineup"] or {})}
            fecha = Date.fromisoformat(str(p.get("fecha"))[:10])
            out.append({
                "analisis_id": int(row["id"]),
                "creado": row["created_at"].isoformat() if row["created_at"] else None,
                "competicion": p.get("competicion"), "competicion_nombre": p.get("competicion_nombre"),
                "local": p.get("local"), "visitante": p.get("visitante"), "fecha": fecha.isoformat(),
                "hora": p.get("hora"), "ya_jugado": fecha < hoy,
                "con_alineacion": bool(pedido.get("alineacion_local") or pedido.get("alineacion_visitante")),
                "porcentajes": r.get("porcentajes") or stats.enteros_que_suman_100(r["probabilidades"]),
                "pedido": pedido,
            })
            if len(out) >= limit:
                break
        return out

    def delete_analysis(self, analysis_id: int) -> None:
        """Borra un análisis guardado y las otras versiones del mismo partido."""
        t = db.analyses
        with self.engine.begin() as conn:
            row = conn.execute(t.select().where(t.c.id == analysis_id)).mappings().first()
            if row is None:
                raise AnalysisError(f"No existe el análisis {analysis_id}.", status=404)
            conn.execute(t.delete().where((t.c.home_team_id == row["home_team_id"])
                                          & (t.c.away_team_id == row["away_team_id"])
                                          & (t.c.match_date == row["match_date"])
                                          & (t.c.competition_id == row["competition_id"])))

    def get_analysis(self, analysis_id: int) -> dict:
        with self.engine.connect() as conn:
            row = conn.execute(db.analyses.select().where(db.analyses.c.id == analysis_id)).mappings().first()
        if row is None:
            raise AnalysisError(f"No existe el análisis {analysis_id}.", status=404)
        out = dict(row["result"])
        out["analisis_id"] = analysis_id
        out["creado"] = row["created_at"].isoformat() if row["created_at"] else None
        return out

    def health(self) -> dict:
        played = self.matches[played_mask(self.matches)]
        return {
            "estado": "ok",
            "partidos": int(len(played)),
            "historia_desde": self.history_since,
            "ultimo_partido": played["date"].max().date().isoformat() if len(played) else None,
            "equipos": int(len(self.teams)),
            "competiciones": int(len(self.competitions)),
            "jugadores": int(self.players["player_id"].nunique()) if not self.players.empty else 0,
            "modelos_listos": self.models_ready(),
            "hoy": self.today.isoformat(),
        }
