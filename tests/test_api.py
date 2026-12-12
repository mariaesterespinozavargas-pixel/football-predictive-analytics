"""Pruebas de la API (Fase 4).

Casi todas usan una base pequeña inventada (6 equipos ingleses y un
partido de Champions) y no necesitan los modelos entrenados. La última
prueba analiza un partido de verdad con la base y los modelos completos;
se salta si esos archivos no están (por ejemplo, en una copia nueva del repo).
"""
from __future__ import annotations

import os
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import insert

from src import database as db
from src.api import main, stats
from src.api.factors import group_columns
from src.api.service import Analyzer
from src.models.predict import NEXT_COLS, fill_unknown_next
from tests.feature_data import synthetic_league

ROOT = Path(__file__).resolve().parents[1]
TODAY = date(2024, 11, 1)  # temporada 2024/25 de la liga inventada
NAMES = {1: "Arsenal", 2: "Liverpool", 3: "Chelsea", 4: "Man City", 5: "Ath Madrid FC", 6: "Tottenham",
         99: "Real Madrid"}


def make_db(path: Path, with_players: bool = False):
    engine = db.get_engine(f"sqlite:///{path / 'test.db'}")
    db.init_db(engine)
    m = synthetic_league()
    with engine.begin() as c:
        c.execute(insert(db.competitions), [
            {"id": 1, "code": "E0", "name": "Premier League", "country": "England", "level": 1,
             "calendar_year": 0, "source": "test"},
            {"id": 2, "code": "UCL", "name": "UEFA Champions League", "country": None, "level": 1,
             "calendar_year": 0, "source": "test"},
        ])
        c.execute(insert(db.teams), [{"id": i, "name": n, "country": "Spain" if i == 99 else "England"}
                                     for i, n in NAMES.items()])
        c.execute(insert(db.team_aliases), [
            {"team_id": 5, "alias": "Atlético Test", "source": "test", "method": "manual", "score": 100},
        ])
        cols = ["season", "date", "time", "round", "home_team_id", "away_team_id", "neutral", "status",
                "home_goals", "away_goals", "home_shots", "away_shots", "home_shots_target",
                "away_shots_target", "home_corners", "away_corners", "odds_home", "odds_draw", "odds_away",
                "source"]
        rows = []
        for r in m.to_dict("records"):
            row = {k: r[k] for k in cols}
            row["date"] = r["date"].date()
            row["competition_id"] = 1 if r["competition_code"] == "E0" else 2
            rows.append(row)
        c.execute(insert(db.matches), rows)
        if with_players:
            c.execute(insert(db.players), [
                {"id": 1, "name": "Bukayo Saka", "source": "test", "source_id": "1"},
                {"id": 2, "name": "Declan Rice", "source": "test", "source_id": "2"},
                {"id": 3, "name": "Gabriel Jesus", "source": "test", "source_id": "3"},
            ])
            c.execute(insert(db.player_season_stats), [
                {"player_id": 1, "team_id": 1, "competition_id": 1, "season": "2024/25", "position": "FW",
                 "minutes": 900, "goals": 5, "shots": 30, "source": "test"},
                {"player_id": 2, "team_id": 1, "competition_id": 1, "season": "2024/25", "position": "MF",
                 "minutes": 1000, "goals": 2, "shots": 12, "source": "test"},
                {"player_id": 3, "team_id": 1, "competition_id": 1, "season": "2024/25", "position": "FW",
                 "minutes": 300, "goals": 1, "shots": 8, "source": "test"},
            ])
    return engine


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("API_LAZY", "1")
    engine = make_db(tmp_path, with_players=True)
    analyzer = Analyzer(engine, models_file=tmp_path / "no_existe.pkl", today=TODAY)
    main.app.dependency_overrides[main.get_analyzer] = lambda: analyzer
    with TestClient(main.app) as c:
        yield c
    main.app.dependency_overrides.clear()


def test_salud(client):
    r = client.get("/salud").json()
    assert r["estado"] == "ok"
    assert r["partidos"] == 31  # 30 de liga + 1 de Champions
    assert r["modelos_listos"] is False
    assert r["jugadores"] == 3


def test_competiciones(client):
    comps = {c["codigo"]: c for c in client.get("/competiciones").json()}
    assert set(comps) == {"E0", "UCL"}
    assert comps["E0"]["temporada_vigente"] == "2024/25"
    assert comps["UCL"]["pais"] is None
    assert comps["E0"]["tiene_corners"] is True


def test_equipos_de_la_temporada(client):
    r = client.get("/equipos", params={"competicion": "E0"}).json()
    assert r["temporada"] == "2024/25"
    assert {e["id"] for e in r["equipos"]} == {1, 2, 3, 4, 5, 6}


def test_busqueda_con_alias_y_sin_tildes(client):
    r = client.get("/equipos", params={"competicion": "E0", "buscar": "atletico"}).json()
    assert r["equipos"][0]["id"] == 5
    assert "Atlético Test" in r["equipos"][0]["otros_nombres"]


def test_nombres_en_espanol_y_busqueda_en_los_dos_idiomas(tmp_path, monkeypatch):
    from src import nombres_es
    monkeypatch.setenv("API_LAZY", "1")
    monkeypatch.setattr(nombres_es, "_equipos", lambda: {("Tottenham", "England"): "Tottenham Hotspur (prueba)"})
    analyzer = Analyzer(make_db(tmp_path), models_file=tmp_path / "no_existe.pkl", today=TODAY)
    comps = {c["codigo"]: c for c in analyzer.list_competitions()}
    assert comps["UCL"]["nombre"] == "Liga de Campeones de la UEFA"
    assert comps["UCL"]["nombre_en"] == "UEFA Champions League"
    assert comps["E0"]["pais"] == "Inglaterra" and comps["E0"]["pais_en"] == "England"
    for texto in ("hotspur prueba", "tottenham"):  # en español y en el nombre original
        r = analyzer.list_teams("E0", texto)["equipos"]
        assert r[0]["id"] == 6
        assert r[0]["nombre"] == "Tottenham Hotspur (prueba)" and r[0]["nombre_en"] == "Tottenham"


def test_lista_y_borra_analisis_guardados(client, monkeypatch):
    from src.api.service import Analyzer as A
    resultado = {"partido": {"competicion": "E0", "competicion_nombre": "Premier League",
                             "local": {"id": 1, "nombre": "Arsenal"}, "visitante": {"id": 2, "nombre": "Liverpool"},
                             "fecha": "2024-11-09", "hora": "17:30", "estadio": None, "campo_neutral": False},
                 "probabilidades": {"local": .5, "empate": .25, "visitante": .25}}
    a = main.app.dependency_overrides[main.get_analyzer]()
    comp = pd.Series({"id": 1})
    d = pd.Timestamp("2024-11-09")
    primero = a._save(comp, 1, 2, d, {}, {**resultado, "pedido": {"competicion": "E0", "fecha": "2024-11-09"}})
    segundo = a._save(comp, 1, 2, d, {"alineacion_local": ["Saka"]},
                      {**resultado, "pedido": {"competicion": "E0", "fecha": "2024-11-09",
                                               "alineacion_local": ["Saka"]}})
    lista = client.get("/analisis").json()
    assert [g["analisis_id"] for g in lista] == [segundo]  # el mismo partido aparece una vez, el último
    assert lista[0]["con_alineacion"] is True and lista[0]["porcentajes"]["local"] == 50
    assert lista[0]["pedido"]["alineacion_local"] == ["Saka"]
    assert client.delete(f"/analisis/{segundo}").status_code == 204
    assert client.get("/analisis").json() == []  # se borran todas las versiones del partido
    assert client.get(f"/analisis/{primero}").status_code == 404


def test_competicion_inexistente(client):
    r = client.get("/equipos", params={"competicion": "XX"})
    assert r.status_code == 404
    assert "XX" in r.json()["detail"]


def test_plantilla_ordenada_por_minutos(client):
    r = client.get("/equipos/1/plantilla", params={"fecha": "2024-11-10"}).json()
    assert [j["nombre"] for j in r["jugadores"]] == ["Declan Rice", "Bukayo Saka", "Gabriel Jesus"]
    assert client.get("/equipos/2/plantilla").json()["jugadores"] == []


def test_alineacion_empareja_nombres(client):
    r = client.post("/alineacion", json={"equipo_local_id": 1, "equipo_visitante_id": 2,
                                         "fecha": "2024-11-10", "local": ["Saka", "D. Rice", "Zzzz"],
                                         "visitante": ["Salah"]}).json()
    local = r["local"]["jugadores"]
    assert local[0]["jugador"] == "Bukayo Saka"
    assert local[1]["jugador"] == "Declan Rice"
    assert local[2]["jugador"] is None and local[2]["dudoso"] is True
    assert r["visitante"]["plantilla_disponible"] is False
    assert r["visitante"]["jugadores"][0]["escrito"] == "Salah"


def test_analizar_valida_el_pedido(client):
    base = {"competicion": "E0", "equipo_local_id": 1, "equipo_visitante_id": 2, "fecha": "2024-11-10"}
    assert client.post("/analizar", json={**base, "equipo_visitante_id": 1}).status_code == 422
    assert client.post("/analizar", json={**base, "hora": "25:00"}).status_code == 422
    r = client.post("/analizar", json={**base, "fecha": "2025-08-20"})
    assert r.status_code == 422 and "temporada vigente" in r.json()["detail"]
    r = client.post("/analizar", json={**base, "equipo_visitante_id": 99})
    assert r.status_code == 422 and "Spain" in r.json()["detail"]
    # Todo bien, pero sin modelos entrenados: 503 con un mensaje claro
    r = client.post("/analizar", json=base)
    assert r.status_code == 503 and "train_models" in r.json()["detail"]


def test_analisis_inexistente(client):
    assert client.get("/analisis/123").status_code == 404


def test_estadisticas_solo_usan_el_pasado():
    m = synthetic_league()
    cut = m["date"].sort_values().iloc[15]
    s = stats.team_stats(m, 1, cut, "2024/25", "L", NAMES)
    assert all(pd.Timestamp(p["fecha"]) < cut for p in s["ultimos_partidos"])
    assert s["ultimos_10"]["partidos"] == len(s["ultimos_partidos"]) <= 10
    h = stats.head_to_head(m, 1, 2, m["date"].max() + pd.Timedelta(days=1), NAMES)
    assert h["victorias_equipo_local"] + h["empates"] + h["victorias_equipo_visitante"] == 2


def test_grupos_de_factores():
    g = group_columns(["home_days_rest", "away_elo", "h2h_n", "home_form5_ppg", "market_p_home",
                       "travel_km", "kickoff_hour", "home_rotation_risk", "algo_nuevo"])
    assert g["Descanso"] == ["home_days_rest"]
    assert g["Fuerza de los equipos"] == ["away_elo"]
    assert g["Cuotas del partido"] == ["market_p_home"]
    assert g["Otros"] == ["algo_nuevo"]


def test_proximo_partido_desconocido_usa_valor_tipico():
    medians = pd.Series({f"{s}_{c}": v for s in ("home", "away")
                         for c, v in zip(NEXT_COLS, (7.0, 0.0, 0.0, 1.0))})
    feats = pd.DataFrame([{"home_next_known": 0, "home_days_to_next": np.nan,
                           "away_next_known": 1, "away_days_to_next": 3.0}])
    assert fill_unknown_next(feats, medians) == ["home"]
    assert feats["home_days_to_next"].iloc[0] == 7.0 and feats["home_next_known"].iloc[0] == 1.0
    assert feats["away_days_to_next"].iloc[0] == 3.0  # el conocido no se toca


REAL_DB = ROOT / "data" / "futbol.db"
REAL_MODELS = ROOT / "models" / "modelos.pkl"


@pytest.mark.skipif(not (REAL_DB.exists() and REAL_MODELS.exists()),
                    reason="hace falta la base completa y models/modelos.pkl")
def test_analisis_real_de_punta_a_punta(monkeypatch):
    monkeypatch.setenv("API_LAZY", "1")
    analyzer = Analyzer(db.get_engine(f"sqlite:///{REAL_DB}"), models_file=REAL_MODELS)
    teams = analyzer.list_teams("E0", "arsenal")["equipos"]
    rival = analyzer.list_teams("E0", "chelsea")["equipos"]
    last = analyzer.matches["date"].max()
    req = {"competicion": "E0", "equipo_local_id": teams[0]["id"], "equipo_visitante_id": rival[0]["id"],
           "fecha": (last + pd.Timedelta(days=1)).date(), "hora": "20:00", "simulaciones": 2000,
           "guardar": False}
    if analyzer.current_season("E0") != analyzer.matches.loc[analyzer.matches["date"] == last, "season"].iloc[0]:
        pytest.skip("la base no tiene partidos de la temporada vigente")
    r = analyzer.analyze(req)
    p = r["probabilidades"]
    assert abs(p["local"] + p["empate"] + p["visitante"] - 1) < 1e-3
    assert sum(r["porcentajes"].values()) == 100
    assert r["confianza"]["nivel"] in ("alta", "media", "baja")
    assert r["modelo"] == "ensamble_sin_cuotas"
    assert len(r["mapa_marcadores"]) == 6 and len(r["factores"]) >= 10
    low, high = r["rango_90"]["local"]
    assert low - 1e-3 <= p["local"] <= high + 1e-3
    # Con cuotas se usa el otro ensamble
    r2 = analyzer.analyze({**req, "cuotas": {"local": 2.0, "empate": 3.5, "visitante": 3.8}})
    assert r2["modelo"] == "ensamble_con_cuotas"
    assert abs(sum(r2["cuotas_usadas"].values()) - 1) < 1e-3
