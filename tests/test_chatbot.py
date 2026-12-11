"""Pruebas del chat (Fase 6).

Usan la liga inventada de tests/test_api.py. Gemini se reemplaza por un
proveedor falso: las pruebas no necesitan clave ni internet.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from src import llm
from src.api import main
from src.api.service import Analyzer
from src.chatbot import Chatbot, cifras_respaldadas, redactar, tabla_liga
from src.features.data import played_mask
from tests.test_api import TODAY, make_db

ROOT = Path(__file__).resolve().parents[1]
EJEMPLO = json.loads((ROOT / "tests" / "fixtures" / "analisis_ejemplo.json").read_text(encoding="utf-8"))


class IAFalsa:
    """Hace de Gemini: devuelve lo que se le indique y guarda lo que recibió."""

    nombre = "gemini"

    def __init__(self, eleccion: dict | Exception, redaccion: str | Exception = "Respuesta."):
        self.eleccion, self.redaccion, self.prompts = eleccion, redaccion, []

    def json(self, prompt, sistema=None, imagen=None, mime="image/png"):
        self.prompts.append(prompt)
        if isinstance(self.eleccion, Exception):
            raise self.eleccion
        return self.eleccion

    def texto(self, prompt, sistema=None):
        self.prompts.append(prompt)
        if isinstance(self.redaccion, Exception):
            raise self.redaccion
        return self.redaccion


@pytest.fixture
def analyzer(tmp_path):
    return Analyzer(make_db(tmp_path, with_players=True), models_file=tmp_path / "no.pkl", today=TODAY)


def _analisis_de_prueba() -> dict:
    """El análisis guardado de ejemplo, pero con equipos de la liga inventada (Arsenal 1 - Liverpool 2)."""
    a = copy.deepcopy(EJEMPLO)
    a["partido"]["local"] = {"id": 1, "nombre": "Arsenal"}
    a["partido"]["visitante"] = {"id": 2, "nombre": "Liverpool"}
    return a


# ---------------------------------------------------------------- equipos
def test_encuentra_equipos_por_nombre_alias_y_apodo(analyzer):
    bot = Chatbot(analyzer)
    assert bot.equipos_en("¿Cómo viene el Arsenal?") == [1]
    assert bot.equipos_en("historial City contra Liverpool") == [4, 2]  # "City" es un apodo de Man City
    assert bot.equipos_en("partido del atletico test") == [5]          # alias de la base, sin tildes
    assert bot.equipos_en("¿cuántos goles hizo?") == []
    assert bot.buscar_equipo("Tottenhm") == 6                         # con una letra de menos


# ---------------------------------------------------------------- consultas sin IA
def test_corners_de_local_salen_de_la_base(analyzer):
    r = Chatbot(analyzer).responder("¿Cuántos córners promedia el Arsenal de local esta temporada?")
    assert r["consulta"] == "temporada" and r["metodo"] == "reglas"
    assert r["argumentos"] == {"condicion": "local", "equipo": "Arsenal"}
    m = analyzer.matches
    casa = m[played_mask(m) & (m["home_team_id"] == 1) & (m["competition_code"] == "E0")]
    assert r["datos"]["partidos"] == len(casa)
    assert r["datos"]["corners_a_favor_por_partido"] == 5.0  # la liga inventada pone 5 córners al local
    assert "5 córners a favor" in r["respuesta"]


def test_forma_y_ultimos_10(analyzer):
    r = Chatbot(analyzer).responder("¿Cómo llega el Liverpool? últimos 10")
    assert r["consulta"] == "forma"
    d = r["datos"]
    assert d["partidos"] == 10
    assert d["victorias"] + d["empates"] + d["derrotas"] == 10
    assert len(d["partidos_detalle"]) == 10


def test_historial_entre_dos_equipos(analyzer):
    r = Chatbot(analyzer).responder("Arsenal vs Chelsea")
    assert r["consulta"] == "historial"
    d = r["datos"]
    assert d["partidos"] == 2  # liga a doble vuelta
    assert d["victorias_Arsenal"] + d["empates"] + d["victorias_Chelsea"] == 2


def test_tabla_de_la_liga(analyzer):
    r = Chatbot(analyzer).responder("¿En qué puesto va el Tottenham?")
    assert r["consulta"] == "clasificacion"
    m = analyzer.matches
    tabla = tabla_liga(m[played_mask(m) & (m["competition_code"] == "E0")])
    assert r["datos"]["posicion"] == int(tabla.loc[6, "pos"])
    assert r["datos"]["equipos_en_la_tabla"] == 6
    assert tabla["pts"].is_monotonic_decreasing


def test_goleadores_con_y_sin_datos(analyzer):
    bot = Chatbot(analyzer)
    r = bot.responder("goleadores del Arsenal")
    assert [g["jugador"] for g in r["datos"]["goleadores"]][:1] == ["Bukayo Saka"]
    sin = bot.responder("goleadores del Liverpool")
    assert "no puedo decir" in sin["respuesta"]  # lo dice en vez de inventar


def test_por_que_usa_el_analisis_en_pantalla(analyzer):
    r = Chatbot(analyzer).responder("¿Por qué el modelo le da más opciones al Arsenal?", _analisis_de_prueba())
    assert r["consulta"] == "factores"
    principal = r["datos"]["factores_principales"][0]
    assert principal["factor"] == "Fuerza de los equipos"
    assert principal["favorece_a"] == "Arsenal"
    assert "53 %" in r["respuesta"]


def test_sin_analisis_guardado_lo_dice(analyzer):
    r = Chatbot(analyzer).responder("¿qué predicción hay para Arsenal y Chelsea?")
    assert r["consulta"] == "ultimo_analisis"
    assert "No hay ningún análisis guardado" in r["respuesta"]


def test_pregunta_fuera_de_tema(analyzer):
    r = Chatbot(analyzer).responder("¿qué tiempo hace mañana?")
    assert r["consulta"] is None
    assert "Puedo responder" in r["respuesta"]


# ---------------------------------------------------------------- con IA (falsa)
def test_ia_elige_la_consulta_y_redacta(analyzer):
    ia = IAFalsa({"consulta": "temporada", "equipo": "Arsenal", "condicion": "local"},
                 "El Arsenal saca 5 córners por partido en casa.")
    r = Chatbot(analyzer, ia).responder("¿Y los córners del Arsenal en casa?")
    assert r["metodo"] == "gemini" and r["consulta"] == "temporada"
    assert r["respuesta"] == "El Arsenal saca 5 córners por partido en casa."
    assert '"corners_a_favor_por_partido": 5.0' in ia.prompts[-1]  # la IA recibe los datos reales


def test_cifra_inventada_por_la_ia_se_descarta(analyzer):
    ia = IAFalsa({"consulta": "temporada", "equipo": "Arsenal", "condicion": "local"},
                 "El Arsenal promedia 7,8 córners en casa.")
    r = Chatbot(analyzer, ia).responder("córners del Arsenal de local")
    assert "7,8" not in r["respuesta"]
    assert r["respuesta"] == redactar("temporada", r["datos"])
    assert any("no está en los datos" in a for a in r["avisos"])


def test_si_gemini_falla_responde_por_palabras_clave(analyzer):
    ia = IAFalsa(llm.LLMError("Se acabó el cupo gratuito de Gemini por ahora."))
    r = Chatbot(analyzer, ia).responder("historial Arsenal Chelsea")
    assert r["metodo"] == "reglas" and r["consulta"] == "historial"
    assert "cupo" in r["avisos"][0]


def test_equipo_que_no_existe(analyzer):
    ia = IAFalsa({"consulta": "forma", "equipo": "Bolívar"})
    r = Chatbot(analyzer, ia).responder("¿cómo viene Bolívar?")
    assert "No encontré el equipo «Bolívar»" in r["respuesta"]


def test_control_de_cifras():
    datos = {"probabilidad_local": 0.5332, "goles": 1.92, "fecha": "2026-12-20", "marcador": "1-1"}
    assert cifras_respaldadas("Le da un 53 % (53,3 %) y 1,92 goles el 20 de diciembre de 2026, 1-1.", datos)
    assert not cifras_respaldadas("Le da un 61 %.", datos)
    assert not cifras_respaldadas("Marca 1,95 goles.", datos)


# ---------------------------------------------------------------- API
@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("API_LAZY", "1")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    a = Analyzer(make_db(tmp_path, with_players=True), models_file=tmp_path / "no.pkl", today=TODAY)
    main.app.dependency_overrides[main.get_analyzer] = lambda: a
    main.app.dependency_overrides[main.get_chatbot] = lambda: Chatbot(a)
    with TestClient(main.app) as c:
        yield c
    main.app.dependency_overrides.clear()


def test_ruta_chat(client):
    r = client.post("/chat", json={"pregunta": "córners del Arsenal de local"})
    assert r.status_code == 200
    body = r.json()
    assert body["consulta"] == "temporada" and body["metodo"] == "reglas"
    assert body["datos"]["corners_a_favor_por_partido"] == 5.0
    assert client.post("/chat", json={"pregunta": ""}).status_code == 422


def test_salud_dice_que_falta_la_clave(client):
    ia = client.get("/salud").json()["ia"]
    assert ia["disponible"] is False
    assert "GEMINI_API_KEY" in ia["motivo"]


# ---------------------------------------------------------------- métricas y cuotas
def test_explica_una_metrica_con_las_cifras_del_proyecto(analyzer):
    r = Chatbot(analyzer).responder("¿Qué es el Log-Loss?")
    assert r["consulta"] == "metricas" and r["datos"]["metrica"] == "log_loss"
    assert "Más bajo es mejor" in r["respuesta"]
    assert "modelo sin cuotas" in r["respuesta"]  # cifra leída de reports/resultados_1x2.csv


def test_explica_todas_las_metricas_y_la_confianza(analyzer):
    r = Chatbot(analyzer).responder("explícame las métricas del modelo")
    assert r["consulta"] == "metricas" and r["datos"]["metrica"] == "todas"
    assert "Brier" in r["respuesta"] and "ECE" in r["respuesta"]
    r = Chatbot(analyzer).responder("¿qué significa la confianza?")
    assert r["datos"]["metrica"] == "confianza"


def test_explica_por_que_sigue_siendo_factores(analyzer):
    r = Chatbot(analyzer).responder("explica por qué gana el local", _analisis_de_prueba())
    assert r["consulta"] == "factores"


def test_cuota_justa_y_prudente_del_analisis(analyzer):
    r = Chatbot(analyzer).responder("¿Cuál sería una cuota justa para apostar?", _analisis_de_prueba())
    assert r["consulta"] == "cuota_justa"
    local = r["datos"]["cuotas"][0]
    assert local["cuota_justa"] == pytest.approx(1 / 0.5332, abs=0.01)  # 1,88
    assert local["cuota_prudente"] == pytest.approx(1 / 0.471, abs=0.01)  # 2,12: más exigente
    assert local["cuota_prudente"] > local["cuota_justa"]
    assert "no una recomendación" in r["respuesta"] and "18 años" in r["respuesta"]
    assert cifras_respaldadas(r["respuesta"], r["datos"])


def test_cuota_sin_analisis_lo_dice(analyzer):
    r = Chatbot(analyzer).responder("dame una cuota prudente")
    assert r["consulta"] == "cuota_justa"
    assert "Analiza" in r["respuesta"]


def test_pronostico_completo_con_goles_ambos_marcan_y_corners(analyzer):
    r = Chatbot(analyzer).responder("ármame una apuesta: quién gana, más de 1.5 o 2.5 goles, córners y si ambos "
                                    "anotarán", _analisis_de_prueba())
    assert r["consulta"] == "mercados"
    g = r["datos"]["goles"]
    assert 0 < g["mas_de_3_5"] < g["mas_de_2_5"] < g["mas_de_1_5"] < 1
    assert g["mas_de_2_5"] == 0.5863 and r["datos"]["corners"]["mas_de_9_5"] == 0.5298
    assert "más de 1,5" in r["respuesta"] and "Ambos marcan: sí" in r["respuesta"] and "Córners" in r["respuesta"]
    assert "no una apuesta armada" in r["respuesta"] and "18 años" in r["respuesta"]
    assert cifras_respaldadas(r["respuesta"], r["datos"])


def test_corners_del_partido_y_de_la_temporada(analyzer):
    bot = Chatbot(analyzer)
    assert bot.responder("¿cuántos córners habrá?", _analisis_de_prueba())["consulta"] == "mercados"
    assert bot.responder("¿cuántos córners promedia el Arsenal esta temporada?",
                         _analisis_de_prueba())["consulta"] == "temporada"
    assert bot.responder("dame la cuota de más de 2.5", _analisis_de_prueba())["consulta"] == "cuota_justa"
