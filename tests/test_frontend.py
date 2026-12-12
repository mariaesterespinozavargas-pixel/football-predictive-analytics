"""Pruebas de la interfaz (Fase 5).

No necesitan la base ni los modelos: usan una respuesta real de /analizar
guardada en tests/fixtures/analisis_ejemplo.json (Arsenal - Liverpool) y un
cliente falso en lugar de la API.
"""
from __future__ import annotations

import copy
import json
from datetime import date
from pathlib import Path

import httpx
import plotly.graph_objects as go
import pytest
from streamlit.testing.v1 import AppTest

from frontend import charts, formato
from frontend.api_client import ApiError, Cliente

ROOT = Path(__file__).resolve().parents[1]
EJEMPLO = json.loads((ROOT / "tests" / "fixtures" / "analisis_ejemplo.json").read_text(encoding="utf-8"))
NOMBRES = ("Arsenal", "Liverpool")


# ---------------------------------------------------------------- formato
def test_porcentajes_y_numeros_con_coma():
    assert formato.pct(0.5332) == "53 %"
    assert formato.pct(0.1081, 1) == "10,8 %"
    assert formato.num(1.92, 2) == "1,92"
    assert formato.puntos(4) == "+4,0"
    assert formato.puntos(-1.25) == "−1,2"
    assert formato.pct(None) == "—"


def test_fechas_en_espanol():
    assert formato.fecha_larga("2026-12-20") == "domingo 20 de diciembre de 2026"
    assert formato.fecha_corta(date(2026, 1, 8)) == "08/01/26"


def test_rango_de_temporada():
    assert formato.rango_temporada("2026/27") == (date(2026, 7, 1), date(2027, 6, 30))
    assert formato.rango_temporada("2026") == (date(2026, 1, 1), date(2026, 12, 31))
    assert formato.fecha_por_defecto("2026/27", date(2026, 12, 11)) == date(2026, 12, 11)
    assert formato.fecha_por_defecto("2025", date(2026, 3, 1)) == date(2025, 12, 31)


def test_etiqueta_de_equipo_agrega_nombre_conocido():
    assert formato.etiqueta_equipo({"nombre": "Ath Madrid", "otros_nombres": ["Atlético Madrid"]}) \
        == "Ath Madrid · Atlético Madrid"
    # Si el alias solo agrega "FC" o tildes, no se repite
    assert formato.etiqueta_equipo({"nombre": "Arsenal", "otros_nombres": ["Arsenal FC"]}) == "Arsenal"
    assert formato.etiqueta_equipo({"nombre": "Malaga", "otros_nombres": ["Málaga CF"]}) == "Malaga"


def test_goles_totales_suma_el_mapa():
    dist = formato.goles_totales(EJEMPLO["mapa_marcadores"])
    assert len(dist) == 11
    assert sum(dist) == pytest.approx(sum(map(sum, EJEMPLO["mapa_marcadores"])))
    # Más de 2,5 goles calculado desde el mapa ≈ el que da la API
    assert sum(dist[3:]) == pytest.approx(EJEMPLO["mercados"]["mas_de_2_5_goles"], abs=0.02)


def test_nombres_de_alineacion():
    texto = "1. Raya\nWhite, Saliba;  Gabriel\n\n- Saka"
    assert formato.lineas_a_nombres(texto) == ["Raya", "White", "Saliba", "Gabriel", "Saka"]
    assert len(formato.lineas_a_nombres("\n".join(f"J{i}x" for i in range(15)))) == 11


# ---------------------------------------------------------------- gráficos
def test_graficos_se_construyen_con_la_respuesta_real():
    a = EJEMPLO
    est = a["estadisticas"]
    figuras = [
        charts.barra_tres(a["probabilidades"], NOMBRES),
        charts.rangos(a["probabilidades"], a["rango_90"], NOMBRES),
        charts.mapa_marcadores(a["mapa_marcadores"], NOMBRES, a["marcador_mas_probable"]["marcador"]),
        charts.distribucion_goles(a["mapa_marcadores"], a["mercados"]["mas_de_2_5_goles"]),
        charts.forma(est["local"]["ultimos_partidos"], est["visitante"]["ultimos_partidos"], NOMBRES),
        charts.comparacion(est["local"]["temporada"], est["visitante"]["temporada"], NOMBRES),
        charts.corners(a["corners"], NOMBRES),
        charts.factores(a["factores"], NOMBRES),
    ]
    for f in figuras:
        assert isinstance(f, go.Figure)
        assert len(f.data) >= 1
        f.to_json()  # que se pueda serializar para el navegador


def test_barra_1x2_respeta_colores_y_orden():
    f = charts.barra_tres(EJEMPLO["probabilidades"], NOMBRES)
    assert [t.name for t in f.data] == ["Arsenal", "Empate", "Liverpool"]
    assert f.data[0].marker.color == charts.T.LOCAL
    assert f.data[2].marker.color == charts.T.VISITANTE
    assert sum(t.x[0] for t in f.data) == pytest.approx(1.0)


def test_mapa_marca_el_marcador_mas_probable():
    f = charts.mapa_marcadores(EJEMPLO["mapa_marcadores"], NOMBRES, "2-1")
    rect = [s for s in f.layout.shapes if s.type == "rect"]
    assert len(rect) == 1
    assert (rect[0].x0, rect[0].y0) == (0.5, 1.5)  # columna = goles del visitante, fila = del local


def test_forma_acumula_puntos():
    partidos = [{"fecha": f"2026-10-{d:02d}", "condicion": "L", "rival": "X", "goles_a_favor": gf,
                 "goles_en_contra": gc, "resultado": r, "competicion": "E0"}
                for d, gf, gc, r in [(1, 2, 0, "G"), (8, 1, 1, "E"), (15, 0, 1, "P"), (22, 3, 1, "G")]]
    f = charts.forma(partidos, [], NOMBRES)
    assert list(f.data[0].y) == [3, 4, 4, 7]
    assert list(f.data[0].x) == [7, 8, 9, 10]  # el último partido siempre a la derecha


def test_factores_inclinacion_y_sin_datos():
    lista = [
        {"factor": "A", "descripcion": "", "impacto_local": 4, "impacto_empate": -1, "impacto_visitante": -3,
         "sin_datos": False},
        {"factor": "B", "descripcion": "", "impacto_local": -2, "impacto_empate": 0, "impacto_visitante": 2,
         "sin_datos": False},
        {"factor": "C", "descripcion": "", "impacto_local": 0, "impacto_empate": 0, "impacto_visitante": 0,
         "sin_datos": True},
    ]
    f = charts.factores(lista, NOMBRES)
    assert list(f.data[0].y) == ["B", "A"]  # el más grande arriba; C (sin datos) no se dibuja
    assert list(f.data[0].x) == [-4, 7]


# ---------------------------------------------------------------- cliente
def _cliente_con(respuesta: httpx.Response) -> Cliente:
    class Falso:
        def get(self, *a, **k):
            return respuesta

        post = get

    return Cliente(http=Falso())


def test_cliente_muestra_el_mensaje_de_la_api():
    r = httpx.Response(422, json={"detail": "La fecha está fuera de la temporada vigente."})
    with pytest.raises(ApiError) as e:
        _cliente_con(r).analizar({})
    assert e.value.mensaje == "La fecha está fuera de la temporada vigente."
    assert e.value.estado == 422


def test_cliente_resume_errores_de_validacion():
    r = httpx.Response(422, json={"detail": [
        {"loc": ["body", "hora"], "msg": "String should match pattern"},
        {"loc": ["body"], "msg": "Value error, El equipo local y el visitante no pueden ser el mismo."},
    ]})
    with pytest.raises(ApiError) as e:
        _cliente_con(r).analizar({})
    assert "hora: String should match pattern" in e.value.mensaje
    assert "no pueden ser el mismo" in e.value.mensaje
    assert "Value error" not in e.value.mensaje


def test_cliente_espera_a_que_la_api_despierte(monkeypatch):
    """Render apaga la API gratuita sin visitas: al despertar responde 502/503 un rato."""
    import frontend.api_client as ac

    monkeypatch.setattr(ac.time, "sleep", lambda s: None)
    respuestas = [httpx.Response(503), httpx.Response(502), httpx.Response(200, json={"estado": "ok"})]

    class Despertando:
        def get(self, *a, **k):
            return respuestas.pop(0)

    assert Cliente(http=Despertando()).salud_esperando() == {"estado": "ok"}
    assert respuestas == []


def test_cliente_no_reintenta_errores_de_verdad(monkeypatch):
    import frontend.api_client as ac

    monkeypatch.setattr(ac.time, "sleep", lambda s: None)
    with pytest.raises(ApiError):
        _cliente_con(httpx.Response(500, json={"detail": "fallo"})).salud_esperando()


# ---------------------------------------------------------------- la app entera
COMPETICIONES = [{"codigo": "E0", "nombre": "Premier League", "pais": "England", "nivel": 1,
                  "temporada_vigente": "2026/27", "partidos_jugados_temporada": 150,
                  "ultimo_partido": "2026-12-09", "tiene_corners": True, "tiene_cuotas": True}]
EQUIPOS = {"competicion": "E0", "temporada": "2026/27", "aviso": None, "equipos": [
    {"id": 785, "nombre": "Arsenal", "pais": "England", "otros_nombres": ["Arsenal FC"], "coincidencia": None},
    {"id": 879, "nombre": "Liverpool", "pais": "England", "otros_nombres": [], "coincidencia": None},
]}


class ClienteFalso:
    """Responde como la API, sin base ni modelos. Guarda lo que se le pidió."""

    pedidos: list[dict] = []
    respuesta: dict = EJEMPLO
    guardados_lista: list[dict] = []
    borrados: list[int] = []

    def salud(self):
        return {"estado": "ok", "partidos": 232336, "ultimo_partido": "2026-12-09", "equipos": 1250,
                "competiciones": 40, "jugadores": 0, "modelos_listos": True, "hoy": "2026-12-11",
                "ia": {"disponible": False, "proveedor": None,
                       "motivo": "Falta la clave de Gemini (variable de entorno GEMINI_API_KEY)."}}

    def competiciones(self):
        return COMPETICIONES

    def equipos(self, competicion, buscar=None, limite=500):
        if buscar:
            hallados = [e for e in EQUIPOS["equipos"] if formato.sin_tildes(buscar) in e["nombre"].lower()]
            return {**EQUIPOS, "equipos": hallados[:limite]}
        return EQUIPOS

    def analizar(self, pedido):
        ClienteFalso.pedidos.append(pedido)
        return ClienteFalso.respuesta

    def guardados(self, limite=30):
        return ClienteFalso.guardados_lista

    def analisis(self, analisis_id):
        return {**ClienteFalso.respuesta, "analisis_id": analisis_id}

    def borrar_analisis(self, analisis_id):
        ClienteFalso.borrados.append(analisis_id)

    def chat(self, pregunta, analisis_id=None):
        ClienteFalso.pedidos.append({"pregunta": pregunta, "analisis_id": analisis_id})
        return {"respuesta": "Arsenal ganó 3 de sus últimos 5 partidos.", "consulta": "forma",
                "argumentos": {"equipo": "Arsenal"}, "datos": {"equipo": "Arsenal", "victorias": 3},
                "metodo": "reglas", "avisos": []}


@pytest.fixture
def app(monkeypatch):
    monkeypatch.setattr(Cliente, "desde_entorno", classmethod(lambda cls: ClienteFalso()))
    ClienteFalso.pedidos = []
    ClienteFalso.respuesta = EJEMPLO
    ClienteFalso.guardados_lista = []
    ClienteFalso.borrados = []
    at = AppTest.from_file(str(ROOT / "frontend" / "app.py"), default_timeout=60)
    at.run()
    return at


def _armar_partido(at: AppTest) -> AppTest:
    at.selectbox(key="competicion").set_value("E0").run()
    at.selectbox(key="local_E0").set_value("Arsenal").run()
    at.selectbox(key="visitante_E0").set_value("Liverpool").run()
    return at


def test_la_app_arranca_sin_errores(app):
    assert not app.exception
    assert any("Elige un partido" in m.value for m in app.markdown)


def test_flujo_completo_hasta_las_pestanas(app):
    at = _armar_partido(app)
    assert not at.exception
    boton = next(b for b in at.button if b.label == "Analizar partido")
    boton.click().run()
    assert not at.exception
    pedido = ClienteFalso.pedidos[-1]
    assert pedido["competicion"] == "E0"
    assert (pedido["equipo_local_id"], pedido["equipo_visitante_id"]) == (785, 879)
    assert pedido["fecha"] == "2026-12-11"
    assert "cuotas" not in pedido and "hora" not in pedido
    assert [t.label for t in at.tabs] == ["Resumen", "Estadísticas y gráficos", "Jugadores", "Factores", "Chat"]
    textos = " ".join(m.value for m in at.markdown)
    assert "Todavía no hay datos de jugadores" in textos  # se dice, no se inventa
    assert "53 %" in textos  # probabilidad local del ejemplo


def test_texto_libre_se_busca_con_la_api():
    from frontend.secciones.formulario import buscar_equipo

    assert buscar_equipo(ClienteFalso(), "E0", "LIVERPOOL")["id"] == 879
    assert buscar_equipo(ClienteFalso(), "E0", "Real Madrid") is None


def test_liga_sin_corners_lo_dice(app):
    ClienteFalso.respuesta = {**copy.deepcopy(EJEMPLO), "corners": None}
    at = _armar_partido(app)
    next(b for b in at.button if b.label == "Analizar partido").click().run()
    assert not at.exception
    assert any("no tiene datos de córners" in m.value for m in at.markdown)


# ---------------------------------------------------------------- Fase 6
def test_chat_pregunta_y_muestra_los_datos(app):
    at = _armar_partido(app)
    next(b for b in at.button if b.label == "Analizar partido").click().run()
    textos = " ".join(c.value for c in at.caption)
    assert "GEMINI_API_KEY" in textos  # dice por qué no hay IA
    at.chat_input[0].set_value("¿Cómo viene el Arsenal?").run()
    assert not at.exception
    assert ClienteFalso.pedidos[-1]["pregunta"] == "¿Cómo viene el Arsenal?"
    assert len(at.chat_message) == 2
    assert "ganó 3" in at.chat_message[1].markdown[0].value
    assert any('"victorias": 3' in c.value for c in at.code)  # los datos usados, a la vista


def test_cliente_envia_la_captura_en_base64():
    enviado = {}

    class Falso:
        def post(self, ruta, json=None, **k):
            enviado.update(ruta=ruta, cuerpo=json)
            return httpx.Response(200, json={"ok": True})

    Cliente(http=Falso()).captura(1, 2, b"\x89PNG", "image/png", date(2026, 12, 20))
    assert enviado["ruta"] == "/alineacion/captura"
    assert enviado["cuerpo"]["imagen_base64"] == "iVBORw=="
    assert enviado["cuerpo"]["fecha"] == "2026-12-20"


def test_tabla_de_revision_marca_dudosos():
    from frontend.secciones.formulario import tabla_revision

    t = tabla_revision({"jugadores": [
        {"escrito": "Saka", "jugador": "Bukayo Saka", "coincidencia": 95, "dudoso": False},
        {"escrito": "Zzz", "jugador": None, "coincidencia": None, "dudoso": True}]})
    assert list(t["Revisar"]) == ["", "⚠"]
    assert list(t["En la plantilla"]) == ["Bukayo Saka", "—"]


def test_porcentajes_enteros_suman_100():
    from src.api.stats import enteros_que_suman_100 as api_version
    casos = [{"local": .6426, "empate": .2155, "visitante": .1419},  # 64+22+14 (antes 101)
             {"local": 1 / 3, "empate": 1 / 3, "visitante": 1 / 3},
             {"local": .995, "empate": .004, "visitante": .001}]
    for c in casos:
        r = formato.enteros_que_suman_100(c)
        assert sum(r.values()) == 100
        assert r == api_version(c)
    assert formato.enteros_que_suman_100(casos[0]) == {"local": 64, "empate": 22, "visitante": 14}


def test_nombres_en_espanol_primero():
    from src import nombres_es
    assert nombres_es.equipo("Bayern Munich", "Germany") == "Bayern de Múnich"
    assert nombres_es.equipo("Arsenal", "England") == "Arsenal"  # sin traducción, queda igual
    assert nombres_es.pais("Germany") == "Alemania"
    assert nombres_es.competicion("UCL", "UEFA Champions League") == "Liga de Campeones de la UEFA"
    assert formato.etiqueta_equipo({"nombre": "Bayern de Múnich", "nombre_en": "Bayern Munich"}) \
        == "Bayern de Múnich (Bayern Munich)"
    assert formato.etiqueta_competicion({"nombre": "Liga de Campeones de la UEFA",
                                         "nombre_en": "UEFA Champions League"}) \
        == "Liga de Campeones de la UEFA (UEFA Champions League)"
    assert formato.etiqueta_competicion({"nombre": "Premier League", "nombre_en": "Premier League",
                                         "pais": "Inglaterra", "pais_en": "England"}) \
        == "Premier League · Inglaterra (England)"


# ---------------------------------------------------------------- partidos guardados
GUARDADO = {"analisis_id": 7, "creado": "2026-12-11T22:00:00", "competicion": "E0",
            "competicion_nombre": "Premier League", "local": {"id": 785, "nombre": "Arsenal"},
            "visitante": {"id": 879, "nombre": "Liverpool"}, "fecha": "2026-12-20", "hora": "17:30",
            "ya_jugado": False, "con_alineacion": False,
            "porcentajes": {"local": 53, "empate": 25, "visitante": 22},
            "pedido": {"competicion": "E0", "equipo_local_id": 785, "equipo_visitante_id": 879,
                       "fecha": "2026-12-20", "hora": "17:30", "estadio": "Emirates Stadium",
                       "cuotas": {"local": 2.1, "empate": 3.4, "visitante": 3.5}}}


def test_abrir_un_partido_guardado_rellena_todo_y_se_puede_reanalizar(monkeypatch):
    monkeypatch.setattr(Cliente, "desde_entorno", classmethod(lambda cls: ClienteFalso()))
    ClienteFalso.pedidos, ClienteFalso.respuesta = [], EJEMPLO
    ClienteFalso.guardados_lista, ClienteFalso.borrados = [GUARDADO], []
    at = AppTest.from_file(str(ROOT / "frontend" / "app.py"), default_timeout=60)
    at.run()
    at.selectbox(key="guardado_sel").set_value(7).run()
    at.button(key="abrir_guardado").click().run()
    assert not at.exception
    assert at.session_state["competicion"] == "E0"
    assert at.session_state["estadio"] == "Emirates Stadium"
    assert at.session_state["cuota_local"] == 2.1
    assert [t.label for t in at.tabs][0] == "Resumen"  # se ve el último análisis
    # Solo falta la alineación: se escribe y se vuelve a analizar con todo lo demás igual
    at.text_area(key="xi_local").set_value("Saka\nRice").run()
    next(b for b in at.button if b.label == "Analizar partido").click().run()
    pedido = ClienteFalso.pedidos[-1]
    assert (pedido["equipo_local_id"], pedido["equipo_visitante_id"]) == (785, 879)
    assert pedido["fecha"] == "2026-12-20" and pedido["hora"] == "17:30"
    assert pedido["estadio"] == "Emirates Stadium"
    assert pedido["cuotas"] == {"local": 2.1, "empate": 3.4, "visitante": 3.5}
    assert pedido["alineacion_local"] == ["Saka", "Rice"]


def test_etiqueta_de_partido_guardado():
    assert formato.etiqueta_guardado({**GUARDADO, "con_alineacion": True}) == \
        "dom 20/12 · Arsenal – Liverpool · Premier League (con alineación)"
