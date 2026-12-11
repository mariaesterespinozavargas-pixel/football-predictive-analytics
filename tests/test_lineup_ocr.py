"""Pruebas de la lectura de capturas (Fase 6).

Gemini y EasyOCR se reemplazan por versiones falsas, así que corren sin
clave y sin instalar el OCR. La última prueba sí usa EasyOCR con una
captura dibujada aquí mismo; se salta si EasyOCR no está instalado.
"""
from __future__ import annotations

import base64
import io

import pytest
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw, ImageFont

from src import lineup_ocr as lo
from src import llm
from src.api import main
from src.api.service import Analyzer
from tests.test_api import TODAY, make_db
from tests.test_chatbot import IAFalsa

LOCAL = ["Arsenal", "Arsenal FC"]
VISITANTE = ["Liverpool"]


def _png(ancho: int = 400, alto: int = 800) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (ancho, alto), (30, 30, 30)).save(buf, format="PNG")
    return buf.getvalue()


def T(texto: str, x: float, y: float, c: float = 0.9) -> lo.Texto:
    return lo.Texto(texto, x, y, c)


# ---------------------------------------------------------------- limpieza
@pytest.mark.parametrize("crudo,limpio", [
    ("10 Pedri", "Pedri"), ("Saka 7", "Saka"), ("  Vini Jr. ", "Vini Jr"), ("4-3-3", ""), ("9", ""),
    ("Mac Allister", "Mac Allister"),
])
def test_limpiar_nombre(crudo, limpio):
    assert lo.limpiar_nombre(crudo) == limpio


def test_imagen_rota_o_vacia():
    with pytest.raises(lo.LecturaError, match="No se pudo abrir"):
        lo.revisar_imagen(b"esto no es una imagen")
    with pytest.raises(lo.LecturaError, match="vacía"):
        lo.revisar_imagen(b"")


# ---------------------------------------------------------------- reparto del OCR
def _captura_vertical() -> list[lo.Texto]:
    """Como la de Google en el celular: local arriba, visitante abajo, suplentes al final."""
    arriba = [T("1 Raya", .5, .10), T("Saliba", .3, .18), T("Gabriel", .7, .18), T("Rice", .5, .27),
              T("Saka 7", .2, .35), T("Havertz", .5, .35), T("Martinelli", .8, .35)]
    abajo = [T("Salah", .2, .60), T("Gravenberch 10 Mac Allister", .5, .60), T("van Dijk", .5, .72),
             T("Alisson", .5, .82)]
    ruido = [T("Arsenal", .1, .03), T("4-3-3", .8, .03), T("Liverpool", .1, .52), T("Titulares", .5, .01),
             T("Suplentes", .1, .88), T("Jorginho", .3, .92), T("Elliott", .6, .92)]
    return arriba + abajo + ruido


def test_reparte_por_mitad_y_corta_en_suplentes():
    r = lo.repartir_textos(_captura_vertical(), 400, 800, LOCAL, VISITANTE, [], [])
    assert r["local"] == ["Raya", "Saliba", "Gabriel", "Rice", "Saka", "Havertz", "Martinelli"]
    assert r["visitante"] == ["Salah", "Gravenberch", "Mac Allister", "van Dijk", "Alisson"]
    assert "Jorginho" not in r["local"] + r["visitante"]  # suplente
    assert any("Sin plantillas" in a for a in r["avisos"])


def test_encabezados_mandan_sobre_la_forma_de_la_imagen():
    # Captura ancha (escritorio) pero con el local a la DERECHA: lo dicen los encabezados.
    textos = [T("Liverpool", .2, .05), T("Arsenal", .8, .05), T("Salah", .2, .5), T("Saka", .8, .5)]
    r = lo.repartir_textos(textos, 1200, 600, LOCAL, VISITANTE, [], [])
    assert r["local"] == ["Saka"] and r["visitante"] == ["Salah"]


def test_con_plantilla_el_parecido_manda_y_filtra_ruido():
    textos = [T("Saka", .5, .2), T("Salah", .5, .3), T("Xyzzq Lmno", .5, .25)]  # Salah está "arriba"
    r = lo.repartir_textos(textos, 400, 800, LOCAL, VISITANTE, ["Bukayo Saka"], ["Mohamed Salah"])
    assert r["local"] == ["Saka"] and r["visitante"] == ["Salah"]


def test_nunca_mas_de_11_por_equipo():
    textos = [T(f"Jugador {chr(65 + i)}{chr(70 + i)}x", .5, .02 + i * .02, c=i / 20) for i in range(15)]
    r = lo.repartir_textos(textos, 400, 800, LOCAL, VISITANTE, [], [])
    assert len(r["local"]) == 11
    assert "Jugador AFx" not in r["local"]  # los de menor confianza quedan fuera


def test_avisa_si_la_captura_es_de_otro_partido():
    textos = [T("Real Madrid 4-3-3", .1, .03), T("Courtois", .5, .1), T("Barcelona", .1, .5), T("Pedri", .5, .6)]
    r = lo.repartir_textos(textos, 400, 800, LOCAL, VISITANTE, [], [], {"real madrid", "barcelona"})
    assert "parece ser de Real Madrid y Barcelona" in r["avisos"][0]
    assert r["local"] + r["visitante"] == ["Courtois", "Pedri"]


# ---------------------------------------------------------------- Gemini (falso)
def test_gemini_lee_y_acomoda_equipos_al_reves():
    ia = IAFalsa({"local": {"equipo_en_imagen": "Liverpool FC", "titulares": ["Salah", "9 Nunez"]},
                  "visitante": {"equipo_en_imagen": "Arsenal", "titulares": ["Saka"] * 1 + ["Rice"]},
                  "notas": None})
    r = lo.leer_captura(_png(), "image/png", LOCAL, VISITANTE, proveedor=ia)
    assert r["metodo"] == "gemini"
    assert r["local"] == ["Saka", "Rice"] and r["visitante"] == ["Salah", "Nunez"]
    assert any("orden contrario" in a for a in r["avisos"])
    assert "«Arsenal»" in ia.prompts[0]


def test_si_gemini_falla_usa_el_ocr():
    ia = IAFalsa(llm.LLMError("Se acabó el cupo gratuito de Gemini por ahora."))
    r = lo.leer_captura(_png(), "image/png", LOCAL, VISITANTE, proveedor=ia,
                        lector_ocr=lambda img, w, h: _captura_vertical())
    assert r["metodo"] == "ocr"
    assert "cupo" in r["avisos"][0]
    assert len(r["local"]) == 7


def test_sin_clave_ni_ocr_pide_escribir_a_mano(monkeypatch):
    monkeypatch.setattr(lo, "ocr_disponible", lambda: False)
    with pytest.raises(lo.LecturaError, match="Escribe los nombres a mano"):
        lo.leer_captura(_png(), "image/png", LOCAL, VISITANTE)


def test_cliente_gemini_con_respuesta_falsa():
    class Respuesta:
        text = '```json\n{"local": {"titulares": ["Saka"]}}\n```'

    class Modelos:
        def generate_content(self, **kw):
            return Respuesta()

    class ClienteFalso:
        models = Modelos()

    g = llm.Gemini("clave-falsa", cliente=ClienteFalso())
    assert g.json("hola", imagen=_png()) == {"local": {"titulares": ["Saka"]}}


def test_error_de_cupo_se_explica():
    class Error429(Exception):
        code = 429

    class Modelos:
        def generate_content(self, **kw):
            raise Error429()

    class ClienteFalso:
        models = Modelos()

    with pytest.raises(llm.LLMError, match="cupo gratuito"):
        llm.Gemini("x", cliente=ClienteFalso()).texto("hola")


def test_estado_ia_segun_variables(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("LLM_PROVIDER", raising=False)
    assert llm.estado_ia()["disponible"] is False
    assert llm.proveedor_desde_entorno() is None
    monkeypatch.setenv("GEMINI_API_KEY", "abc")
    assert llm.estado_ia() == {"disponible": True, "proveedor": "gemini", "motivo": None}
    monkeypatch.setenv("LLM_PROVIDER", "ninguno")
    assert llm.estado_ia()["disponible"] is False


# ---------------------------------------------------------------- API
@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("API_LAZY", "1")
    a = Analyzer(make_db(tmp_path, with_players=True), models_file=tmp_path / "no.pkl", today=TODAY)
    main.app.dependency_overrides[main.get_analyzer] = lambda: a
    with TestClient(main.app) as c:
        yield c
    main.app.dependency_overrides.clear()


def test_ruta_captura_empareja_con_la_plantilla(client):
    ia = IAFalsa({"local": {"equipo_en_imagen": "Arsenal", "titulares": ["Saka", "D. Rice"]},
                  "visitante": {"equipo_en_imagen": "Liverpool", "titulares": ["Salah"]}})
    main.app.dependency_overrides[main.get_llm] = lambda: ia
    r = client.post("/alineacion/captura", json={
        "equipo_local_id": 1, "equipo_visitante_id": 2, "fecha": "2024-11-10",
        "imagen_base64": base64.b64encode(_png()).decode()})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["metodo"] == "gemini"
    local = body["alineacion"]["local"]["jugadores"]
    assert [j["jugador"] for j in local] == ["Bukayo Saka", "Declan Rice"]
    assert body["alineacion"]["visitante"]["plantilla_disponible"] is False
    assert "Arsenal" in ia.prompts[0]


def test_ruta_captura_con_imagen_mala(client):
    main.app.dependency_overrides[main.get_llm] = lambda: None
    r = client.post("/alineacion/captura", json={"equipo_local_id": 1, "equipo_visitante_id": 2,
                                                 "imagen_base64": "no-es-base64!!"})
    assert r.status_code == 422
    assert "base64" in r.json()["detail"]


# ---------------------------------------------------------------- EasyOCR de verdad
def _dibujar_captura() -> bytes:
    im = Image.new("RGB", (720, 1300), (32, 33, 36))
    d = ImageDraw.Draw(im)
    f, fb = ImageFont.load_default(size=24), ImageFont.load_default(size=30)
    d.text((40, 30), "Arsenal", font=fb, fill="white")
    d.text((40, 640), "Liverpool", font=fb, fill="white")
    for i, n in enumerate(["Raya", "Saliba", "Gabriel", "Rice", "Saka"]):
        d.text((260, 110 + i * 95), n, font=f, fill="white")
    for i, n in enumerate(["Salah", "Konate", "Robertson", "Alisson"]):
        d.text((260, 720 + i * 95), n, font=f, fill="white")
    d.text((40, 1130), "Suplentes", font=fb, fill="white")
    d.text((40, 1190), "Jorginho", font=f, fill="white")
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return buf.getvalue()


@pytest.mark.skipif(not lo.ocr_disponible(), reason="EasyOCR no está instalado")
def test_easyocr_con_una_captura_dibujada():
    r = lo.leer_captura(_dibujar_captura(), "image/png", LOCAL, VISITANTE)
    assert r["metodo"] == "ocr"
    assert r["local"] == ["Raya", "Saliba", "Gabriel", "Rice", "Saka"]
    assert r["visitante"] == ["Salah", "Konate", "Robertson", "Alisson"]
