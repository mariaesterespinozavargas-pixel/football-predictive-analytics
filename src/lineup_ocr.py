"""Captura de pantalla -> los 22 titulares.

Dos caminos, en este orden:

1. Gemini (si hay GEMINI_API_KEY): mira la imagen y devuelve los once de
   cada equipo. Entiende cualquier diseño de captura.
2. EasyOCR (local y gratis, se instala aparte): lee cada texto con su
   posición. Los nombres se reparten entre los dos equipos por la mitad de
   la imagen en la que están y, si hay plantilla, por el parecido con los
   jugadores de cada equipo (rapidfuzz).

Lo que sale de aquí son nombres tal como se leyeron. El emparejamiento con
la plantilla y la marca de "dudoso" las hace después /alineacion, y la
interfaz siempre muestra una tabla para revisar antes de analizar.
"""
from __future__ import annotations

import io
import re
from dataclasses import dataclass

from rapidfuzz import fuzz, process, utils

from src.llm import LLMError, ProveedorLLM
from src.team_names import normalize

MAX_BYTES = 8 * 1024 * 1024
TITULARES = 11
NOMBRE_MIN = 75      # parecido mínimo con un jugador de la plantilla
ENCABEZADO_MIN = 85  # parecido mínimo con el nombre del equipo

# Textos de la captura que no son jugadores
PALABRAS_FUERA = {
    "titulares", "alineacion", "alineaciones", "suplentes", "banquillo", "reservas", "entrenador", "dt",
    "director tecnico", "formacion", "lineups", "lineup", "starting", "starting xi", "substitutes", "subs",
    "bench", "coach", "manager", "formation", "vs", "en vivo", "live", "final", "descanso", "partido",
    "resumen", "estadisticas", "noticias", "videos", "clasificacion", "jugadores", "goles", "tarjetas",
}
MARCAS_SUPLENTES = {"suplentes", "banquillo", "reservas", "substitutes", "subs", "bench", "entrenador",
                    "coach", "manager", "director tecnico"}
FORMACION = re.compile(r"^\d(\s*-\s*\d){2,4}$")
HORA_O_MARCADOR = re.compile(r"^\d{1,3}\s*[:'’\-]\s*\d{0,2}'?$")


class LecturaError(Exception):
    """No se pudo leer la captura; el mensaje se muestra tal cual."""


@dataclass
class Texto:
    """Un texto leído por el OCR, con su centro en proporción de la imagen (0 a 1)."""
    texto: str
    x: float
    y: float
    confianza: float


# ------------------------------------------------------------------ imagen
def revisar_imagen(imagen: bytes) -> tuple[int, int]:
    """Comprueba que sea una imagen de verdad y devuelve (ancho, alto)."""
    if not imagen:
        raise LecturaError("La imagen está vacía.")
    if len(imagen) > MAX_BYTES:
        raise LecturaError("La imagen pesa más de 8 MB. Recórtala o guárdala como JPG.")
    from PIL import Image, UnidentifiedImageError

    try:
        with Image.open(io.BytesIO(imagen)) as im:
            im.verify()
        with Image.open(io.BytesIO(imagen)) as im:
            return im.size
    except (UnidentifiedImageError, OSError) as e:
        raise LecturaError("No se pudo abrir la imagen. Usa una captura PNG o JPG.") from e


# ------------------------------------------------------------------ Gemini
PROMPT_GEMINI = """Esta captura de pantalla muestra las alineaciones de un partido de fútbol.
El equipo local es «{local}» y el visitante es «{visitante}».

Devuelve solo este JSON:
{{
  "local": {{"equipo_en_imagen": "nombre del equipo tal como aparece o null", "titulares": ["..."]}},
  "visitante": {{"equipo_en_imagen": "... o null", "titulares": ["..."]}},
  "notas": "algo importante sobre la imagen, o null"
}}

Reglas:
- Solo los titulares (como máximo 11 por equipo). Nada de suplentes, entrenador ni árbitro.
- Escribe cada nombre exactamente como se ve en la imagen, sin el dorsal.
- No completes ni adivines nombres que no se leen. Si faltan, la lista queda más corta.
- Si la imagen no es una alineación o los equipos no coinciden, deja las listas vacías y explícalo en "notas".
"""


def _lista(valor) -> list[str]:
    if not isinstance(valor, list):
        return []
    out = []
    for v in valor:
        if isinstance(v, str):
            n = limpiar_nombre(v)
            if n:
                out.append(n)
    return out[:TITULARES]


def _parecido_equipo(texto: str | None, nombres: list[str]) -> float:
    if not texto:
        return 0.0
    t = normalize(texto)
    return max((fuzz.WRatio(t, normalize(n)) for n in nombres if normalize(n)), default=0.0)


def leer_con_gemini(proveedor: ProveedorLLM, imagen: bytes, mime: str, local: list[str],
                    visitante: list[str]) -> dict:
    """``local`` y ``visitante``: nombre del equipo y sus otros nombres conocidos."""
    data = proveedor.json(PROMPT_GEMINI.format(local=local[0], visitante=visitante[0]), imagen=imagen, mime=mime)
    loc, vis = data.get("local") or {}, data.get("visitante") or {}
    xi_l, xi_v = _lista(loc.get("titulares")), _lista(vis.get("titulares"))
    avisos = []
    # Si Gemini puso los equipos al revés, se corrige por los nombres que leyó.
    en_l, en_v = loc.get("equipo_en_imagen"), vis.get("equipo_en_imagen")
    if (_parecido_equipo(en_l, visitante) > _parecido_equipo(en_l, local) + 10
            and _parecido_equipo(en_v, local) > _parecido_equipo(en_v, visitante) + 10):
        xi_l, xi_v = xi_v, xi_l
        avisos.append("En la captura los equipos estaban en el orden contrario; se acomodaron.")
    if isinstance(data.get("notas"), str) and data["notas"].strip():
        avisos.append(f"Gemini: {data['notas'].strip()}")
    return {"local": xi_l, "visitante": xi_v, "avisos": avisos}


# ------------------------------------------------------------------ OCR local
def limpiar_nombre(texto: str) -> str:
    """Quita dorsales, puntos sueltos y espacios de más: "10 Pedri" -> "Pedri"."""
    t = re.sub(r"\s+", " ", str(texto)).strip(" .,;:|*•-_()[]")
    t = re.sub(r"^\d{1,2}\s*[.\-]?\s+", "", t)
    t = re.sub(r"\s+\d{1,2}$", "", t)
    t = t.strip(" .,;:|*•-_()[]")
    letras = sum(ch.isalpha() for ch in t)
    return t if letras >= 2 else ""


def _es_ruido(texto: str) -> bool:
    n = utils.default_process(texto)
    return (not n or n in PALABRAS_FUERA or bool(FORMACION.match(texto.strip()))
            or bool(HORA_O_MARCADOR.match(texto.strip())))


_lector = None


def ocr_disponible() -> bool:
    try:
        import easyocr  # noqa: F401
    except ImportError:
        return False
    return True


def leer_textos_easyocr(imagen: bytes, ancho: int, alto: int) -> list[Texto]:
    """Corre EasyOCR (la primera vez descarga sus modelos, unos 100 MB)."""
    global _lector
    import easyocr

    if _lector is None:
        _lector = easyocr.Reader(["es", "en"], gpu=False, verbose=False)
    out = []
    for caja, texto, conf in _lector.readtext(imagen):
        xs, ys = [p[0] for p in caja], [p[1] for p in caja]
        out.append(Texto(str(texto), (min(xs) + max(xs)) / 2 / ancho, (min(ys) + max(ys)) / 2 / alto, float(conf)))
    return out


def repartir_textos(textos: list[Texto], ancho: int, alto: int, local: list[str], visitante: list[str],
                    plantilla_local: list[str], plantilla_visitante: list[str],
                    otros_equipos: set[str] | None = None) -> dict:
    """Convierte los textos sueltos del OCR en dos listas de titulares.

    ``otros_equipos``: nombres normalizados de los demás equipos de la base. Si
    aparecen en la captura no se toman como jugadores, y si no aparece ninguno
    de los dos equipos elegidos se avisa que la captura parece de otro partido.
    """
    avisos: list[str] = []
    textos = separar_pegados(textos)

    # Lo que está debajo de "Suplentes" o "Entrenador" ya no son titulares.
    marcas = [t.y for t in textos if utils.default_process(t.texto) in MARCAS_SUPLENTES]
    limite_y = min(marcas) if marcas else 1.01

    # 1. Encabezados con el nombre de cada equipo: dicen de qué lado está cada uno.
    pos_l = [t for t in textos if _parecido_equipo(t.texto, local) >= ENCABEZADO_MIN]
    pos_v = [t for t in textos if _parecido_equipo(t.texto, visitante) >= ENCABEZADO_MIN]
    if pos_l and pos_v:
        dx, dy = abs(pos_l[0].x - pos_v[0].x), abs(pos_l[0].y - pos_v[0].y)
        eje = "x" if dx >= dy else "y"
        a, b = getattr(pos_l[0], eje), getattr(pos_v[0], eje)
        local_primero = a <= b
        corte = (a + b) / 2
        if eje == "y":
            # Uno encima del otro. Si el segundo nombre tiene jugadores debajo, encabeza su bloque
            # y la frontera es él mismo. Si está al final (debajo de todo), va a mitad de camino.
            segundo = max(a, b)
            debajo = sum(1 for t in textos if segundo + 0.02 < t.y < limite_y and limpiar_nombre(t.texto)
                         and not _es_ruido(limpiar_nombre(t.texto)))
            if debajo >= 3:
                corte = segundo - 0.01
    else:
        eje = "x" if ancho >= alto * 1.1 else "y"
        corte, local_primero = 0.5, True
        avisos.append("No se vio el nombre de los equipos en la captura: se supuso que el local está "
                      + ("a la izquierda." if eje == "x" else "arriba."))

    # 2. Candidatos: todo lo que parece un nombre, con el lado que le toca por su posición.
    equipos = {utils.default_process(n) for n in local + visitante}

    otros_equipos = otros_equipos or set()
    vistos_otros: list[str] = []
    candidatos = []
    for t in textos:
        if t.y >= limite_y or t in pos_l or t in pos_v:
            continue
        nombre = limpiar_nombre(t.texto)
        if not nombre or _es_ruido(nombre) or utils.default_process(nombre) in equipos:
            continue
        sin_formacion = re.sub(r"\s+\d(\s*-\s*\d){2,4}$", "", nombre)
        if normalize(sin_formacion) in otros_equipos and max(_mejor(nombre, plantilla_local),
                                                              _mejor(nombre, plantilla_visitante)) < NOMBRE_MIN:
            vistos_otros.append(sin_formacion)
            continue
        lado = "local" if (getattr(t, eje) < corte) == local_primero else "visitante"
        candidatos.append((t, nombre, lado))

    # 3. Con plantilla, el parecido con los jugadores manda (y filtra el ruido).
    hay_plantilla = bool(plantilla_local or plantilla_visitante)
    filas = {"local": [], "visitante": []}
    for t, nombre, lado in candidatos:
        if hay_plantilla:
            s_l = _mejor(nombre, plantilla_local)
            s_v = _mejor(nombre, plantilla_visitante)
            if max(s_l, s_v) < NOMBRE_MIN:
                continue
            if abs(s_l - s_v) >= 5:
                lado = "local" if s_l > s_v else "visitante"
            puntaje = max(s_l, s_v)
        else:
            puntaje = t.confianza * 100
        filas[lado].append((t, nombre, puntaje))

    salida = {}
    for lado, lista in filas.items():
        # Si sobran, se quedan los más seguros; después se ordenan como en la imagen.
        elegidos = sorted(lista, key=lambda f: -f[2])[:TITULARES]
        elegidos.sort(key=lambda f: (round(f[0].y, 2), f[0].x))
        vistos, nombres = set(), []
        for _, n, _ in elegidos:
            if n.lower() not in vistos:
                vistos.add(n.lower())
                nombres.append(n)
        salida[lado] = nombres
    if vistos_otros and not (pos_l or pos_v):
        avisos.insert(0, f"Ojo: la captura parece ser de {' y '.join(vistos_otros[:2])}, no de "
                         f"{local[0]} contra {visitante[0]}. Revisa que hayas subido la imagen correcta.")
    if not hay_plantilla:
        avisos.append("Sin plantillas en la base: los nombres se repartieron solo por su posición en la "
                      "imagen. Revísalos con cuidado.")
    return {"local": salida["local"], "visitante": salida["visitante"], "avisos": avisos}


def separar_pegados(textos: list[Texto]) -> list[Texto]:
    """El OCR a veces une dos jugadores vecinos: "Gravenberch 10 Mac Allister" -> dos textos."""
    out = []
    for t in textos:
        partes = [p for p in re.split(r"\s+\d{1,2}\s+", t.texto) if p.strip()]
        if len(partes) == 1:
            out.append(t)
            continue
        for i, p in enumerate(partes):
            desvio = (i - (len(partes) - 1) / 2) * 0.05  # se reparten alrededor del centro original
            out.append(Texto(p, t.x + desvio, t.y, t.confianza))
    return out


def _mejor(nombre: str, plantilla: list[str]) -> float:
    if not plantilla:
        return 0.0
    hit = process.extractOne(nombre, plantilla, scorer=fuzz.WRatio, processor=utils.default_process)
    return float(hit[1]) if hit else 0.0


# ------------------------------------------------------------------ entrada
def leer_captura(imagen: bytes, mime: str, local: list[str], visitante: list[str],
                 plantilla_local: list[str] | None = None, plantilla_visitante: list[str] | None = None,
                 proveedor: ProveedorLLM | None = None, lector_ocr=None,
                 otros_equipos: set[str] | None = None) -> dict:
    """Lee la captura y devuelve {"metodo", "local", "visitante", "avisos"}.

    ``local`` y ``visitante`` son el nombre de cada equipo seguido de sus
    otros nombres conocidos. ``lector_ocr(imagen, ancho, alto) -> list[Texto]``
    permite cambiar EasyOCR (lo usan las pruebas).
    """
    ancho, alto = revisar_imagen(imagen)
    avisos: list[str] = []
    resultado = None

    if proveedor is not None:
        try:
            resultado = leer_con_gemini(proveedor, imagen, mime, local, visitante)
            resultado["metodo"] = proveedor.nombre
        except LLMError as e:
            avisos.append(f"{e} Se usó la lectura local.")

    if resultado is None:
        if lector_ocr is None:
            if not ocr_disponible():
                motivo = avisos[0] if avisos else "No está configurada la clave de Gemini (GEMINI_API_KEY)"
                raise LecturaError(
                    f"{motivo.rstrip('.')} y el lector local (EasyOCR) no está instalado. "
                    "Escribe los nombres a mano, o instala el lector con: pip install -r requirements-ocr.txt")
            lector_ocr = leer_textos_easyocr
        textos = lector_ocr(imagen, ancho, alto)
        resultado = repartir_textos(textos, ancho, alto, local, visitante,
                                    plantilla_local or [], plantilla_visitante or [], otros_equipos)
        resultado["metodo"] = "ocr"

    resultado["avisos"] = avisos + resultado.get("avisos", [])
    total = len(resultado["local"]) + len(resultado["visitante"])
    if total == 0:
        resultado["avisos"].append("No encontré nombres de jugadores en la imagen. ¿Es la captura de la alineación?")
    return resultado
