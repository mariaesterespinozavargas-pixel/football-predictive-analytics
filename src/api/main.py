"""API del analizador de partidos (FastAPI).

Arrancar en local:
    uvicorn src.api.main:app --reload
y abrir http://127.0.0.1:8000/docs para probar cada ruta desde el navegador.

Rutas:
    GET  /salud                 estado de la base y de los modelos
    GET  /competiciones         ligas y copas disponibles
    GET  /equipos               equipos de la temporada vigente (con búsqueda)
    GET  /equipos/{id}/plantilla  jugadores ordenados por minutos
    POST /alineacion            empareja nombres escritos con la plantilla
    POST /alineacion/captura    lee los titulares de una captura (Gemini u OCR)
    POST /analizar              análisis completo de un partido
    GET  /analisis/{id}         un análisis guardado
    POST /chat                  responde preguntas con datos de la base
"""
from __future__ import annotations

import base64
import binascii
import os
from contextlib import asynccontextmanager
from datetime import date

from fastapi import Depends, FastAPI, Query, Request
from fastapi.responses import JSONResponse

from src import lineup_ocr, llm
from src.api import schemas
from src.api.service import AnalysisError, Analyzer
from src.chatbot import Chatbot
from src.team_names import normalize

_analyzer: Analyzer | None = None
_chatbot: Chatbot | None = None


def get_analyzer() -> Analyzer:
    global _analyzer
    if _analyzer is None:
        _analyzer = Analyzer()
    return _analyzer


def get_llm() -> llm.ProveedorLLM | None:
    """La IA configurada en las variables de entorno, o None. Las pruebas la reemplazan."""
    try:
        return llm.proveedor_desde_entorno()
    except llm.LLMError:
        return None


def get_chatbot(a: Analyzer = Depends(get_analyzer)) -> Chatbot:
    global _chatbot
    if _chatbot is None or _chatbot.a is not a:
        _chatbot = Chatbot(a, get_llm())
    return _chatbot


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Cargar datos al arrancar para que la primera consulta no tarde de más.
    # En las pruebas se desactiva con API_LAZY=1.
    if os.environ.get("API_LAZY") != "1":
        get_analyzer()
    yield


app = FastAPI(
    title="Fútbol Predictivo ML",
    description="Probabilidades de un partido de fútbol con modelos entrenados en más de 230.000 partidos.",
    version="0.6.0",
    lifespan=lifespan,
)


@app.exception_handler(AnalysisError)
async def _analysis_error(request: Request, exc: AnalysisError):
    return JSONResponse(status_code=exc.status, content={"detail": exc.message})


@app.get("/salud", response_model=schemas.Salud, tags=["general"])
def salud(a: Analyzer = Depends(get_analyzer)):
    return a.health() | {"ia": llm.estado_ia(), "lector_capturas_local": lineup_ocr.ocr_disponible()}


@app.get("/competiciones", response_model=list[schemas.Competicion], tags=["catálogos"])
def competiciones(a: Analyzer = Depends(get_analyzer)):
    return a.list_competitions()


@app.get("/equipos", response_model=schemas.Equipos, tags=["catálogos"])
def equipos(
    competicion: str = Query(description="Código de la competición, por ejemplo SP1"),
    buscar: str | None = Query(None, description="Parte del nombre, para el autocompletado"),
    limite: int = Query(50, ge=1, le=500),
    a: Analyzer = Depends(get_analyzer),
):
    return a.list_teams(competicion, buscar, limite)


@app.get("/equipos/{equipo_id}/plantilla", response_model=schemas.Plantilla, tags=["catálogos"])
def plantilla(equipo_id: int, fecha: date | None = None, a: Analyzer = Depends(get_analyzer)):
    squad, season = a.squad(equipo_id, fecha)
    jugadores = [
        {"id": int(r.player_id), "nombre": r.name, "posicion": r.position if isinstance(r.position, str) else None,
         "minutos": int(r.minutes or 0), "goles": int(r.goals or 0)}
        for r in squad.itertuples()
    ]
    aviso = None if jugadores else "Todavía no hay datos de jugadores de este equipo."
    return {"equipo_id": equipo_id, "temporada": season, "aviso": aviso, "jugadores": jugadores}


@app.post("/alineacion", response_model=schemas.Alineacion, tags=["análisis"])
def alineacion(pedido: schemas.AlineacionPedido, a: Analyzer = Depends(get_analyzer)):
    return {
        "local": a.match_lineup(pedido.equipo_local_id, pedido.local, pedido.fecha),
        "visitante": a.match_lineup(pedido.equipo_visitante_id, pedido.visitante, pedido.fecha),
    }


@app.post("/alineacion/captura", response_model=schemas.CapturaLeida, tags=["análisis"])
def alineacion_captura(pedido: schemas.CapturaPedido, a: Analyzer = Depends(get_analyzer),
                       ia: llm.ProveedorLLM | None = Depends(get_llm)):
    try:
        imagen = base64.b64decode(pedido.imagen_base64, validate=True)
    except (binascii.Error, ValueError):
        raise AnalysisError("La imagen no llegó bien (base64 inválido).") from None
    nombres, plantillas = [], []
    for tid in (pedido.equipo_local_id, pedido.equipo_visitante_id):
        nombres.append(a.team_and_aliases(tid))
        squad, _ = a.squad(tid, pedido.fecha)
        plantillas.append(list(squad["name"]))
    try:
        propios = {normalize(n) for n in nombres[0] + nombres[1]}
        otros = {k for k in a.normalized_team_names() if k not in propios}
        leido = lineup_ocr.leer_captura(imagen, pedido.tipo, nombres[0], nombres[1], plantillas[0], plantillas[1],
                                        proveedor=ia, otros_equipos=otros)
    except lineup_ocr.LecturaError as e:
        raise AnalysisError(str(e)) from e
    return {
        "metodo": leido["metodo"], "avisos": leido["avisos"],
        "alineacion": {
            "local": a.match_lineup(pedido.equipo_local_id, leido["local"], pedido.fecha),
            "visitante": a.match_lineup(pedido.equipo_visitante_id, leido["visitante"], pedido.fecha),
        },
    }


@app.post("/analizar", response_model=schemas.Analisis, tags=["análisis"])
def analizar(pedido: schemas.AnalisisPedido, a: Analyzer = Depends(get_analyzer)):
    req = pedido.model_dump()
    if pedido.cuotas:
        req["cuotas"] = pedido.cuotas.model_dump()
    return a.analyze(req)


@app.get("/analisis", response_model=list[schemas.AnalisisGuardado], tags=["análisis"])
def analisis_guardados(limite: int = Query(30, ge=1, le=100), a: Analyzer = Depends(get_analyzer)):
    """Partidos analizados y guardados (el último análisis de cada partido)."""
    return a.list_analyses(limite)


@app.delete("/analisis/{analisis_id}", status_code=204, tags=["análisis"])
def borrar_analisis(analisis_id: int, a: Analyzer = Depends(get_analyzer)):
    a.delete_analysis(analisis_id)


@app.get("/analisis/{analisis_id}", response_model=schemas.Analisis, tags=["análisis"])
def analisis(analisis_id: int, a: Analyzer = Depends(get_analyzer)):
    return a.get_analysis(analisis_id)


@app.post("/chat", response_model=schemas.ChatRespuesta, tags=["chat"])
def chat(pedido: schemas.ChatPedido, a: Analyzer = Depends(get_analyzer), bot: Chatbot = Depends(get_chatbot)):
    analisis = a.get_analysis(pedido.analisis_id) if pedido.analisis_id else None
    return bot.responder(pedido.pregunta, analisis)
