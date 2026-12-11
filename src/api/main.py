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
    POST /analizar              análisis completo de un partido
    GET  /analisis/{id}         un análisis guardado
"""
from __future__ import annotations

import os
from contextlib import asynccontextmanager
from datetime import date

from fastapi import Depends, FastAPI, Query, Request
from fastapi.responses import JSONResponse

from src.api import schemas
from src.api.service import AnalysisError, Analyzer

_analyzer: Analyzer | None = None


def get_analyzer() -> Analyzer:
    global _analyzer
    if _analyzer is None:
        _analyzer = Analyzer()
    return _analyzer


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
    version="0.4.0",
    lifespan=lifespan,
)


@app.exception_handler(AnalysisError)
async def _analysis_error(request: Request, exc: AnalysisError):
    return JSONResponse(status_code=exc.status, content={"detail": exc.message})


@app.get("/salud", response_model=schemas.Salud, tags=["general"])
def salud(a: Analyzer = Depends(get_analyzer)):
    return a.health()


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


@app.post("/analizar", response_model=schemas.Analisis, tags=["análisis"])
def analizar(pedido: schemas.AnalisisPedido, a: Analyzer = Depends(get_analyzer)):
    req = pedido.model_dump()
    if pedido.cuotas:
        req["cuotas"] = pedido.cuotas.model_dump()
    return a.analyze(req)


@app.get("/analisis/{analisis_id}", response_model=schemas.Analisis, tags=["análisis"])
def analisis(analisis_id: int, a: Analyzer = Depends(get_analyzer)):
    return a.get_analysis(analisis_id)
