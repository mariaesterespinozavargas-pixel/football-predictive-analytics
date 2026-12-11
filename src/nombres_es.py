"""Nombres en español de equipos, países y competiciones.

La base guarda los nombres como vienen de Football-Data, en inglés y a
veces abreviados ("Ath Madrid", "Bayern Munich", "Man City"). La app
muestra primero el nombre en español y, al lado, el original en inglés;
la búsqueda acepta los dos.

Equipos: data/reference/nombres_es.csv (nombre de la base, país, nombre en
español). Solo están los que cambian; el resto se muestra igual.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import pandas as pd

ARCHIVO = Path(__file__).resolve().parents[1] / "data" / "reference" / "nombres_es.csv"

PAISES = {
    "England": "Inglaterra", "Spain": "España", "Romania": "Rumania", "France": "Francia", "Italy": "Italia",
    "Japan": "Japón", "Germany": "Alemania", "Netherlands": "Países Bajos", "Ireland": "Irlanda",
    "Turkey": "Turquía", "Argentina": "Argentina", "China": "China", "USA": "Estados Unidos", "Greece": "Grecia",
    "Russia": "Rusia", "Finland": "Finlandia", "Mexico": "México", "Scotland": "Escocia", "Brazil": "Brasil",
    "Switzerland": "Suiza", "Portugal": "Portugal", "Belgium": "Bélgica", "Sweden": "Suecia",
    "Austria": "Austria", "Poland": "Polonia", "Norway": "Noruega", "Denmark": "Dinamarca",
    "Croatia": "Croacia", "Hungary": "Hungría", "Israel": "Israel", "Cyprus": "Chipre",
    "Czech Republic": "República Checa", "Ukraine": "Ucrania", "Azerbaijan": "Azerbaiyán", "MCO": "Mónaco",
    "Kazakhstan": "Kazajistán", "Bulgaria": "Bulgaria", "Serbia": "Serbia", "Latvia": "Letonia",
    "Belarus": "Bielorrusia", "Slovenia": "Eslovenia", "Slovakia": "Eslovaquia", "Moldova": "Moldavia",
}

# Código de la competición -> nombre en español (solo cuando cambia).
COMPETICIONES = {
    "UCL": "Liga de Campeones de la UEFA",
    "UEL": "Liga Europa de la UEFA",
    "E1": "Segunda división (Championship)",
    "E2": "Tercera división (League One)",
    "E3": "Cuarta división (League Two)",
    "EC": "Quinta división (National League)",
    "F2": "Segunda división (Ligue 2)",
    "D2": "Segunda división (2. Bundesliga)",
    "I2": "Segunda división (Serie B)",
    "SP2": "Segunda división (LaLiga 2)",
    "SC1": "Segunda división (Scottish Championship)",
    "SC2": "Tercera división (Scottish League One)",
    "SC3": "Cuarta división (Scottish League Two)",
    "AUT": "Bundesliga de Austria",
    "CHN": "Superliga de China",
    "G1": "Superliga de Grecia",
    "RUS": "Liga Premier de Rusia",
    "SWZ": "Superliga de Suiza",
    "IRL": "Primera división (Premier Division)",
    "SC0": "Premiership de Escocia",
}


@lru_cache(maxsize=1)
def _equipos() -> dict[tuple[str, str], str]:
    if not ARCHIVO.exists():
        return {}
    t = pd.read_csv(ARCHIVO, dtype=str)
    return {(r.nombre, r.pais): r.nombre_es for r in t.itertuples()}


def equipo(nombre: str, pais: str | None) -> str:
    """Nombre en español del equipo (o el mismo si no cambia)."""
    return _equipos().get((nombre, pais or ""), nombre)


def pais(nombre: str | None) -> str | None:
    if not isinstance(nombre, str):
        return None
    return PAISES.get(nombre, nombre)


def competicion(codigo: str, nombre: str) -> str:
    return COMPETICIONES.get(codigo, nombre)
