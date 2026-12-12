"""Cliente de la API para la interfaz.

La interfaz no toca la base ni los modelos: todo pasa por las rutas de la
API (docs/API.md). Hay dos formas de llegar a ellas:

- Con la variable de entorno ``API_URL`` (por ejemplo
  ``http://127.0.0.1:8000``) se habla por HTTP con una API que ya está
  corriendo. Así será en Render.
- Sin ``API_URL`` la API se carga dentro del mismo proceso de Streamlit.
  Para usarla en la PC basta un solo comando: ``streamlit run frontend/app.py``.

En los dos casos las respuestas son el mismo JSON.
"""
from __future__ import annotations

import base64
import os
import time
from datetime import date
from typing import Any

import httpx

TIEMPO_MAXIMO = 120.0  # segundos; un análisis tarda unos 10


class ApiError(Exception):
    """Error que la API devolvió, con el mensaje listo para mostrar."""

    def __init__(self, mensaje: str, estado: int | None = None):
        super().__init__(mensaje)
        self.mensaje = mensaje
        self.estado = estado


def _mensaje_de_error(respuesta: httpx.Response) -> str:
    try:
        detalle = respuesta.json().get("detail")
    except ValueError:
        detalle = None
    if isinstance(detalle, str):
        return detalle
    if isinstance(detalle, list) and detalle:
        # Errores de validación de FastAPI: [{"loc": [...], "msg": "..."}]
        partes = []
        for e in detalle:
            msg = str(e.get("msg", "")).removeprefix("Value error, ")
            campo = ".".join(str(x) for x in e.get("loc", [])[1:])
            partes.append(f"{campo}: {msg}" if campo else msg)
        return " · ".join(partes)
    return f"La API respondió con el código {respuesta.status_code}."


class Cliente:
    def __init__(self, url: str | None = None, http: Any = None):
        """``http`` es cualquier objeto con ``get`` y ``post`` al estilo de httpx."""
        if http is not None:
            self._http = http
            self.modo = "prueba"
        elif url:
            self._http = httpx.Client(base_url=url.rstrip("/"), timeout=TIEMPO_MAXIMO)
            self.modo = "http"
        else:
            from fastapi.testclient import TestClient

            from src.api.main import app

            self._cm = TestClient(app)
            self._http = self._cm.__enter__()  # ejecuta el arranque: carga partidos y modelos
            self.modo = "local"

    @classmethod
    def desde_entorno(cls) -> "Cliente":
        return cls(url=os.environ.get("API_URL"))

    # ------------------------------------------------------------------ base
    def _pedir(self, metodo: str, ruta: str, **kw) -> Any:
        try:
            r = getattr(self._http, metodo)(ruta, **kw)
        except httpx.TimeoutException as e:
            raise ApiError("La API tardó demasiado en responder. Prueba otra vez en un momento.") from e
        except httpx.HTTPError as e:
            raise ApiError(f"No se pudo conectar con la API ({e.__class__.__name__}).") from e
        except Exception as e:  # modo local: un fallo dentro de la API llega como excepción
            raise ApiError(f"Falló el análisis dentro de la API: {e}") from e
        if r.status_code >= 400:
            raise ApiError(_mensaje_de_error(r), r.status_code)
        return r.json() if r.status_code != 204 and r.content else None

    # ------------------------------------------------------------------ rutas
    def salud(self) -> dict:
        return self._pedir("get", "/salud")

    def salud_esperando(self, intentos: int = 8, pausa: float = 15.0) -> dict:
        """Como salud(), pero espera a que la API despierte.

        En el plan gratuito de Render la API se apaga tras 15 minutos sin
        visitas; al volver tarda uno o dos minutos en arrancar y mientras
        tanto responde con errores 502/503 o no responde.
        """
        for i in range(intentos):
            try:
                return self.salud()
            except ApiError as e:
                if e.estado not in (None, 502, 503, 504) or i == intentos - 1:
                    raise
                time.sleep(pausa)
        raise AssertionError("no se llega aquí")

    def competiciones(self) -> list[dict]:
        return self._pedir("get", "/competiciones")

    def equipos(self, competicion: str, buscar: str | None = None, limite: int = 500) -> dict:
        params: dict[str, Any] = {"competicion": competicion, "limite": limite}
        if buscar:
            params["buscar"] = buscar
        return self._pedir("get", "/equipos", params=params)

    def plantilla(self, equipo_id: int, fecha: date | None = None) -> dict:
        params = {"fecha": fecha.isoformat()} if fecha else None
        return self._pedir("get", f"/equipos/{equipo_id}/plantilla", params=params)

    def alineacion(self, local_id: int, visitante_id: int, local: list[str], visitante: list[str],
                   fecha: date | None = None) -> dict:
        cuerpo = {"equipo_local_id": local_id, "equipo_visitante_id": visitante_id,
                  "local": local, "visitante": visitante}
        if fecha:
            cuerpo["fecha"] = fecha.isoformat()
        return self._pedir("post", "/alineacion", json=cuerpo)

    def analizar(self, pedido: dict) -> dict:
        return self._pedir("post", "/analizar", json=pedido)

    def analisis(self, analisis_id: int) -> dict:
        return self._pedir("get", f"/analisis/{analisis_id}")

    def guardados(self, limite: int = 30) -> list[dict]:
        return self._pedir("get", "/analisis", params={"limite": limite})

    def borrar_analisis(self, analisis_id: int) -> None:
        self._pedir("delete", f"/analisis/{analisis_id}")

    def captura(self, local_id: int, visitante_id: int, imagen: bytes, tipo: str = "image/png",
                fecha: date | None = None) -> dict:
        cuerpo = {"equipo_local_id": local_id, "equipo_visitante_id": visitante_id, "tipo": tipo,
                  "imagen_base64": base64.b64encode(imagen).decode("ascii")}
        if fecha:
            cuerpo["fecha"] = fecha.isoformat()
        return self._pedir("post", "/alineacion/captura", json=cuerpo)

    def chat(self, pregunta: str, analisis_id: int | None = None) -> dict:
        return self._pedir("post", "/chat", json={"pregunta": pregunta, "analisis_id": analisis_id})
