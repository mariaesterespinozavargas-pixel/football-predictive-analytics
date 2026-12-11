"""Acceso al modelo de lenguaje (chat y lectura de capturas).

Todo el proyecto habla con el modelo a través de ``ProveedorLLM``. Hoy el
único proveedor es Gemini (capa gratuita), pero cambiarlo por otro (Groq,
un modelo local, etc.) solo pide escribir otra clase con los mismos dos
métodos y registrarla en ``PROVEEDORES``.

Configuración por variables de entorno (nunca en el código ni en el repo):

    GEMINI_API_KEY   clave de Google AI Studio. Sin ella no hay IA y la app
                     usa los respaldos (OCR local y preguntas con palabras clave).
    GEMINI_MODEL     modelo a usar. Por defecto, DEFAULT_GEMINI_MODEL.
    LLM_PROVIDER     "gemini" (por defecto) o "ninguno" para apagar la IA.
"""
from __future__ import annotations

import json
import os
import re
from typing import Protocol

DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"
TIEMPO_MAXIMO_MS = 60_000


class LLMError(Exception):
    """El modelo no respondió o respondió algo que no se pudo usar."""


class ProveedorLLM(Protocol):
    nombre: str

    def texto(self, prompt: str, sistema: str | None = None) -> str:
        """Respuesta libre en texto."""

    def json(self, prompt: str, sistema: str | None = None, imagen: bytes | None = None,
             mime: str = "image/png") -> dict:
        """Respuesta en JSON (opcionalmente mirando una imagen)."""


def _leer_json(texto: str) -> dict:
    """Saca el objeto JSON de la respuesta, aunque venga entre ```json ... ```."""
    t = texto.strip()
    t = re.sub(r"^```(?:json)?\s*|\s*```$", "", t)
    try:
        data = json.loads(t)
    except json.JSONDecodeError:
        hallado = re.search(r"\{.*\}", t, re.S)
        if not hallado:
            raise LLMError("El modelo no devolvió JSON.") from None
        try:
            data = json.loads(hallado.group(0))
        except json.JSONDecodeError as e:
            raise LLMError("El modelo devolvió un JSON roto.") from e
    if not isinstance(data, dict):
        raise LLMError("El modelo devolvió JSON, pero no un objeto.")
    return data


class Gemini:
    """Gemini por la librería oficial google-genai."""

    nombre = "gemini"

    def __init__(self, api_key: str, modelo: str | None = None, cliente=None):
        self.modelo = modelo or DEFAULT_GEMINI_MODEL
        if cliente is not None:  # las pruebas pasan un cliente falso
            self._cliente = cliente
            return
        try:
            from google import genai
            from google.genai import types
        except ImportError as e:  # pragma: no cover - depende de la instalación
            raise LLMError("Falta instalar google-genai (pip install google-genai).") from e
        self._cliente = genai.Client(api_key=api_key,
                                     http_options=types.HttpOptions(timeout=TIEMPO_MAXIMO_MS))

    def _config(self, sistema: str | None, como_json: bool):
        from google.genai import types

        return types.GenerateContentConfig(
            system_instruction=sistema, temperature=0.1,
            response_mime_type="application/json" if como_json else None,
        )

    def _generar(self, contenido: list, sistema: str | None, como_json: bool) -> str:
        try:
            r = self._cliente.models.generate_content(model=self.modelo, contents=contenido,
                                                      config=self._config(sistema, como_json))
        except Exception as e:
            raise LLMError(_mensaje_de_error(e)) from e
        texto = getattr(r, "text", None)
        if not texto:
            raise LLMError("Gemini respondió vacío (puede ser un filtro de seguridad).")
        return texto

    def texto(self, prompt: str, sistema: str | None = None) -> str:
        return self._generar([prompt], sistema, como_json=False).strip()

    def json(self, prompt: str, sistema: str | None = None, imagen: bytes | None = None,
             mime: str = "image/png") -> dict:
        contenido: list = []
        if imagen is not None:
            from google.genai import types

            contenido.append(types.Part.from_bytes(data=imagen, mime_type=mime))
        contenido.append(prompt)
        return _leer_json(self._generar(contenido, sistema, como_json=True))


def _mensaje_de_error(e: Exception) -> str:
    codigo = getattr(e, "code", None)
    if codigo == 429:
        return "Se acabó el cupo gratuito de Gemini por ahora (límite por minuto o por día)."
    if codigo in (401, 403):
        return "Gemini rechazó la clave GEMINI_API_KEY. Revisa que esté bien copiada."
    if codigo == 404:
        return "Gemini no reconoce el modelo configurado (GEMINI_MODEL)."
    return f"No se pudo hablar con Gemini ({e.__class__.__name__})."


PROVEEDORES = {"gemini": lambda: Gemini(os.environ["GEMINI_API_KEY"], os.environ.get("GEMINI_MODEL"))}


def estado_ia() -> dict:
    """Qué IA hay configurada, sin crear el cliente (para /salud)."""
    nombre = os.environ.get("LLM_PROVIDER", "gemini").strip().lower()
    if nombre == "ninguno":
        return {"disponible": False, "proveedor": None, "motivo": "La IA está apagada (LLM_PROVIDER=ninguno)."}
    if nombre == "gemini" and not os.environ.get("GEMINI_API_KEY", "").strip():
        return {"disponible": False, "proveedor": None,
                "motivo": "Falta la clave de Gemini (variable de entorno GEMINI_API_KEY)."}
    if nombre not in PROVEEDORES:
        return {"disponible": False, "proveedor": None, "motivo": f"Proveedor de IA desconocido: {nombre}."}
    return {"disponible": True, "proveedor": nombre, "motivo": None}


def proveedor_desde_entorno() -> ProveedorLLM | None:
    """El proveedor configurado, o None si no hay IA (sin clave o apagada)."""
    estado = estado_ia()
    if not estado["disponible"]:
        return None
    return PROVEEDORES[estado["proveedor"]]()
