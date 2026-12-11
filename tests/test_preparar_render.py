"""Descarga de modelos y base para Render: la huella SHA-256 manda."""
import hashlib
import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _modulo():
    spec = importlib.util.spec_from_file_location("preparar_render", ROOT / "scripts" / "preparar_render.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _servidor(tmp_path, contenido: bytes) -> str:
    origen = tmp_path / "origen"
    origen.mkdir()
    (origen / "modelos.pkl").write_bytes(contenido)
    return origen.as_uri()


def test_descarga_con_huella_correcta(tmp_path, monkeypatch):
    mod = _modulo()
    datos = b"modelo de prueba"
    monkeypatch.setattr(mod, "DATOS_URL", _servidor(tmp_path, datos))
    monkeypatch.setitem(mod.ARCHIVOS, "modelos.pkl", hashlib.sha256(datos).hexdigest())
    destino = tmp_path / "models" / "modelos.pkl"
    mod.descargar("modelos.pkl", destino)
    assert destino.read_bytes() == datos
    mod.descargar("modelos.pkl", destino)  # segunda vez: ya estaba, no falla


def test_descarga_con_huella_distinta_se_rechaza(tmp_path, monkeypatch):
    mod = _modulo()
    monkeypatch.setattr(mod, "DATOS_URL", _servidor(tmp_path, b"archivo cambiado"))
    monkeypatch.setitem(mod.ARCHIVOS, "modelos.pkl", "0" * 64)
    destino = tmp_path / "models" / "modelos.pkl"
    with pytest.raises(SystemExit):
        mod.descargar("modelos.pkl", destino)
    assert not destino.exists()
