"""Descargas con caché en disco, reintentos y pausas entre consultas."""
from __future__ import annotations

import logging
import time
from pathlib import Path

import requests

log = logging.getLogger(__name__)

USER_AGENT = "football-predictive-analytics/0.1 (proyecto educativo)"
_last_request: dict[str, float] = {}


class DownloadError(RuntimeError):
    pass


def fetch(
    url: str,
    cache_path: Path | None = None,
    *,
    refresh: bool = False,
    min_interval: float = 1.0,
    retries: int = 3,
    timeout: float = 30.0,
    headers: dict | None = None,
) -> bytes:
    """Descarga una URL. Si cache_path existe y refresh=False, usa la copia local.

    min_interval: segundos mínimos entre consultas al mismo dominio (respeta al servidor).
    """
    if cache_path is not None and cache_path.exists() and not refresh:
        return cache_path.read_bytes()

    host = url.split("/")[2]
    wait = _last_request.get(host, 0) + min_interval - time.monotonic()
    if wait > 0:
        time.sleep(wait)

    last_err: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            resp = requests.get(
                url, timeout=timeout, headers={"User-Agent": USER_AGENT, **(headers or {})}
            )
            _last_request[host] = time.monotonic()
            if resp.status_code == 404:
                raise DownloadError(f"404 no encontrado: {url}")
            resp.raise_for_status()
            content = resp.content
            if cache_path is not None:
                cache_path.parent.mkdir(parents=True, exist_ok=True)
                cache_path.write_bytes(content)
            return content
        except DownloadError:
            raise
        except Exception as e:  # red, timeout, 5xx
            last_err = e
            log.warning("Intento %s/%s falló para %s: %s", attempt, retries, url, e)
            time.sleep(2 * attempt)
    raise DownloadError(f"No se pudo descargar {url}: {last_err}")
