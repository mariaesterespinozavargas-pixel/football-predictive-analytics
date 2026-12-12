"""Pequeñas funciones de formato y de lógica de la interfaz (sin Streamlit).

Están aparte para poder probarlas sin abrir la app.
"""
from __future__ import annotations

import unicodedata
from datetime import date

MESES = ["enero", "febrero", "marzo", "abril", "mayo", "junio", "julio", "agosto", "septiembre",
         "octubre", "noviembre", "diciembre"]
DIAS = ["lunes", "martes", "miércoles", "jueves", "viernes", "sábado", "domingo"]


def pct(x: float | None, decimales: int = 0) -> str:
    """0.5332 -> '53 %'. Coma decimal, como se escribe en Bolivia."""
    if x is None:
        return "—"
    return f"{x * 100:.{decimales}f} %".replace(".", ",")


def enteros_que_suman_100(valores: dict) -> dict:
    """{'local': .6426, 'empate': .2155, 'visitante': .1419} -> {64, 22, 14}.

    Redondear cada número por separado puede dar 101 % o 99 %. Aquí se
    redondea hacia abajo y los puntos que faltan van a los que tenían el
    decimal más grande (método del resto mayor)."""
    total = sum(valores.values()) or 1
    crudos = {k: v * 100 / total for k, v in valores.items()}
    out = {k: int(v) for k, v in crudos.items()}
    faltan = 100 - sum(out.values())
    for k in sorted(crudos, key=lambda k: crudos[k] - out[k], reverse=True)[:faltan]:
        out[k] += 1
    return out


def num(x: float | None, decimales: int = 1) -> str:
    if x is None:
        return "—"
    return f"{x:.{decimales}f}".replace(".", ",")


def puntos(x: float, decimales: int = 1) -> str:
    """Puntos porcentuales con signo: 4.0 -> '+4,0'."""
    signo = "+" if x > 0 else ("−" if x < 0 else "±")
    return f"{signo}{abs(x):.{decimales}f}".replace(".", ",")


def fecha_larga(d: date | str) -> str:
    if isinstance(d, str):
        d = date.fromisoformat(d[:10])
    return f"{DIAS[d.weekday()]} {d.day} de {MESES[d.month - 1]} de {d.year}"


def fecha_corta(d: date | str) -> str:
    if isinstance(d, str):
        d = date.fromisoformat(d[:10])
    return f"{d.day:02d}/{d.month:02d}/{d.year % 100:02d}"


def sin_tildes(texto: str) -> str:
    t = unicodedata.normalize("NFKD", texto)
    return "".join(c for c in t if not unicodedata.combining(c)).lower().strip()


def rango_temporada(temporada: str) -> tuple[date, date]:
    """'2026/27' -> 1-jul-2026 a 30-jun-2027; '2026' (ligas de año calendario) -> todo 2026."""
    if "/" in temporada:
        inicio = int(temporada.split("/")[0])
        return date(inicio, 7, 1), date(inicio + 1, 6, 30)
    anio = int(temporada)
    return date(anio, 1, 1), date(anio, 12, 31)


def fecha_por_defecto(temporada: str, hoy: date) -> date:
    """Hoy si cae dentro de la temporada vigente; si no, el borde más cercano."""
    ini, fin = rango_temporada(temporada)
    return min(max(hoy, ini), fin)


def etiqueta_equipo(equipo: dict) -> str:
    """Nombre para el selector: primero en español y, entre paréntesis, el
    original en inglés si es distinto ("Bayern de Múnich (Bayern Munich)").
    Si no cambia, se agrega un nombre conocido cuando aporta algo. Así se
    lo encuentra escribiendo en cualquiera de los dos idiomas."""
    nombre = equipo["nombre"]
    en = equipo.get("nombre_en")
    if en and sin_tildes(en) != sin_tildes(nombre):  # "Alavés"/"Alaves": basta uno
        return f"{nombre} ({en})"
    base = sin_tildes(nombre)
    for alias in equipo.get("otros_nombres") or []:
        if base not in sin_tildes(alias):
            return f"{nombre} · {alias}"
    return nombre


def etiqueta_competicion(c: dict) -> str:
    """'Premier League · Inglaterra (England)', 'Liga de Campeones de la UEFA (UEFA Champions League)'."""
    es = c["nombre"] + (f" · {c['pais']}" if c.get("pais") else "")
    en = []
    if c.get("nombre_en") and c["nombre_en"] != c["nombre"] and c["nombre_en"] not in c["nombre"]:
        en.append(c["nombre_en"])
    if c.get("pais_en") and c["pais_en"] != c.get("pais"):
        en.append(c["pais_en"])
    return f"{es} ({' · '.join(en)})" if en else es


def etiqueta_guardado(g: dict) -> str:
    """'sáb 12/12 · Barcelona – Málaga · LaLiga (con alineación)'."""
    d = date.fromisoformat(g["fecha"][:10])
    txt = f"{DIAS[d.weekday()][:3]} {d.day:02d}/{d.month:02d} · {g['local']['nombre']} – {g['visitante']['nombre']}"
    if g.get("competicion_nombre"):
        txt += f" · {g['competicion_nombre']}"
    extras = []
    if g.get("con_alineacion"):
        extras.append("con alineación")
    if g.get("ya_jugado"):
        extras.append("ya jugado")
    return txt + (f" ({', '.join(extras)})" if extras else "")


def favorito(prob: dict) -> str:
    """'local', 'empate' o 'visitante': el resultado más probable."""
    return max(("local", "empate", "visitante"), key=lambda k: prob[k])


def goles_totales(mapa: list[list[float]]) -> list[float]:
    """Probabilidad de 0, 1, 2... goles en total a partir del mapa de marcadores."""
    n = len(mapa)
    total = [0.0] * (2 * n - 1)
    for i, fila in enumerate(mapa):
        for j, p in enumerate(fila):
            total[i + j] += p
    return total


def puntos_partido(resultado: str) -> int:
    return {"G": 3, "E": 1, "P": 0}[resultado]


def lineas_a_nombres(texto: str, maximo: int = 11) -> list[str]:
    """Texto pegado o escrito (uno por línea o separados por comas) -> lista de nombres."""
    partes = []
    for linea in (texto or "").replace(",", "\n").replace(";", "\n").splitlines():
        nombre = linea.strip(" -•\t0123456789.")
        if nombre:
            partes.append(nombre)
    return partes[:maximo]
