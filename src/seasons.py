"""Detección automática de temporada.

Una temporada europea va de julio a junio: un partido del 15/03/2027
pertenece a la 2026/27. Las ligas de año calendario (Argentina, Brasil,
MLS, Escandinavia...) usan solo el año: "2026".
"""
from __future__ import annotations

from datetime import date, datetime

SEASON_START_MONTH = 7  # julio


def _as_date(d: date | datetime | str) -> date:
    if isinstance(d, datetime):
        return d.date()
    if isinstance(d, date):
        return d
    return datetime.strptime(str(d)[:10], "%Y-%m-%d").date()


def season_start_year(d: date | datetime | str) -> int:
    """Año en que empieza la temporada europea que contiene la fecha."""
    d = _as_date(d)
    return d.year if d.month >= SEASON_START_MONTH else d.year - 1


def season_for_date(d: date | datetime | str, calendar_year: bool = False) -> str:
    """Etiqueta de temporada: '2026/27' (europea) o '2026' (año calendario)."""
    d = _as_date(d)
    if calendar_year:
        return str(d.year)
    y = season_start_year(d)
    return f"{y}/{str(y + 1)[-2:]}"


def season_label(start_year: int) -> str:
    """2016 -> '2016/17'."""
    return f"{start_year}/{str(start_year + 1)[-2:]}"


def fd_season_code(start_year: int) -> str:
    """Código de Football-Data: 2016 -> '1617'."""
    return f"{str(start_year)[-2:]}{str(start_year + 1)[-2:]}"


def openfootball_season_dir(start_year: int) -> str:
    """Carpeta de openfootball: 2016 -> '2016-17'."""
    return f"{start_year}-{str(start_year + 1)[-2:]}"


def normalize_season(raw: str) -> str:
    """Unifica formatos: '2012/2013' -> '2012/13', '2012-13' -> '2012/13', '2012' -> '2012'."""
    s = str(raw).strip()
    for sep in ("/", "-"):
        if sep in s:
            a, b = s.split(sep, 1)
            return f"{int(a)}/{b.strip()[-2:]}"
    return str(int(float(s)))


def recent_start_years(n: int, today: date | None = None) -> list[int]:
    """Las últimas n temporadas, incluida la vigente. Ej.: n=11 en dic-2026 -> 2016..2026."""
    current = season_start_year(today or date.today())
    return list(range(current - n + 1, current + 1))
