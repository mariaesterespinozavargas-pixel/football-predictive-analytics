"""Cuánto movió cada factor la predicción.

Para cada grupo de variables (descanso, forma, Elo, historial...) se hace
una pregunta simple: ¿qué diría el modelo si este partido fuera "normal" en
ese factor? Se reemplazan las variables del grupo por su mediana en los
partidos de entrenamiento, se vuelve a calcular el 1X2 con el mismo
ensamble y se resta:

    impacto = probabilidad real - probabilidad con el factor en su valor típico

Un impacto de +4 puntos en "Descanso" para el local quiere decir que el
descanso de este partido le suma 4 puntos de probabilidad de ganar
comparado con un descanso típico.

Límite: los factores se cruzan entre sí (la forma y el Elo dicen cosas
parecidas), así que los impactos no tienen por qué sumar el total.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

from src.models.predict import ensemble_probabilities

# Nombre del grupo, explicación corta y patrón de la variable sin el prefijo
# home_/away_/diff_. El orden importa: gana el primer patrón que coincide.
GROUPS: list[tuple[str, str, str]] = [
    ("Cuotas del partido", "Lo que esperan las casas de apuestas para este partido.",
     r"^market_"),
    ("Fuerza de los equipos", "Ratings Elo y fuerza de ataque y defensa de Dixon-Coles.",
     r"^(elo|dc_)"),
    ("Tendencia del mercado", "Cómo vienen valorando las casas de apuestas a cada equipo.",
     r"^mkt_"),
    ("Forma reciente", "Puntos, goles, tiros y rachas de los últimos partidos.",
     r"^(form|streak_|att_adj|def_adj|sot_|avg10_|ewm_|conversion|save_rate|clash_)"),
    ("Local y visitante", "Rendimiento de local del local y de visitante del visitante, y campo neutral.",
     r"^(venue_|neutral$)"),
    ("Historial directo", "Partidos anteriores entre los dos equipos.",
     r"^h2h_"),
    ("Descanso", "Días de descanso y partidos jugados en las últimas semanas.",
     r"^(days_rest|days_to_next|matches_last)"),
    ("Riesgo de rotación", "Partido europeo o decisivo cerca, o equipo que ya no se juega nada.",
     r"^(rotation_|next_|prev_european|nothing_to_play)"),
    ("Tabla y temporada", "Posición, puntos y distancia al líder, a Europa y al descenso.",
     r"^(position|gap_|games_left|season_)"),
    ("Horario", "Hora y día de la semana del partido.",
     r"^(kickoff_|is_weekday|weekday)"),
    ("Viaje", "Distancia de viaje del visitante y partidos entre países.",
     r"^(travel_|cross_border)"),
    ("Liga y competición", "Cuántos goles, empates y victorias locales hay en esta liga; fase de la copa.",
     r"^(league_|is_european|is_knockout)"),
]
OTHER = ("Otros", "Variables que no entran en ningún grupo anterior.")


def _base(col: str) -> str:
    return re.sub(r"^(home_|away_|diff_)", "", col)


def group_columns(columns: list[str]) -> dict[str, list[str]]:
    groups: dict[str, list[str]] = {name: [] for name, _, _ in GROUPS}
    groups[OTHER[0]] = []
    for c in columns:
        b = _base(c)
        for name, _, pattern in GROUPS:
            if re.search(pattern, b):
                groups[name].append(c)
                break
        else:
            groups[OTHER[0]].append(c)
    return {k: v for k, v in groups.items() if v}


def factor_impacts(models: dict, feats: pd.DataFrame, variant: str, medians: pd.Series) -> list[dict]:
    """Impacto de cada grupo en el 1X2 (en puntos porcentuales), de mayor a menor."""
    row = feats.iloc[[0]].copy()
    used = sorted(set(models[f"logreg_{variant}"].features) | set(models["goals"].features))
    base = ensemble_probabilities(models, row, variant)[0]
    descriptions = {name: desc for name, desc, _ in GROUPS} | {OTHER[0]: OTHER[1]}
    out = []
    for name, cols in group_columns(used).items():
        cols = [c for c in cols if c in medians.index and c in row.columns]
        if not cols:
            continue
        typical = row.copy()
        typical[cols] = medians[cols].to_numpy()
        # Las probabilidades de Dixon-Coles dependen de sus lambdas: se mueven juntas
        if any(c.startswith("dc_") for c in cols):
            for c in ("dc_p_home", "dc_p_draw", "dc_p_away"):
                if c in medians.index:
                    typical[c] = medians[c]
        p = ensemble_probabilities(models, typical, variant)[0]
        delta = (base - p) * 100
        out.append({
            "factor": name,
            "descripcion": descriptions[name],
            "impacto_local": round(float(delta[0]), 1),
            "impacto_empate": round(float(delta[1]), 1),
            "impacto_visitante": round(float(delta[2]), 1),
            "sin_datos": bool(row[cols].isna().all(axis=1).iloc[0]),
        })
    out.sort(key=lambda d: -max(abs(d["impacto_local"]), abs(d["impacto_visitante"])))
    return out


def _num(v):
    if v is None:
        return None
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return None if np.isnan(f) else round(f, 2)


# Valores que la interfaz muestra en la pestaña de contexto (local, visitante).
CONTEXT_FIELDS = [
    ("Días de descanso", "days_rest"),
    ("Partidos en los últimos 14 días", "matches_last14d"),
    ("Días hasta el siguiente partido", "days_to_next"),
    ("Riesgo de rotación (1 = sí)", "rotation_risk"),
    ("Partido europeo o decisivo cerca (1 = sí)", "rotation_calendar"),
    ("Ya no se juega nada (1 = sí)", "nothing_to_play"),
    ("Elo", "elo"),
    ("Posición en la tabla", "position"),
    ("Puntos por partido, últimos 5", "form5_ppg"),
]


def context_values(feats: pd.DataFrame) -> dict:
    row = feats.iloc[0]
    values = [
        {"nombre": label, "local": _num(row.get(f"home_{key}")), "visitante": _num(row.get(f"away_{key}"))}
        for label, key in CONTEXT_FIELDS
    ]
    return {
        "equipos": values,
        "hora_local": _num(row.get("kickoff_hour")),
        "campo_neutral": bool(row.get("neutral", 0)),
        "distancia_viaje_km": _num(row.get("travel_km")),
        "partidos_previos_entre_ellos": _num(row.get("h2h_n")),
    }
