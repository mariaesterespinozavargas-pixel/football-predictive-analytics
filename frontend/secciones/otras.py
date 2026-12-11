"""Pestañas Jugadores, Factores y Chat."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from frontend import charts
from frontend import theme as T
from frontend.formato import num

SIN_JUGADORES = (
    "<div class='vacio'><b>Todavía no hay datos de jugadores.</b><br>"
    "Los goleadores salen de las estadísticas de FBref (minutos, goles y goles esperados por jugador). "
    "Esa descarga se hace desde la PC porque FBref bloquea las conexiones desde la nube. Cuando estén "
    "cargados, aquí aparecerán los 10 jugadores de cada equipo con más opciones de marcar.<br><br>"
    "No mostramos nombres inventados mientras tanto.</div>"
)


def jugadores(a: dict) -> None:
    p = a["partido"]
    g = a.get("goleadores") or {}
    if not g.get("local") and not g.get("visitante"):
        st.markdown(SIN_JUGADORES, unsafe_allow_html=True)
    else:
        st.markdown("### Posibles goleadores")
        st.caption("Probabilidad de que cada jugador marque al menos un gol, según sus minutos y su producción.")
        c = st.columns(2)
        for col, lado, color in ((c[0], "local", T.LOCAL), (c[1], "visitante", T.VISITANTE)):
            with col:
                st.markdown(f"**{p[lado]['nombre']}**")
                if g.get(lado):
                    st.plotly_chart(charts.goleadores(g[lado], color), config=T.CONFIG_PLOTLY, key=f"gol_{lado}")
                else:
                    st.caption("Sin datos de jugadores de este equipo.")

    xi = a.get("alineaciones")
    if xi:
        st.markdown("### Alineación usada")
        c = st.columns(2)
        for col, lado in zip(c, ("local", "visitante")):
            info = xi.get(lado)
            if not info:
                continue
            with col:
                st.markdown(f"**{p[lado]['nombre']}**")
                if info.get("aviso"):
                    st.caption(info["aviso"])
                st.dataframe(pd.DataFrame([{"Escrito": j["escrito"], "Jugador": j["jugador"] or "—"}
                                           for j in info["jugadores"]]), hide_index=True, width="stretch")


def _valor(nombre: str, v: float | None) -> str:
    if v is None:
        return "—"
    if "(1 = sí)" in nombre:
        return "Sí" if v >= 0.5 else "No"
    if nombre == "Elo":
        return f"{v:.0f}"
    return num(v, 0) if float(v).is_integer() else num(v, 1)


def factores(a: dict) -> None:
    p = a["partido"]
    nombres = (p["local"]["nombre"], p["visitante"]["nombre"])
    lista = a["factores"]

    st.markdown("### Cuánto movió cada factor la predicción")
    st.plotly_chart(charts.factores(lista, nombres), config=T.CONFIG_PLOTLY, key="factores")
    st.markdown(
        "<p class='nota'>Para cada grupo de variables se pregunta qué diría el modelo si este partido fuera "
        "normal en ese aspecto (su valor típico) y se resta. La barra es la diferencia entre lo que el factor le "
        "suma a la victoria local y lo que le suma a la visitante, en puntos porcentuales. Pasa el cursor para "
        "ver el detalle. Los factores se pisan entre sí, así que no suman la probabilidad final.</p>",
        unsafe_allow_html=True,
    )
    vacios = [f["factor"] for f in lista if f["sin_datos"]]
    if vacios:
        st.caption("Sin datos para este partido: " + ", ".join(vacios) + ".")

    st.markdown("### Contexto del partido")
    ctx = a["contexto"]
    izq, der = st.columns([1.6, 1])
    with izq:
        tabla = pd.DataFrame([{"": v["nombre"].replace(" (1 = sí)", ""), nombres[0]: _valor(v["nombre"], v["local"]),
                               nombres[1]: _valor(v["nombre"], v["visitante"])} for v in ctx["equipos"]])
        st.dataframe(tabla, hide_index=True, width="stretch")
    with der:
        hora = ctx.get("hora_local")
        filas = [
            ("Hora local", f"{int(hora):02d}:{round((hora % 1) * 60):02d}" if hora is not None else "Sin hora"),
            ("Campo neutral", "Sí" if ctx.get("campo_neutral") else "No"),
            ("Viaje del visitante", f"{num(ctx['distancia_viaje_km'], 0)} km"
             if ctx.get("distancia_viaje_km") is not None else "Sin coordenadas del estadio"),
            ("Partidos previos entre ellos", _valor("", ctx.get("partidos_previos_entre_ellos"))),
        ]
        st.markdown("".join(f"<div class='cifra' style='margin-bottom:.5rem'><div class='k'>{k}</div>"
                            f"<div class='d' style='font-size:1rem;color:{T.TEXTO}'>{v}</div></div>"
                            for k, v in filas), unsafe_allow_html=True)


def chat() -> None:
    st.markdown(
        "<div class='vacio'><b>El chat llega en la siguiente fase.</b><br>"
        "Va a responder preguntas sobre los datos de la base, por ejemplo: «¿cuántos goles hizo el Arsenal de "
        "local esta temporada?» o «¿cómo le fue al Betis después de jugar en Europa?». Usará la capa gratuita "
        "de Gemini y responderá solo con lo que esté en la base.</div>",
        unsafe_allow_html=True,
    )
    st.chat_input("Pregunta sobre los datos…", disabled=True)

