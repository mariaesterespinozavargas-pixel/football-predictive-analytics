"""Pestaña Estadísticas y gráficos: marcadores, goles, forma, local/visitante,
córners e historial directo."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from frontend import charts
from frontend import theme as T
from frontend.formato import fecha_corta, num, pct
from frontend.secciones.resumen import cifra

VENTANAS = {
    "temporada_en_esta_condicion": "Temporada, local en casa / visitante fuera",
    "ultimos_10_en_esta_condicion": "Últimos 10 en esa condición",
    "temporada": "Toda la temporada",
    "ultimos_10": "Últimos 10 partidos",
}


def tira_forma(partidos: list[dict]) -> str:
    ultimos = sorted(partidos, key=lambda p: p["fecha"])[-10:]
    letras = "".join(
        f"<i style='background:{T.RESULTADO[p['resultado']]}' title='{fecha_corta(p['fecha'])} "
        f"vs {p['rival']} {p['goles_a_favor']}-{p['goles_en_contra']}'>{p['resultado']}</i>"
        for p in ultimos)
    return f"<span class='forma'>{letras}</span>"


def mostrar(a: dict) -> None:
    p, est = a["partido"], a["estadisticas"]
    nombres = (p["local"]["nombre"], p["visitante"]["nombre"])

    # ------------------------------------------------ marcadores y goles
    st.markdown("### Marcadores")
    izq, der = st.columns([1.05, 1])
    with izq:
        st.plotly_chart(charts.mapa_marcadores(a["mapa_marcadores"], nombres, a["marcador_mas_probable"]["marcador"]),
                        config=T.CONFIG_PLOTLY, key="mapa")
        st.caption("Probabilidad de cada marcador exacto. El recuadro verde es el más probable.")
    with der:
        st.plotly_chart(charts.distribucion_goles(a["mapa_marcadores"], a["mercados"]["mas_de_2_5_goles"]),
                        config=T.CONFIG_PLOTLY, key="goles")
        c = st.columns(2)
        c[0].markdown(cifra("Más de 2,5 goles", pct(a["mercados"]["mas_de_2_5_goles"])), unsafe_allow_html=True)
        c[1].markdown(cifra("Ambos marcan", pct(a["mercados"]["ambos_marcan"])), unsafe_allow_html=True)

    # ------------------------------------------------ forma
    st.markdown("### Forma reciente")
    st.markdown(
        f"<p class='nota'><b style='color:{T.TEXTO}'>{nombres[0]}</b> {tira_forma(est['local']['ultimos_partidos'])}"
        f"&nbsp;&nbsp;&nbsp;<b style='color:{T.TEXTO}'>{nombres[1]}</b> "
        f"{tira_forma(est['visitante']['ultimos_partidos'])}</p>",
        unsafe_allow_html=True,
    )
    st.plotly_chart(charts.forma(est["local"]["ultimos_partidos"], est["visitante"]["ultimos_partidos"], nombres),
                    config=T.CONFIG_PLOTLY, key="forma")
    st.caption("Puntos sumados en los últimos 10 partidos de cada equipo, en todas las competiciones de la base. "
               "El color de cada punto es el resultado: verde ganó, gris empató, rojo perdió.")

    # ------------------------------------------------ local vs visitante
    st.markdown("### Local contra visitante")
    ventana = st.segmented_control("Periodo", list(VENTANAS), format_func=VENTANAS.get,
                                   default="temporada_en_esta_condicion", key="ventana",
                                   label_visibility="collapsed") or "temporada_en_esta_condicion"
    rl, rv = est["local"][ventana], est["visitante"][ventana]
    st.plotly_chart(charts.comparacion(rl, rv, nombres), config=T.CONFIG_PLOTLY, key="comparacion")
    c = st.columns(2)
    for col, r, nombre, clase in ((c[0], rl, nombres[0], "l"), (c[1], rv, nombres[1], "v")):
        col.markdown(cifra(f"{nombre} · puntos por partido", num(r["puntos_por_partido"], 2),
                           f"{r['partidos']} partidos: {r['victorias']} G, {r['empates']} E, {r['derrotas']} P",
                           clase), unsafe_allow_html=True)

    # ------------------------------------------------ córners
    st.markdown("### Córners")
    co = a.get("corners")
    if co is None:
        st.markdown("<div class='vacio'>Esta competición no tiene datos de córners en la fuente, así que no hay "
                    "predicción de córners para este partido.</div>", unsafe_allow_html=True)
    else:
        st.plotly_chart(charts.corners(co, nombres), config=T.CONFIG_PLOTLY, key="corners")
        k = st.columns(3)
        k[0].markdown(cifra("Córners esperados", num(co["esperados_total"])), unsafe_allow_html=True)
        k[1].markdown(cifra("Más de 9,5", pct(co["mas_de_9_5"])), unsafe_allow_html=True)
        k[2].markdown(cifra("Más de 10,5", pct(co["mas_de_10_5"])), unsafe_allow_html=True)

    # ------------------------------------------------ historial directo
    st.markdown("### Historial directo")
    h = est["historial_directo"]
    if not h["partidos"]:
        st.markdown("<div class='vacio'>No hay partidos entre estos dos equipos en la base (desde 2005).</div>",
                    unsafe_allow_html=True)
        return
    cuenta = {"local": h["victorias_equipo_local"], "empate": h["empates"],
              "visitante": h["victorias_equipo_visitante"]}
    textos = {"local": f"{cuenta['local']} {nombres[0]}", "empate": f"{cuenta['empate']} empates",
              "visitante": f"{cuenta['visitante']} {nombres[1]}"}
    st.plotly_chart(charts.barra_tres(cuenta, nombres, textos=textos), config=T.CONFIG_PLOTLY, key="h2h")
    tabla = pd.DataFrame([
        {"Fecha": fecha_corta(x["fecha"]), "Comp.": x["competicion"], "Local": x["local"],
         "Marcador": f"{x['goles_local']} – {x['goles_visitante']}", "Visitante": x["visitante"]}
        for x in sorted(h["partidos"], key=lambda x: x["fecha"], reverse=True)
    ])
    st.dataframe(tabla, hide_index=True, width="stretch")
