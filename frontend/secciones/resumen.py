"""Pestaña Resumen: el 1X2, el marcador más probable y qué tan segura es la predicción."""
from __future__ import annotations

import streamlit as st

from frontend import charts
from frontend import theme as T
from frontend.formato import enteros_que_suman_100, fecha_larga, num, pct

CONFIANZA = {
    "alta": "El favorito tiene 60 % o más.",
    "media": "El favorito tiene entre 45 y 60 %.",
    "baja": "Ningún resultado llega al 45 %.",
}


def texto_confianza(a: dict) -> tuple[str, str]:
    """Nivel y explicación. Si el análisis trae el acierto medido, se muestra."""
    c = a.get("confianza")
    if not c:  # análisis guardados antes de este cambio
        nivel = a["simulacion"]["confianza"]
        return nivel, CONFIANZA.get(nivel, "")
    detalle = c["definicion"]
    if c.get("acierto_historico") is not None:
        n = f"{c['partidos_historicos']:,}".replace(",", ".")
        detalle += f" Con esta confianza el favorito acertó {pct(c['acierto_historico'])} de {n} partidos de prueba."
    return c["nivel"], detalle


def cifra(titulo: str, valor: str, detalle: str = "", clase: str = "") -> str:
    return (f"<div class='cifra {clase}'><div class='k'>{titulo}</div><div class='v'>{valor}</div>"
            f"<div class='d'>{detalle}</div></div>")


def cabecera_partido(a: dict) -> None:
    p, g = a["partido"], a["goles_esperados"]
    detalles = [p["competicion_nombre"], fecha_larga(p["fecha"])]
    if p.get("hora"):
        detalles.append(f"{p['hora']} h")
    if p.get("estadio"):
        detalles.append(p["estadio"])
    if p.get("campo_neutral"):
        detalles.append("campo neutral")
    st.markdown(
        f"""<div class='marcador'>
          <div class='eq l'><span class='rol'>Local</span>{p['local']['nombre']}</div>
          <div class='centro'>
            <div class='xg'>{num(g['local'], 2)}<small>–</small>{num(g['visitante'], 2)}</div>
            goles esperados<br>{' · '.join(detalles)}
          </div>
          <div class='eq v'><span class='rol'>Visitante</span>{p['visitante']['nombre']}</div>
        </div>""",
        unsafe_allow_html=True,
    )


def mostrar(a: dict) -> None:
    p = a["partido"]
    nombres = (p["local"]["nombre"], p["visitante"]["nombre"])
    prob, rango = a["probabilidades"], a["rango_90"]
    enteros = a.get("porcentajes") or enteros_que_suman_100(prob)
    textos = {k: f"{v} %" for k, v in enteros.items()}

    real = a.get("resultado_real")
    if real:
        st.info(f"Este partido ya se jugó: **{nombres[0]} {real['goles_local']} – "
                f"{real['goles_visitante']} {nombres[1]}**. Sirve para comparar con lo que dice el modelo.")

    st.markdown("### Probabilidades")
    c = st.columns(3)
    for col, clave, titulo, clase in ((c[0], "local", f"Gana {nombres[0]}", "l"),
                                      (c[1], "empate", "Empate", "e"),
                                      (c[2], "visitante", f"Gana {nombres[1]}", "v")):
        lo, hi = rango[clave]
        col.markdown(cifra(titulo, textos[clave], f"entre {pct(lo)} y {pct(hi)}", clase),
                     unsafe_allow_html=True)
    st.plotly_chart(charts.barra_tres(prob, nombres, textos=textos), config=T.CONFIG_PLOTLY, key="barra_1x2")

    sim = a["simulacion"]
    marcador = a["marcador_mas_probable"]
    gmin, gmax = sim["goles_totales_90"]
    c = st.columns(4)
    c[0].markdown(cifra("Marcador más probable", marcador["marcador"].replace("-", " – "),
                        f"{pct(marcador['probabilidad'], 1)} de las veces"), unsafe_allow_html=True)
    nivel, detalle = texto_confianza(a)
    c[1].markdown(cifra("Confianza", f"<span class='etiqueta {nivel}'>{nivel}</span>", detalle),
                  unsafe_allow_html=True)
    c[2].markdown(cifra("Sorpresa", pct(sim["probabilidad_sorpresa"]),
                        "probabilidad de que gane el que no es favorito"), unsafe_allow_html=True)
    c[3].markdown(cifra("Goles en total", f"{gmin} a {gmax}", "en 9 de cada 10 partidos simulados"),
                  unsafe_allow_html=True)

    st.markdown("### Qué tan firme es la predicción")
    izq, der = st.columns([1.5, 1])
    with izq:
        st.plotly_chart(charts.rangos(prob, rango, nombres, textos=textos), config=T.CONFIG_PLOTLY, key="rangos")
    with der:
        n_sim = f"{sim['partidos_simulados']:,}".replace(",", ".")
        st.markdown(
            f"<p class='nota'>El punto es la probabilidad del modelo. La franja muestra cuánto se mueve si los "
            f"goles esperados cambian dentro de su margen de error: es el rango del 90 %, sacado de "
            f"{n_sim} partidos simulados.</p>",
            unsafe_allow_html=True,
        )
        frecuentes = " · ".join(f"<span style='white-space:nowrap'>{m['marcador'].replace('-', '–')} "
                                f"({pct(m['probabilidad'])})</span>"
                                for m in sim["marcadores_frecuentes"])
        st.markdown(f"<p class='nota'><b>Marcadores más repetidos en la simulación:</b> {frecuentes}</p>",
                    unsafe_allow_html=True)

    mercado = a.get("cuotas_usadas")
    if mercado:
        st.markdown("### Modelo frente a las casas de apuestas")
        st.caption("Probabilidades de las cuotas sin el margen de la casa.")
        st.plotly_chart(charts.barra_tres(mercado, nombres, textos={k: f"{v} %" for k, v in
                                                                  enteros_que_suman_100(mercado).items()}),
                        config=T.CONFIG_PLOTLY, key="barra_mercado")

    st.markdown(
        f"<p class='nota'>Modelo: {a['modelo'].replace('_', ' ')} · entrenado con partidos hasta "
        f"{a['modelos_entrenados_hasta']}"
        + (f" · versión {a['version_modelo']}" if a.get("version_modelo") else "")
        + (f" · análisis n.º {a['analisis_id']}" if a.get("analisis_id") else "") + "</p>",
        unsafe_allow_html=True,
    )
