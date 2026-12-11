"""Gráficos Plotly de la interfaz.

Cada función recibe partes de la respuesta de /analizar y devuelve una
figura lista para ``st.plotly_chart``. No dependen de Streamlit, así que se
pueden probar solas.
"""
from __future__ import annotations

import plotly.graph_objects as go

from frontend import theme as T
from frontend.formato import fecha_corta, goles_totales, num, pct, puntos, puntos_partido

ALTO_BARRA = 58


def _fig(alto: int, **layout) -> go.Figure:
    fig = go.Figure()
    fig.update_layout(template=T.PLANTILLA, height=alto, **layout)
    return fig


# ---------------------------------------------------------------- 1X2
def barra_tres(valores: dict, nombres: tuple[str, str], textos: dict | None = None,
               alto: int = ALTO_BARRA, formato=pct) -> go.Figure:
    """Una barra partida en local / empate / visitante (probabilidades o conteos)."""
    local, visitante = nombres
    partes = [("local", local, T.LOCAL), ("empate", "Empate", T.EMPATE), ("visitante", visitante, T.VISITANTE)]
    total = sum(valores[k] for k, *_ in partes) or 1
    fig = _fig(alto, barmode="stack", showlegend=False, margin=dict(l=0, r=0, t=4, b=4))
    for clave, nombre, color in partes:
        v = valores[clave]
        texto = (textos or {}).get(clave, formato(v))
        fig.add_bar(
            x=[v / total], y=[""], orientation="h", name=nombre,
            marker=dict(color=color, line=dict(color=T.FONDO, width=2)),
            text=[f"<b>{texto}</b>" if v / total >= 0.07 else ""], textposition="inside",
            insidetextanchor="middle", textfont=dict(color="#ffffff", size=14, family=T.FUENTE_NUM),
            hovertemplate=f"{nombre}: {texto}<extra></extra>",
        )
    fig.update_xaxes(visible=False, range=[0, 1])
    fig.update_yaxes(visible=False)
    return fig


def rangos(prob: dict, rango: dict, nombres: tuple[str, str], textos: dict | None = None) -> go.Figure:
    """Punto = probabilidad del modelo; segmento = intervalo del 90 %.
    textos: etiquetas ya redondeadas (para que coincidan con las tarjetas)."""
    local, visitante = nombres
    filas = [("visitante", f"Gana {visitante}", T.VISITANTE), ("empate", "Empate", T.EMPATE),
             ("local", f"Gana {local}", T.LOCAL)]
    fig = _fig(200, showlegend=False, margin=dict(l=0, r=16, t=24, b=8))
    for clave, nombre, color in filas:
        lo, hi = rango[clave]
        fig.add_scatter(x=[lo, hi], y=[nombre, nombre], mode="lines", line=dict(color=color, width=6),
                        opacity=0.45, hoverinfo="skip")
        fig.add_scatter(
            x=[prob[clave]], y=[nombre], mode="markers+text",
            marker=dict(color=color, size=13, line=dict(color=T.FONDO, width=2)),
            text=[(textos or {}).get(clave, pct(prob[clave]))], textposition="top center", textfont=dict(color=T.TEXTO, size=12),
            hovertemplate=f"{nombre}<br>Modelo: {pct(prob[clave], 1)}<br>"
                          f"Rango del 90 %: {pct(lo)} a {pct(hi)}<extra></extra>",
        )
    fig.update_xaxes(range=[0, 1], tickformat=".0%", dtick=0.2, showgrid=True)
    fig.update_yaxes(showgrid=False, range=[-0.5, 2.75])
    return fig


# ---------------------------------------------------------------- goles
def mapa_marcadores(mapa: list[list[float]], nombres: tuple[str, str], marcador: str | None = None) -> go.Figure:
    local, visitante = nombres
    n = len(mapa)
    etiquetas = [str(i) if i < n - 1 else f"{i}+" for i in range(n)]
    hover = [[f"{local} {i} – {j} {visitante}<br>{pct(p, 1)}" for j, p in enumerate(fila)]
             for i, fila in enumerate(mapa)]
    tope = max(max(f) for f in mapa) or 1
    fig = _fig(430, margin=dict(l=8, r=8, t=8, b=8))
    fig.add_heatmap(
        z=mapa, x=etiquetas, y=etiquetas, customdata=hover, hovertemplate="%{customdata}<extra></extra>",
        colorscale=[[i / (len(T.RAMPA) - 1), c] for i, c in enumerate(T.RAMPA)], zmin=0, zmax=tope,
        showscale=False, xgap=2, ygap=2,
    )
    # Texto de cada casilla: oscuro sobre las celdas claras, claro sobre las oscuras
    for i, fila in enumerate(mapa):
        for j, p in enumerate(fila):
            if p >= 0.01:
                fig.add_annotation(x=etiquetas[j], y=etiquetas[i], text=pct(p), showarrow=False,
                                   font=dict(size=13, family=T.FUENTE_NUM,
                                             color=T.FONDO if p / tope > 0.62 else T.TEXTO))
    if marcador and "-" in marcador:
        gl, gv = (int(x) for x in marcador.split("-"))
        if gl < n and gv < n:
            fig.add_shape(type="rect", x0=gv - 0.5, x1=gv + 0.5, y0=gl - 0.5, y1=gl + 0.5,
                          line=dict(color=T.ACENTO, width=2))
    fig.update_xaxes(title=f"Goles de {visitante}", side="top", showgrid=False, type="category")
    fig.update_yaxes(title=f"Goles de {local}", autorange="reversed", showgrid=False, type="category")
    return fig


def distribucion_goles(mapa: list[list[float]], mas_de_2_5: float) -> go.Figure:
    dist = goles_totales(mapa)[:9]
    x = [str(i) for i in range(len(dist))]
    x[-1] = f"{len(dist) - 1}+"
    colores = [T.LOCAL if i <= 2 else T.ACENTO for i in range(len(dist))]
    fig = _fig(300, showlegend=False, margin=dict(l=8, r=8, t=30, b=8))
    fig.add_bar(x=x, y=dist, marker=dict(color=colores, cornerradius=4),
                text=[pct(p) if p >= 0.04 else "" for p in dist], textposition="outside",
                textfont=dict(color=T.TEXTO_SUAVE, size=11), cliponaxis=False,
                hovertemplate="%{x} goles: %{y:.1%}<extra></extra>")
    fig.add_annotation(x=1, y=1.08, xref="paper", yref="paper", xanchor="right", showarrow=False,
                       text=f"<span style='color:{T.ACENTO}'>■</span> Más de 2,5 goles: <b>{pct(mas_de_2_5)}</b>",
                       font=dict(size=12, color=T.TEXTO))
    fig.update_yaxes(tickformat=".0%", showgrid=True, rangemode="tozero")
    fig.update_xaxes(title="Goles en total", showgrid=False, type="category")
    return fig


# ---------------------------------------------------------------- forma
def forma(local: list[dict], visitante: list[dict], nombres: tuple[str, str]) -> go.Figure:
    """Puntos acumulados en los últimos 10 partidos de cada equipo (del más viejo al último)."""
    fig = _fig(330, margin=dict(l=8, r=110, t=30, b=8), hovermode="closest")
    finales = []
    for partidos, nombre, color in ((local, nombres[0], T.LOCAL), (visitante, nombres[1], T.VISITANTE)):
        if not partidos:
            continue
        partidos = sorted(partidos, key=lambda p: p["fecha"])[-10:]
        acumulado, total = [], 0
        for p in partidos:
            total += puntos_partido(p["resultado"])
            acumulado.append(total)
        x = list(range(11 - len(partidos), 11))
        hover = [f"{fecha_corta(p['fecha'])} · {'en casa' if p['condicion'] == 'L' else 'fuera'} "
                 f"vs {p['rival']}<br><b>{p['goles_a_favor']}–{p['goles_en_contra']}</b> ({p['resultado']})"
                 f" · {a} pts acumulados" for p, a in zip(partidos, acumulado)]
        fig.add_scatter(
            x=x, y=acumulado, mode="lines+markers", name=nombre, line=dict(color=color, width=2),
            marker=dict(size=9, color=[T.RESULTADO[p["resultado"]] for p in partidos],
                        line=dict(color=color, width=2)),
            customdata=hover, hovertemplate="%{customdata}<extra>" + nombre + "</extra>",
        )
        finales.append((x[-1], acumulado[-1], nombre))
    # Nombre al final de cada línea; si terminan casi en el mismo valor se separan
    desplazar = len(finales) == 2 and abs(finales[0][1] - finales[1][1]) < 2
    for k, (xf, yf, nombre) in enumerate(finales):
        dy = 0
        if desplazar:
            arriba = finales[k][1] > finales[1 - k][1] or (finales[k][1] == finales[1 - k][1] and k == 0)
            dy = 9 if arriba else -9
        fig.add_annotation(x=xf, y=yf, text=f"<b>{nombre}</b> {yf}", showarrow=False, xanchor="left",
                           xshift=10, yshift=dy, font=dict(color=T.TEXTO, size=12))
    fig.update_xaxes(tickvals=[1, 10], ticktext=["hace 10", "último"], range=[0.6, 10.4], showgrid=False)
    fig.update_yaxes(title="Puntos acumulados", rangemode="tozero")
    fig.update_layout(showlegend=False)
    return fig


def comparacion(local: dict, visitante: dict, nombres: tuple[str, str]) -> go.Figure:
    """Promedios por partido de los dos equipos, lado a lado."""
    medidas = [("goles_a_favor", "Goles a favor"), ("goles_en_contra", "Goles en contra"),
               ("corners_a_favor", "Córners a favor"), ("corners_en_contra", "Córners en contra")]
    medidas = [(k, n) for k, n in medidas if local.get(k) is not None or visitante.get(k) is not None]
    fig = _fig(300, barmode="group", bargap=0.3, bargroupgap=0.08, margin=dict(l=8, r=8, t=36, b=8))
    for datos, nombre, color in ((local, nombres[0], T.LOCAL), (visitante, nombres[1], T.VISITANTE)):
        y = [datos.get(k) for k, _ in medidas]
        fig.add_bar(x=[n for _, n in medidas], y=y, name=nombre, marker=dict(color=color, cornerradius=4),
                    text=[num(v) for v in y], textposition="outside", cliponaxis=False,
                    textfont=dict(color=T.TEXTO_SUAVE, size=11),
                    hovertemplate=nombre + "<br>%{x}: %{y:.2f} por partido<extra></extra>")
    fig.update_yaxes(title="Por partido", rangemode="tozero")
    fig.update_xaxes(showgrid=False)
    return fig


# ---------------------------------------------------------------- córners
def corners(c: dict, nombres: tuple[str, str]) -> go.Figure:
    fig = _fig(150, showlegend=False, margin=dict(l=8, r=40, t=8, b=8))
    filas = [(nombres[1], c["esperados_visitante"], T.VISITANTE), (nombres[0], c["esperados_local"], T.LOCAL)]
    fig.add_bar(y=[f[0] for f in filas], x=[f[1] for f in filas], orientation="h",
                marker=dict(color=[f[2] for f in filas], cornerradius=4),
                text=[num(f[1]) for f in filas], textposition="outside", cliponaxis=False,
                textfont=dict(color=T.TEXTO, size=13, family=T.FUENTE_NUM),
                hovertemplate="%{y}: %{x:.1f} córners esperados<extra></extra>")
    fig.update_xaxes(showgrid=False, visible=False, rangemode="tozero")
    fig.update_yaxes(showgrid=False)
    return fig


# ---------------------------------------------------------------- jugadores
def goleadores(lista: list[dict], color: str) -> go.Figure:
    lista = sorted(lista, key=lambda g: g["probabilidad_marcar"])[-10:]
    fig = _fig(40 + 34 * len(lista), showlegend=False, margin=dict(l=8, r=48, t=8, b=8))
    fig.add_bar(
        y=[g["jugador"] for g in lista], x=[g["probabilidad_marcar"] for g in lista], orientation="h",
        marker=dict(color=color, cornerradius=4), text=[pct(g["probabilidad_marcar"]) for g in lista],
        textposition="outside", cliponaxis=False, textfont=dict(color=T.TEXTO, size=12),
        customdata=[[g.get("posicion") or "—", g["goles_esperados"]] for g in lista],
        hovertemplate="%{y} (%{customdata[0]})<br>Prob. de marcar: %{x:.0%}"
                      "<br>Goles esperados: %{customdata[1]:.2f}<extra></extra>",
    )
    fig.update_xaxes(visible=False, rangemode="tozero")
    fig.update_yaxes(showgrid=False)
    return fig


# ---------------------------------------------------------------- factores
def inclinacion(f: dict) -> float:
    """Hacia quién inclina un factor: positivo = local, negativo = visitante (puntos)."""
    return f["impacto_local"] - f["impacto_visitante"]


def factores(lista: list[dict], nombres: tuple[str, str]) -> go.Figure:
    con_datos = [f for f in lista if not f["sin_datos"]]
    con_datos.sort(key=lambda f: abs(inclinacion(f)))
    valores = [inclinacion(f) for f in con_datos]
    tope = max([abs(v) for v in valores] + [2.0]) * 1.25
    fig = _fig(60 + 38 * len(con_datos), showlegend=False, margin=dict(l=8, r=8, t=34, b=8))
    fig.add_bar(
        y=[f["factor"] for f in con_datos], x=valores, orientation="h",
        marker=dict(color=[T.LOCAL if v >= 0 else T.VISITANTE for v in valores], cornerradius=4),
        text=[puntos(v) for v in valores], textposition="outside", cliponaxis=False,
        textfont=dict(color=T.TEXTO, size=12),
        customdata=[[f["descripcion"], puntos(f["impacto_local"]), puntos(f["impacto_empate"]),
                     puntos(f["impacto_visitante"])] for f in con_datos],
        hovertemplate="<b>%{y}</b><br>%{customdata[0]}<br><br>Victoria local: %{customdata[1]} pts"
                      "<br>Empate: %{customdata[2]} pts<br>Victoria visitante: %{customdata[3]} pts"
                      "<extra></extra>",
    )
    fig.add_vline(x=0, line=dict(color=T.TEXTO_SUAVE, width=1))
    fig.update_xaxes(range=[-tope, tope], showgrid=True, zeroline=False, ticksuffix=" pts")
    fig.update_yaxes(showgrid=False)
    fig.add_annotation(x=0, y=1, xref="paper", yref="paper", yanchor="bottom", yshift=8, showarrow=False,
                       xanchor="left", text=f"<span style='color:{T.VISITANTE}'>■</span> ← a favor de {nombres[1]}", font=dict(color=T.TEXTO_SUAVE, size=12))
    fig.add_annotation(x=1, y=1, xref="paper", yref="paper", yanchor="bottom", yshift=8, showarrow=False,
                       xanchor="right", text=f"a favor de {nombres[0]} → <span style='color:{T.LOCAL}'>■</span>", font=dict(color=T.TEXTO_SUAVE, size=12))
    return fig
