"""Colores, tipografía y estilo de los gráficos.

Todo lo visual vive aquí para que la app y los gráficos usen los mismos
valores. Los tres colores de resultado (local, empate, visitante) se
comprobaron para daltonismo sobre el fondo oscuro.
"""
from __future__ import annotations

import plotly.graph_objects as go
import plotly.io as pio

# Superficies y texto
FONDO = "#0d1116"
PANEL = "#161c24"
BORDE = "#242d38"
TEXTO = "#e7ecf1"
TEXTO_SUAVE = "#8d99a6"
REJILLA = "#1f2731"

# Resultado: el local siempre azul, el visitante siempre naranja
LOCAL = "#338ced"
EMPATE = "#7d8a96"
VISITANTE = "#e76624"
ACENTO = "#c8f169"

# Rampa de un solo tono (azul) para el mapa de marcadores
RAMPA = ["#161c24", "#0f4a96", "#1b64be", "#257de0", "#519ced", "#9dc8f7", "#cce3fd"]

# Resultado de un partido jugado (G/E/P). Van siempre con su letra.
RESULTADO = {"G": "#2fb36d", "E": "#7d8a96", "P": "#d9534f"}

FUENTE = "'Source Sans Pro', 'Source Sans 3', 'Segoe UI', Roboto, Helvetica, Arial, sans-serif"
FUENTE_NUM = "'Barlow Condensed', 'Arial Narrow', 'Segoe UI', sans-serif"


def _plantilla() -> go.layout.Template:
    t = go.layout.Template()
    t.layout = go.Layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family=FUENTE, color=TEXTO, size=13),
        margin=dict(l=8, r=8, t=36, b=8),
        hoverlabel=dict(bgcolor=PANEL, bordercolor=BORDE, font=dict(family=FUENTE, color=TEXTO, size=12)),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0,
                    font=dict(color=TEXTO_SUAVE, size=12), bgcolor="rgba(0,0,0,0)"),
        xaxis=dict(gridcolor=REJILLA, zerolinecolor=BORDE, linecolor=BORDE, tickfont=dict(color=TEXTO_SUAVE),
                   title=dict(font=dict(color=TEXTO_SUAVE, size=12))),
        yaxis=dict(gridcolor=REJILLA, zerolinecolor=BORDE, linecolor=BORDE, tickfont=dict(color=TEXTO_SUAVE),
                   title=dict(font=dict(color=TEXTO_SUAVE, size=12))),
        title=dict(font=dict(size=14, color=TEXTO), x=0, xanchor="left"),
        bargap=0.35,
        separators=",.",
    )
    return t


pio.templates["futbol"] = _plantilla()
PLANTILLA = "futbol"

# Opciones del gráfico en Streamlit: sin la barra de herramientas de Plotly
CONFIG_PLOTLY = {"displayModeBar": False, "responsive": True}

CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Barlow+Condensed:wght@500;600;700&display=swap');

.block-container {{ padding-top: 2.2rem; max-width: 1400px; }}
header[data-testid="stHeader"] {{ background: transparent; }}

/* Cabecera */
.cab {{ display:flex; align-items:flex-end; justify-content:space-between; gap:1rem;
       border-bottom:1px solid {BORDE}; padding-bottom:.9rem; margin-bottom:1.4rem; }}
.cab h1 {{ font-family:{FUENTE_NUM}; font-weight:700; font-size:2.1rem; letter-spacing:.01em;
          margin:0; padding:0; line-height:1; text-transform:uppercase; color:{TEXTO} !important; }}
.cab h1 .ac {{ color:{ACENTO} !important; }}
.cab .sub {{ color:{TEXTO_SUAVE}; font-size:.85rem; margin-top:.35rem; }}
.cab .estado {{ color:{TEXTO_SUAVE}; font-size:.78rem; text-align:right; line-height:1.5; }}
.cab .estado b {{ color:{TEXTO}; font-weight:600; }}

/* Pasos del formulario */
.paso {{ display:flex; align-items:center; gap:.6rem; margin:.4rem 0 .5rem 0; }}
.paso .n {{ font-family:{FUENTE_NUM}; font-weight:700; font-size:.95rem; width:1.6rem; height:1.6rem;
           border-radius:50%; display:inline-flex; align-items:center; justify-content:center;
           border:1px solid {BORDE}; color:{TEXTO_SUAVE}; }}
.paso.ok .n {{ background:{ACENTO}; border-color:{ACENTO}; color:{FONDO}; }}
.paso .t {{ font-weight:600; font-size:.95rem; }}
.paso .o {{ color:{TEXTO_SUAVE}; font-size:.8rem; }}

/* Marcador del partido */
.marcador {{ background:{PANEL}; border:1px solid {BORDE}; border-radius:10px; padding:1.1rem 1.4rem;
            display:grid; grid-template-columns:1fr auto 1fr; align-items:center; gap:1rem; }}
.marcador .eq {{ font-family:{FUENTE_NUM}; font-weight:700; font-size:1.9rem; text-transform:uppercase;
                line-height:1.05; }}
.marcador .eq.l {{ border-left:4px solid {LOCAL}; padding-left:.7rem; }}
.marcador .eq.v {{ border-right:4px solid {VISITANTE}; padding-right:.7rem; text-align:right; }}
.marcador .rol {{ display:block; font-family:{FUENTE}; font-weight:500; font-size:.72rem; color:{TEXTO_SUAVE};
                 letter-spacing:.08em; text-transform:uppercase; margin-bottom:.2rem; }}
.marcador .centro {{ text-align:center; color:{TEXTO_SUAVE}; font-size:.8rem; line-height:1.5; }}
.marcador .centro .xg {{ font-family:{FUENTE_NUM}; font-size:2.3rem; font-weight:600; color:{TEXTO}; line-height:1; }}
.marcador .centro .xg small {{ font-size:1.6rem; color:{TEXTO_SUAVE}; margin:0 .35rem; }}

/* Tarjetas de cifras */
.cifra {{ background:{PANEL}; border:1px solid {BORDE}; border-radius:10px; padding:.85rem 1rem; height:100%; }}
.cifra .k {{ color:{TEXTO_SUAVE}; font-size:.75rem; letter-spacing:.06em; text-transform:uppercase; }}
.cifra .v {{ font-family:{FUENTE_NUM}; font-weight:600; font-size:2.2rem; line-height:1.1; }}
.cifra .d {{ color:{TEXTO_SUAVE}; font-size:.78rem; }}
.cifra.l {{ border-top:3px solid {LOCAL}; }}
.cifra.e {{ border-top:3px solid {EMPATE}; }}
.cifra.v {{ border-top:3px solid {VISITANTE}; }}

.etiqueta {{ display:inline-block; font-size:.72rem; font-weight:600; letter-spacing:.05em;
            text-transform:uppercase; padding:.15rem .5rem; border-radius:4px; border:1px solid {BORDE};
            color:{TEXTO_SUAVE}; }}
.etiqueta.alta {{ color:{FONDO}; background:{ACENTO}; border-color:{ACENTO}; }}
.etiqueta.media {{ color:{TEXTO}; border-color:{TEXTO_SUAVE}; }}

.vacio {{ border:1px dashed {BORDE}; border-radius:10px; padding:1.4rem 1.5rem; color:{TEXTO_SUAVE};
         font-size:.9rem; line-height:1.6; }}
.vacio b {{ color:{TEXTO}; }}

.nota, p.nota {{ color:{TEXTO_SUAVE}; font-size:.86rem !important; line-height:1.55; }}
.forma {{ display:inline-flex; gap:3px; }}
.forma i {{ font-style:normal; font-family:{FUENTE_NUM}; font-weight:700; font-size:.8rem; width:1.35rem;
           height:1.35rem; display:inline-flex; align-items:center; justify-content:center; border-radius:3px;
           color:{FONDO}; }}

/* Pestañas */
.stTabs [data-baseweb="tab-list"] {{ gap:1.4rem; border-bottom:1px solid {BORDE}; }}
.stTabs [data-baseweb="tab"] {{ padding:.55rem 0; font-weight:600; }}
.stTabs [aria-selected="true"] {{ color:{ACENTO}; }}

button[kind="primary"] {{ color:{FONDO} !important; font-weight:700; letter-spacing:.02em; }}
button[kind="primary"] p {{ color:{FONDO} !important; font-weight:700; }}

h3 {{ font-family:{FUENTE_NUM}; font-weight:600; text-transform:uppercase; letter-spacing:.03em; font-size:1.2rem !important; }}
div[data-testid="stExpander"] details {{ border-color:{BORDE}; }}

@media (max-width: 640px) {{
  .cab {{ flex-direction:column; align-items:flex-start; }}
  .cab .estado {{ text-align:left; }}
  .marcador {{ grid-template-columns:1fr 1fr; padding:.9rem 1rem; }}
  .marcador .centro {{ grid-column:1 / span 2; grid-row:2; }}
  .marcador .eq {{ font-size:1.3rem; }}
  .cifra .v {{ font-size:1.8rem; }}
}}
</style>
"""
