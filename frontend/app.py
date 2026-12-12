"""Interfaz de Fútbol Predictivo ML (Streamlit).

Arrancar desde la carpeta del proyecto:
    streamlit run frontend/app.py

Sin la variable API_URL la API se carga dentro de la misma app (un solo
comando). Con API_URL=http://... habla con una API que ya está corriendo.
"""
from __future__ import annotations

import sys
from datetime import date
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
if str(RAIZ) not in sys.path:
    sys.path.insert(0, str(RAIZ))

import streamlit as st  # noqa: E402

from frontend import theme as T  # noqa: E402
from frontend.api_client import ApiError, Cliente  # noqa: E402
from frontend.formato import fecha_corta  # noqa: E402
from frontend.secciones import estadisticas, otras, resumen  # noqa: E402
from frontend.secciones.formulario import formulario  # noqa: E402

st.set_page_config(page_title="Fútbol Predictivo ML", page_icon="⚽", layout="wide",
                   initial_sidebar_state="collapsed")
st.markdown(T.CSS, unsafe_allow_html=True)


@st.cache_resource(show_spinner="Cargando 230.000 partidos y los modelos…")
def cliente() -> Cliente:
    return Cliente.desde_entorno()


def cabecera(salud: dict | None) -> None:
    if salud:
        estado = (f"<b>{salud['partidos']:,}</b> partidos · <b>{salud['competiciones']}</b> competiciones"
                  .replace(",", "."))
        ultimo = f"último partido en la base: <b>{fecha_corta(salud['ultimo_partido'])}</b>" \
            if salud.get("ultimo_partido") else ""
        if salud.get("historia_desde"):
            estado += f" (desde {salud['historia_desde'][:4]})"
    else:
        estado, ultimo = "", ""
    st.markdown(
        f"""<div class='cab'>
          <div><h1>Fútbol <span class='ac'>Predictivo</span></h1>
            <div class='sub'>Probabilidades de un partido con modelos entrenados en 22 temporadas de datos.</div></div>
          <div class='estado'>{estado}<br>{ultimo}</div>
        </div>""",
        unsafe_allow_html=True,
    )


def resultados(c: Cliente, a: dict, salud: dict) -> None:
    resumen.cabecera_partido(a)
    avisos = a.get("avisos") or []
    if avisos:
        with st.expander(f"Lo que conviene saber de este análisis ({len(avisos)})"):
            for x in avisos:
                st.markdown(f"- {x}")
    t = st.tabs(["Resumen", "Estadísticas y gráficos", "Jugadores", "Factores", "Chat"])
    with t[0]:
        resumen.mostrar(a)
    with t[1]:
        estadisticas.mostrar(a)
    with t[2]:
        otras.jugadores(a)
    with t[3]:
        otras.factores(a)
    with t[4]:
        otras.chat(c, a, salud.get("ia"))


def main() -> None:
    try:
        c = cliente()
        if getattr(c, "modo", None) == "http":
            with st.spinner("Despertando el servidor gratuito (la primera visita puede tardar hasta 2 minutos)…"):
                salud = c.salud_esperando()
        else:
            salud = c.salud()
    except ApiError as e:
        cabecera(None)
        st.error(e.mensaje)
        st.stop()
    except Exception as e:  # noqa: BLE001 - p. ej. falta data/futbol.db
        cabecera(None)
        st.error(f"No se pudo arrancar la API: {e}")
        st.caption("Revisa que existan data/futbol.db (scripts/update_data.py) y models/modelos.pkl "
                   "(scripts/train_models.py).")
        st.stop()

    cabecera(salud)
    if not salud.get("modelos_listos"):
        st.warning("Los modelos no están cargados: se pueden elegir equipos, pero no analizar. "
                   "Falta models/modelos.pkl (python scripts/train_models.py).")

    hoy = date.fromisoformat(salud["hoy"]) if salud.get("hoy") else date.today()
    izq, der = st.columns([1, 2.3], gap="large")
    with izq:
        pedido = formulario(c, hoy)
    with der:
        if pedido is not None:
            with st.spinner("Calculando las variables y simulando 10.000 partidos…"):
                try:
                    st.session_state["analisis"] = c.analizar(pedido)
                    st.session_state.pop("error", None)
                except ApiError as e:
                    st.session_state["error"] = e.mensaje
        if st.session_state.get("error"):
            st.error(st.session_state["error"])
        a = st.session_state.get("analisis")
        if a and a.get("analisis_id") and a.get("analisis_id") == st.session_state.get("guardado_cargado"):
            st.info("Este es el último análisis guardado de este partido. Si ya salió la alineación, "
                    "agrégala en el paso 4 y pulsa «Analizar partido»: el resto de los datos ya está puesto.")
        if a:
            resultados(c, a, salud)
        elif not st.session_state.get("error"):
            st.markdown(
                "<div class='vacio'><b>Elige un partido para empezar.</b><br>"
                "1. La competición.<br>2. El equipo local y el visitante: puedes escribir parte del nombre, "
                "con o sin tildes.<br>3. La fecha (de la temporada vigente) y, si la sabes, la hora.<br>"
                "4. Si ya salió la alineación, los titulares.<br>5. «Analizar partido». Tarda unos 10 segundos."
                "</div>",
                unsafe_allow_html=True,
            )


main()
