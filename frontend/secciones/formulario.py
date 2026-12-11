"""Los cinco pasos para armar el partido: competición, equipos, fecha y estadio,
alineación (opcional) y el botón de analizar."""
from __future__ import annotations

from datetime import date, time

import pandas as pd
import streamlit as st

from frontend.api_client import ApiError, Cliente
from frontend.formato import etiqueta_equipo, fecha_por_defecto, lineas_a_nombres, rango_temporada


def paso(n: int, titulo: str, hecho: bool, opcional: bool = False) -> None:
    extra = "<span class='o'>opcional</span>" if opcional else ""
    st.markdown(
        f"<div class='paso{' ok' if hecho else ''}'><span class='n'>{n}</span>"
        f"<span class='t'>{titulo}</span>{extra}</div>",
        unsafe_allow_html=True,
    )


@st.cache_data(ttl=3600, show_spinner=False)
def _competiciones(_cliente: Cliente) -> list[dict]:
    return _cliente.competiciones()


@st.cache_data(ttl=3600, show_spinner=False)
def _equipos(_cliente: Cliente, competicion: str) -> dict:
    return _cliente.equipos(competicion)


def buscar_equipo(cliente: Cliente, competicion: str, texto: str) -> dict | None:
    """Texto escrito a mano -> el equipo que mejor coincide (con alias y sin tildes)."""
    encontrados = cliente.equipos(competicion, buscar=texto, limite=1)["equipos"]
    return encontrados[0] if encontrados else None


def _elegir_equipo(cliente: Cliente, rotulo: str, clave: str, competicion: str,
                   equipos: list[dict]) -> dict | None:
    por_etiqueta = {etiqueta_equipo(e): e for e in equipos}
    elegido = st.selectbox(
        rotulo, list(por_etiqueta), index=None, key=f"{clave}_{competicion}",
        placeholder="Escribe para buscar…", accept_new_options=True,
    )
    if elegido is None:
        return None
    if elegido in por_etiqueta:
        return por_etiqueta[elegido]
    # Texto libre: se busca con los alias y sin tildes ("atletico" -> Ath Madrid)
    try:
        equipo = buscar_equipo(cliente, competicion, elegido)
    except ApiError as e:
        st.error(e.mensaje)
        return None
    if equipo is None:
        st.error(f"No encontré «{elegido}» en esta competición.")
        return None
    st.caption(f"«{elegido}» → **{equipo['nombre']}**")
    return equipo


def _leer_captura(cliente: Cliente, local: dict, visitante: dict, fecha: date) -> None:
    """Callback del botón: lee la captura y rellena los cuadros de texto antes de dibujarlos."""
    archivo = st.session_state.get("captura")
    if archivo is None:
        return
    try:
        res = cliente.captura(local["id"], visitante["id"], archivo.getvalue(), archivo.type or "image/png", fecha)
    except ApiError as e:
        st.session_state["captura_leida"] = {"error": e.mensaje, "equipos": (local["id"], visitante["id"])}
        return
    xi = res["alineacion"]
    st.session_state["xi_local"] = "\n".join(j["escrito"] for j in xi["local"]["jugadores"])
    st.session_state["xi_visitante"] = "\n".join(j["escrito"] for j in xi["visitante"]["jugadores"])
    st.session_state["captura_leida"] = res | {"equipos": (local["id"], visitante["id"])}


def tabla_revision(info: dict) -> pd.DataFrame:
    return pd.DataFrame([{"Leído": j["escrito"], "En la plantilla": j["jugador"] or "—",
                          "Coincidencia": j["coincidencia"], "Revisar": "⚠" if j["dudoso"] else ""}
                         for j in info["jugadores"]])


def _alineacion(cliente: Cliente, local: dict, visitante: dict, fecha: date) -> tuple[list[str], list[str]]:
    st.file_uploader(
        "Captura de la alineación", type=["png", "jpg", "jpeg", "webp"], key="captura",
        help="Una captura de Google (o de otra web) con los titulares de los dos equipos.",
    )
    if st.session_state.get("captura") is not None:
        st.image(st.session_state["captura"], width=320)
        st.button("Leer captura", key="leer_captura", on_click=_leer_captura,
                  args=(cliente, local, visitante, fecha))
    leida = st.session_state.get("captura_leida")
    if leida and leida.get("equipos") == (local["id"], visitante["id"]):
        if "error" in leida:
            st.error(leida["error"])
        else:
            metodo = "Gemini" if leida["metodo"] == "gemini" else "el lector local (EasyOCR)"
            st.caption(f"Leída con {metodo}. Revisa los nombres y corrígelos abajo si hace falta; "
                       "los marcados con ⚠ son dudosos.")
            for aviso in leida["avisos"]:
                st.caption(aviso)
            c1, c2 = st.columns(2)
            for col, lado in ((c1, "local"), (c2, "visitante")):
                info = leida["alineacion"][lado]
                if info["aviso"]:
                    col.caption(info["aviso"])
                if info["jugadores"]:
                    col.dataframe(tabla_revision(info), hide_index=True, width="stretch")

    c1, c2 = st.columns(2)
    texto_l = c1.text_area(f"Titulares de {local['nombre']}", key="xi_local", height=170,
                           placeholder="Un nombre por línea (hasta 11)")
    texto_v = c2.text_area(f"Titulares de {visitante['nombre']}", key="xi_visitante", height=170,
                           placeholder="Un nombre por línea (hasta 11)")
    xi_l, xi_v = lineas_a_nombres(texto_l), lineas_a_nombres(texto_v)

    if (xi_l or xi_v) and st.button("Comprobar nombres", key="comprobar"):
        try:
            res = cliente.alineacion(local["id"], visitante["id"], xi_l, xi_v, fecha)
        except ApiError as e:
            st.error(e.mensaje)
        else:
            for lado, col, equipo in (("local", c1, local), ("visitante", c2, visitante)):
                info = res[lado]
                if info["aviso"]:
                    col.caption(info["aviso"])
                if info["jugadores"]:
                    col.dataframe(
                        pd.DataFrame([{"Escrito": j["escrito"], "En la plantilla": j["jugador"] or "—",
                                       "Coincidencia": j["coincidencia"]} for j in info["jugadores"]]),
                        hide_index=True, width="stretch",
                    )
    return xi_l, xi_v


def formulario(cliente: Cliente, hoy: date) -> dict | None:
    """Dibuja los pasos y devuelve el pedido para /analizar cuando se pulsa el botón."""
    try:
        comps = _competiciones(cliente)
    except ApiError as e:
        st.error(e.mensaje)
        return None

    # ------------------------------------------------ 1. competición
    comp_sel = st.session_state.get("competicion")
    paso(1, "Competición", comp_sel is not None)
    por_codigo = {c["codigo"]: c for c in comps}
    codigo = st.selectbox(
        "Competición", list(por_codigo), index=None, key="competicion", label_visibility="collapsed",
        format_func=lambda k: f"{por_codigo[k]['nombre']}  ·  {por_codigo[k]['pais'] or 'Europa'}",
        placeholder="Elige la liga o la copa",
    )
    if codigo is None:
        return None
    comp = por_codigo[codigo]
    try:
        datos = _equipos(cliente, codigo)
    except ApiError as e:
        st.error(e.mensaje)
        return None
    if datos.get("aviso"):
        st.caption(datos["aviso"])

    # ------------------------------------------------ 2. equipos
    hecho2 = bool(st.session_state.get(f"local_{codigo}") and st.session_state.get(f"visitante_{codigo}"))
    paso(2, "Equipos", hecho2)
    c1, c2 = st.columns(2)
    with c1:
        local = _elegir_equipo(cliente, "Local", "local", codigo, datos["equipos"])
    with c2:
        visitante = _elegir_equipo(cliente, "Visitante", "visitante", codigo, datos["equipos"])
    if local and visitante and local["id"] == visitante["id"]:
        st.error("El local y el visitante no pueden ser el mismo equipo.")
        return None
    if not (local and visitante):
        return None

    # ------------------------------------------------ 3. fecha, hora y estadio
    paso(3, "Fecha, hora y estadio", True)
    ini, fin = rango_temporada(comp["temporada_vigente"])
    c1, c2 = st.columns([1.2, 1])
    fecha = c1.date_input("Fecha", value=fecha_por_defecto(comp["temporada_vigente"], hoy),
                          min_value=ini, max_value=fin, format="DD/MM/YYYY",
                          help=f"Solo la temporada vigente ({comp['temporada_vigente']}).")
    hora: time | None = c2.time_input("Hora local", value=None, step=900,
                                      help="Opcional. La hora del partido en el país donde se juega.")
    estadio = st.text_input("Estadio", placeholder="Opcional",
                            help="Todavía no hay tabla de estadios, así que no se rellena solo.")
    neutral = st.checkbox("Campo neutral (por ejemplo, una final)")

    with st.expander("Cuotas y coordenadas (opcional)"):
        st.caption("Si ya hay cuotas publicadas, el modelo las usa como una variable más.")
        k1, k2, k3 = st.columns(3)
        cuota_l = k1.number_input(f"Cuota {local['nombre']}", min_value=0.0, value=0.0, step=0.05, format="%.2f")
        cuota_e = k2.number_input("Cuota empate", min_value=0.0, value=0.0, step=0.05, format="%.2f")
        cuota_v = k3.number_input(f"Cuota {visitante['nombre']}", min_value=0.0, value=0.0, step=0.05,
                                  format="%.2f")
        st.caption("Con las coordenadas se calcula la distancia de viaje del visitante.")
        g1, g2 = st.columns(2)
        lat = g1.number_input("Latitud", min_value=-90.0, max_value=90.0, value=None, format="%.4f")
        lon = g2.number_input("Longitud", min_value=-180.0, max_value=180.0, value=None, format="%.4f")

    # ------------------------------------------------ 4. alineación
    tiene_xi = bool(st.session_state.get("xi_local") or st.session_state.get("xi_visitante"))
    paso(4, "Alineación", tiene_xi, opcional=True)
    with st.expander("Subir captura o escribir los titulares"):
        xi_l, xi_v = _alineacion(cliente, local, visitante, fecha)

    # ------------------------------------------------ 5. analizar
    paso(5, "Analizar", st.session_state.get("analisis") is not None)
    if not st.button("Analizar partido", type="primary", width="stretch"):
        return None

    pedido: dict = {
        "competicion": codigo,
        "equipo_local_id": local["id"],
        "equipo_visitante_id": visitante["id"],
        "fecha": fecha.isoformat(),
        "campo_neutral": neutral,
    }
    if hora is not None:
        pedido["hora"] = hora.strftime("%H:%M")
    if estadio.strip():
        pedido["estadio"] = estadio.strip()
    if lat is not None and lon is not None:
        pedido["estadio_lat"], pedido["estadio_lon"] = lat, lon
    cuotas = [cuota_l, cuota_e, cuota_v]
    if all(c > 1 for c in cuotas):
        pedido["cuotas"] = {"local": cuota_l, "empate": cuota_e, "visitante": cuota_v}
    elif any(c > 0 for c in cuotas):
        st.warning("Faltan cuotas o alguna es 1 o menos: el análisis se hace sin cuotas.")
    if xi_l:
        pedido["alineacion_local"] = xi_l
    if xi_v:
        pedido["alineacion_visitante"] = xi_v
    return pedido
