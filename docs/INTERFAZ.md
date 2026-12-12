# Interfaz

La interfaz está hecha con Streamlit y los gráficos con Plotly. El código
vive en `frontend/`. No toca la base ni los modelos: todo lo pide a la API
(`docs/API.md`).

![Resumen de un análisis](img/interfaz_resumen.png)

## Cómo abrirla

```bash
pip install -r requirements.txt
streamlit run frontend/app.py
```

Se abre sola en el navegador (<http://localhost:8501>). La primera vez
tarda unos segundos porque carga los 232.000 partidos y los modelos.

Hay dos modos:

| Modo | Cómo | Para qué |
|---|---|---|
| Un solo comando | Sin variable `API_URL` | En la PC. La API se carga dentro de la misma app |
| API aparte | `API_URL=http://127.0.0.1:8000` y la API corriendo con `uvicorn src.api.main:app` | En Render, donde la API y la interfaz son dos servicios |

Las respuestas son el mismo JSON en los dos casos.

## Los cinco pasos

1. **Competición.** Las 40 ligas y copas con su país.
2. **Equipos.** Se puede elegir de la lista o escribir. Si lo escrito no
   coincide con ningún nombre, se busca con la API, que entiende alias y
   no le importan las tildes ("atletico" encuentra a "Ath Madrid"). En la
   lista, los equipos con un nombre corto llevan al lado el nombre
   conocido ("Ath Madrid · Atlético Madrid").
3. **Fecha, hora y estadio.** La fecha solo deja elegir días de la
   temporada vigente (julio a junio, o el año entero en ligas como la MLS
   o el Brasileirão). La hora y el estadio son opcionales. Hay una casilla
   de campo neutral y, dentro de "Cuotas y coordenadas", se pueden poner
   las cuotas 1X2 si ya están publicadas y la ubicación del estadio para
   calcular el viaje.
4. **Alineación (opcional).** Se sube la captura y "Leer captura" rellena
   los titulares de los dos equipos, con una tabla para revisarlos (⚠ =
   dudoso). También se pueden escribir a mano; "Comprobar nombres" los
   compara con la plantilla. Detalle en `docs/CHAT_Y_CAPTURAS.md`.
5. **Analizar partido.** Unos 10 segundos.

**Partidos guardados.** Cada análisis queda guardado. Arriba del paso 1,
"Partidos guardados" los lista (el último análisis de cada partido) y
"Abrir" rellena el formulario entero: competición, equipos, fecha, hora,
estadio, cuotas y alineación. Lo normal es analizar el partido el día
antes y, cuando salen los titulares, abrirlo, agregarlos y volver a
analizar. "Borrar" quita el partido de la lista.

## Pestañas de resultados

| Pestaña | Qué muestra |
|---|---|
| Resumen | 1X2 con su rango del 90 %, marcador más probable, confianza, probabilidad de sorpresa, goles esperados y, si hay cuotas, el modelo frente al mercado |
| Estadísticas y gráficos | Mapa de marcadores, goles totales, forma de los últimos 10, local contra visitante (cuatro periodos), córners e historial directo |
| Jugadores | Posibles goleadores. Hoy dice que faltan los datos de FBref en lugar de inventar nombres |
| Factores | Cuánto inclinó cada grupo de variables la predicción hacia uno u otro equipo, y el contexto (descanso, rotación, Elo, tabla, hora, viaje) |
| Chat | Preguntas sobre los datos (forma, córners, goleadores, historial, tabla, por qué). Cada respuesta muestra los datos de donde sale |

![Estadísticas](img/interfaz_estadisticas.png)

Encima de las pestañas hay un desplegable con los avisos del análisis: lo
que falta en la base o puede estar desactualizado para ese partido.

## Diseño

- Tema oscuro (`.streamlit/config.toml`) y estilos en `frontend/theme.py`.
- El local es siempre azul y el visitante siempre naranja, en todas las
  tarjetas y gráficos. El empate es gris. Los tres colores se revisaron
  para que se distingan con daltonismo, y además cada barra lleva su
  número escrito.
- Los números usan coma decimal (53 %, 1,92).
- En el celular las columnas se apilan y los gráficos se ajustan al ancho.

![Factores](img/interfaz_factores.png)

## Archivos

| Archivo | Qué hace |
|---|---|
| `frontend/app.py` | Punto de entrada: cabecera, formulario a la izquierda y resultados a la derecha |
| `frontend/api_client.py` | Habla con la API (HTTP o dentro del mismo proceso) y traduce los errores |
| `frontend/charts.py` | Todos los gráficos Plotly |
| `frontend/formato.py` | Porcentajes, fechas en español, temporada, nombres de equipos |
| `frontend/theme.py` | Colores, CSS y plantilla de Plotly |
| `frontend/secciones/` | El formulario y cada pestaña |

Las pruebas están en `tests/test_frontend.py`. Usan una respuesta real
de `/analizar` guardada en `tests/fixtures/analisis_ejemplo.json` y un
cliente falso, así que corren sin base ni modelos. Una de ellas recorre
la app entera con el `AppTest` de Streamlit: elige la liga y los equipos,
pulsa "Analizar partido" y revisa que salgan las cinco pestañas.

## Pendiente

- Goleadores: aparecen solos cuando se descarguen los datos de FBref
  desde la PC.
- Estadio automático: falta la tabla de estadios.
