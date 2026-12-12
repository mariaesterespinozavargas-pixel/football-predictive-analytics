# API del analizador

La API es la capa entre los modelos y la interfaz. La interfaz de
Streamlit (Fase 5) no toca la base ni los modelos: le pide todo a esta
API. Está hecha con FastAPI y el código vive en `src/api/`.

## Cómo arrancarla

```bash
pip install -r requirements.txt
uvicorn src.api.main:app --reload
```

Después se abre <http://127.0.0.1:8000/docs>. Ahí aparece cada ruta con
un botón "Try it out" para probarla sin escribir código.

Necesita dos archivos que no están en GitHub porque se regeneran:

- `data/futbol.db`: `python scripts/update_data.py`
- `models/modelos.pkl`: `python scripts/train_models.py`

Sin modelos, las rutas de catálogo funcionan y `/analizar` responde 503
con un mensaje que dice qué falta.

Al arrancar carga en memoria los 232.000 partidos y los modelos (unos 3
segundos). Cada análisis tarda unos 10 segundos: casi todo es calcular las
173 variables con la historia completa y ajustar Dixon-Coles con los
partidos del país. Si se actualiza la base, hay que reiniciar la API.

## Rutas

| Ruta | Para qué |
|---|---|
| `GET /salud` | Cuántos partidos hay, de qué fecha es el último y si los modelos están listos |
| `GET /competiciones` | Las 40 ligas y copas, con su temporada vigente y si tienen córners y cuotas |
| `GET /equipos?competicion=SP1&buscar=atletico` | Equipos de la temporada vigente; `buscar` es para el autocompletado |
| `GET /equipos/{id}/plantilla` | Jugadores ordenados por minutos (para escribir la alineación a mano) |
| `POST /alineacion` | Empareja nombres escritos o leídos de una captura con la plantilla real |
| `POST /alineacion/captura` | Lee los titulares de una captura (imagen en base64) y los empareja con la plantilla |
| `POST /analizar` | El análisis completo de un partido |
| `GET /analisis?limite=30` | Partidos guardados (el último análisis de cada partido), con el pedido original para repetirlo |
| `GET /analisis/{id}` | Un análisis guardado |
| `DELETE /analisis/{id}` | Borra un partido guardado (todas sus versiones) |
| `POST /chat` | Responde una pregunta con datos de la base (`{"pregunta": "...", "analisis_id": 12}`) |

`/salud` también dice si hay IA configurada (`ia.disponible` y, si no, el
motivo) y si el lector local de capturas está instalado. Cómo funcionan
el chat y la captura: `docs/CHAT_Y_CAPTURAS.md`.

### Buscar equipos

Football-Data usa nombres cortos ("Ath Madrid", "Man United"). La búsqueda
compara sin tildes ni mayúsculas contra el nombre y contra todos los
alias de la tabla `team_aliases`, así que "atletico" encuentra a "Ath
Madrid" porque uno de sus alias es "Atlético Madrid".

Si una competición todavía no tiene partidos de la temporada vigente, se
devuelven los equipos de la anterior y la respuesta trae un `aviso`. La
Champions 2026/27 no está en la fuente: para ella se listan todos los
equipos de ligas europeas del último año.

### Analizar un partido

Lo mínimo:

```json
{
  "competicion": "E0",
  "equipo_local_id": 785,
  "equipo_visitante_id": 879,
  "fecha": "2026-12-20"
}
```

(785 es Arsenal y 879 es Liverpool en la base actual; los ids salen de `/equipos`.)

Todo lo demás es opcional: `hora` ("17:30"), `estadio`, `estadio_lat` y
`estadio_lon`, `campo_neutral`, `cuotas` (`{"local": 2.1, "empate": 3.4,
"visitante": 3.5}`), `alineacion_local` y `alineacion_visitante` (11
nombres), `bajas_local` y `bajas_visitante`, `simulaciones` (de 1.000 a
100.000) y `guardar` (por defecto se guarda en la tabla `analyses`).

Se rechaza (código 422, con el motivo en español):

- el mismo equipo de local y de visitante;
- una fecha fuera de la temporada vigente;
- un equipo de otro país en una liga nacional;
- una hora mal escrita o cuotas menores o iguales a 1.

### Qué devuelve `/analizar`

| Campo | Contenido | Pestaña de la interfaz |
|---|---|---|
| `probabilidades` | Gana local, empate, gana visitante | Resumen |
| `rango_90` | Entre qué valores se mueve cada probabilidad si los goles esperados cambian un poco | Resumen |
| `goles_esperados`, `marcador_mas_probable` | | Resumen |
| `simulacion` | 10.000 partidos simulados: confianza, probabilidad de sorpresa, marcadores más frecuentes | Resumen |
| `mapa_marcadores` | Tabla de 6 x 6 con la probabilidad de cada marcador (fila = goles del local) | Estadísticas |
| `mercados` | Más de 2,5 goles y ambos marcan | Estadísticas |
| `corners` | Córners esperados y más de 9,5 / 10,5. `null` si la liga no tiene córners | Estadísticas |
| `estadisticas` | Últimos 10 partidos de cada uno, rendimiento de local y de visitante, historial directo | Estadísticas |
| `goleadores` | Top 10 de cada equipo. `null` mientras no haya datos de jugadores | Jugadores |
| `factores` | Cuánto movió cada factor la predicción (ver abajo) | Contexto |
| `contexto` | Descanso, rotación, Elo, posición, hora, viaje | Contexto |
| `avisos` | Lo que falta o puede fallar en este análisis | Todas |
| `resultado_real` | Si el partido ya se jugó, el marcador real (sirve para comprobar) | Resumen |

`modelo` dice qué ensamble se usó: `ensamble_con_cuotas` si se pasaron
cuotas y `ensamble_sin_cuotas` si no.

### Cómo se calcula el impacto de cada factor

Las variables del modelo se juntan en 12 grupos (forma, descanso, Elo,
historial, horario...). Para cada grupo se pregunta: ¿qué diría el modelo
si este partido fuera "normal" en ese factor? Se cambian las variables
del grupo por su valor típico (la mediana del entrenamiento), se vuelve a
calcular el 1X2 y se resta. Un `impacto_local` de +4 en "Descanso" quiere
decir que el descanso de este partido le suma 4 puntos al local frente a
un descanso típico.

Los grupos se pisan entre sí (la forma y el Elo dicen cosas parecidas),
así que los impactos no tienen por qué sumar la probabilidad final. Sirven
para ver qué pesó más, no para repartir el resultado exacto.

### El próximo partido de cada equipo

La base solo guarda partidos jugados, así que en un partido futuro casi
nunca se sabe cuál es el siguiente de cada equipo. Sin un ajuste, eso
inflaba al local unos 7 puntos en promedio. Ahora se usa un calendario típico y
la respuesta lo avisa. El experimento está en `docs/MODELOS.md`
("Partidos futuros sin próximo partido").

## Lo que todavía no está

- **Jugadores:** sin datos de FBref/Understat no hay goleadores y la
  alineación no se puede comprobar. Además, aunque se carguen, la
  alineación solo cambia los goleadores: los modelos 1X2 se entrenaron sin
  alineaciones. La API lo dice en `avisos`.
- **Estadios:** la tabla está vacía, así que el estadio no se rellena solo
  y la distancia de viaje queda vacía salvo que se pasen coordenadas.
