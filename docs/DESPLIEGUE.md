# Despliegue (Render + Supabase, plan gratuito)

La app publicada tiene tres piezas, todas gratis:

| Pieza | Dónde | Dirección |
|---|---|---|
| Web (Streamlit) | Render, servicio `futbol-predictivo` | https://futbol-predictivo.onrender.com |
| API (FastAPI) | Render, servicio `futbol-predictivo-api` | https://futbol-predictivo-api.onrender.com (rutas en `/docs`) |
| Base de datos (PostgreSQL) | Supabase, proyecto `futbol-predictivo-ml` (us-west-1) | solo la usa la API |

Las dos de Render están en el workspace "My Workspace", región Oregon,
y usan la rama `claude/project-thread-f36eka`. Render está enlazado al
repositorio por su dirección pública, sin la app de GitHub, así que un
push no publica solo: después de cambiar el código hay que entrar a cada
servicio en Render y elegir **Manual Deploy → Deploy latest commit**.

## Por qué dos servicios en Render

La web solo dibuja: no carga modelos ni datos. La API carga los partidos
y los modelos (scikit-learn, XGBoost, CatBoost), que ocupan casi toda la
memoria. En un solo servicio de 512 MB no entran las dos cosas, en dos
sí.

## Cómo se arma la API en Render

Paso de build:

```bash
pip install -r requirements-render-api.txt && python scripts/preparar_render.py
```

`scripts/preparar_render.py`:

1. Descarga `modelos.pkl` y `futbol.db.gz` de la rama `datos-render` del
   repositorio y comprueba su huella SHA-256. Si no coincide, el build
   se detiene.
2. Si los datos cambiaron (compara la huella guardada en la tabla
   `app_meta`), borra las tablas de datos en Supabase y las vuelve a
   llenar con `COPY` (unos segundos). La tabla `analyses`, con los
   análisis que guardan los usuarios, no se toca.

Arranque:

```bash
uvicorn src.api.main:app --host 0.0.0.0 --port $PORT --workers 1
```

`requirements-render-api.txt` fija las versiones exactas de
scikit-learn, XGBoost y CatBoost con las que se entrenó `modelos.pkl`
(un pickle puede fallar con otras versiones). Python 3.12
(`.python-version` y `PYTHON_VERSION`).

### Variables de entorno de la API

| Variable | Valor | Para qué |
|---|---|---|
| `DATABASE_URL` | conexión al pooler de Supabase (puerto 5432, usuario `futbol_app.<proyecto>`) | base de datos. La contraseña está solo en Render |
| `HISTORIA_DESDE` | `2012-07-01` | partidos que se cargan en memoria (ver abajo) |
| `ARROW_DEFAULT_MEMORY_POOL` | `system` | que pyarrow devuelva la memoria libre al sistema |
| `MALLOC_ARENA_MAX` | `2` | menos memoria fragmentada |
| `PYTHON_VERSION` | `3.12.11` | |
| `GEMINI_API_KEY` | (todavía no existe) | chat en lenguaje natural y lectura de capturas con Gemini |

Cuando exista la clave de Gemini: Render → `futbol-predictivo-api` →
Environment → Add variable `GEMINI_API_KEY` → "Save, rebuild, and
deploy". Sin clave, el chat funciona con plantillas y la lectura de
capturas no está disponible en la nube (EasyOCR no cabe en 512 MB).

### Variables de la web

| Variable | Valor |
|---|---|
| `API_URL` | `https://futbol-predictivo-api.onrender.com` |
| `PYTHON_VERSION` | `3.12.11` |

## Supabase

- Proyecto nuevo `futbol-predictivo-ml`, plan gratuito, región
  us-west-1 (cerca de Oregon). El proyecto "my-closet" es otro y no se
  tocó.
- Las tablas están en el esquema `futbol`, cuyo dueño es el rol
  `futbol_app`. Ese esquema no está expuesto en la API REST de Supabase
  y los roles `anon` y `authenticated` no tienen permisos: los datos solo
  se leen a través de la API del proyecto.
- Render no tiene IPv6, así que se usa el pooler de Supabase
  (`aws-0-us-west-1.pooler.supabase.com:5432`, modo sesión) en vez de la
  conexión directa.
- Tamaño: unos 63 MB de los 500 MB gratis (232.343 partidos).

## Memoria: de 950 MB a 400 MB

Medido en la computadora con la base completa, antes de los cambios:

| Momento | Memoria |
|---|---|
| Solo importar las librerías | ~210 MB |
| Leer los 232.343 partidos | pico de ~700 MB |
| Un análisis | pico de ~950 MB y 7 s |

Cambios:

1. **Modo liviano de las variables** (`lean_views` en
   `src/features/build.py`). Antes, cada análisis calculaba la forma, la
   tabla y el calendario de todos los equipos de la base para quedarse
   con dos. Ahora cada grupo de variables recibe solo los partidos que
   necesita: los de los dos equipos, los de sus últimos 10 rivales y los
   de la competición. El resultado es idéntico: lo comprueba
   `tests/test_features.py::test_lean_mode_gives_identical_features` y se
   verificó con 50 partidos reales (ligas, Champions y fechas viejas),
   sin ninguna diferencia.
2. **El Elo se calcula una vez** al arrancar la API y no en cada
   análisis.
3. **Lectura por partes**, con cursor del lado del servidor y ya ordenada
   por la base, en vez de traer las 232.343 filas de golpe.
4. **Dixon-Coles** filtra primero el país y después lo demás, sin copiar
   la tabla entera.
5. Después de leer la base y de cada análisis se devuelve al sistema la
   memoria libre (`malloc_trim`).

Con todo eso, el análisis tarda ~1 s en la computadora (en Render, con
0,1 CPU, unos 20 s).

### Cuánta historia cargar

Aun así, con la historia completa el pico queda cerca de 520 MB.
`scripts/experimento_historia_render.py` predice 40 partidos del último
mes con distintas ventanas y compara contra la historia completa
(`reports/experimento_historia_render.csv`):

| Historia desde | Partidos | Pico de memoria | Diferencia máxima | Diferencia media |
|---|---|---|---|---|
| 2005 (todo) | 232.343 | 519 MB | 0 | 0 |
| **2012** | **177.272** | **438 MB** | **0,59 puntos** | **0,07 puntos** |
| 2016 | 128.691 | 392 MB | 1,50 puntos | 0,16 puntos |
| 2019 | 91.959 | 348 MB | 2,13 puntos | 0,27 puntos |

Las diferencias vienen del Elo (necesita años de partidos para
asentarse) y del historial directo. Se eligió 2012: deja unos 100 MB de
margen y las probabilidades cambian menos de un punto. En Render la API
usa unos 400 MB de los 512 MB. Los modelos se entrenaron con toda la
historia; esto solo afecta al cálculo de las variables en la nube.

## Límites del plan gratuito

- **Render apaga cada servicio tras 15 minutos sin visitas.** La primera
  visita después tarda uno o dos minutos: la web espera y muestra
  "Despertando el servidor gratuito". Hay 750 horas gratis al mes por
  workspace, compartidas con los otros servicios gratuitos del workspace
  (también "my-virtual-closet"). Solo cuentan las horas encendido; si se
  acabaran, Render suspende los servicios gratuitos hasta el mes
  siguiente.
- **Supabase pausa el proyecto tras 7 días sin actividad.** El workflow
  `.github/workflows/mantener-activa.yml` visita la API dos veces por
  semana; al despertar, la API lee la base y eso cuenta como actividad.
  Si igual se pausa: supabase.com → proyecto `futbol-predictivo-ml` →
  Restore.
- La API publicada no lee capturas sin la clave de Gemini.

## Actualizar datos o modelos

1. En la computadora: `python scripts/update_data.py` y, si hace falta,
   `python scripts/train_models.py`.
2. Comprimir la base: `gzip -k -9 data/futbol.db` (en Windows, con 7-Zip
   en formato gzip).
3. Subir `futbol.db.gz` y `models/modelos.pkl` a la rama `datos-render`.
4. Poner sus nuevas huellas SHA-256 en `ARCHIVOS` dentro de
   `scripts/preparar_render.py` (`certutil -hashfile archivo SHA256` en
   Windows) y hacer push. Después, en Render, Manual Deploy de
   `futbol-predictivo-api`: descarga los archivos nuevos y recarga
   Supabase.

Si se reentrena con otras versiones de scikit-learn, XGBoost o CatBoost,
hay que actualizar también `requirements-render-api.txt`.
