# Checklist del proyecto

Leyenda: [x] hecho · [ ] pendiente · [!] bloqueado

## 0. Preparación
- [x] Plan v2 aprobado (docs/PLAN.md)
- [x] Conexiones verificadas: GitHub, Supabase, Render
- [x] Repo creado y contexto subido (CLAUDE.md, TASKS.md)
- [x] Acceso de red: football-data.co.uk y raw.githubusercontent.com funcionan (11-dic)
- [!] fbref.com bloquea robots (Cloudflare); api.clubelo.com no responde; understat.com en mantenimiento → correr esas descargas desde la PC
- [ ] Clave GEMINI_API_KEY (la crean los padres de Ester). La app ya funciona sin ella; cuando exista, basta `setx GEMINI_API_KEY "..."` (ver docs/CHAT_Y_CAPTURAS.md)

## 1. Datos y ETL
- [x] Esquema de base de datos (equipos, alias, partidos, jugadores, Elo, estadios, análisis) en `src/database.py`
- [x] Descarga Football-Data: 229.529 partidos, 38 ligas, 2005/06 a 2026/27 (ampliado en la Fase 3)
- [x] Descarga Champions/Europa (openfootball): 2.189 partidos. Falta UCL 2026/27 en la fuente (ver docs/DATOS.md)
- [!] Estadísticas de jugadores: código listo (FBref vía soccerdata + respaldo Understat); falta descargar desde la PC
- [!] Ratings Elo (ClubElo): código listo; falta descargar desde la PC
- [x] Unificación de nombres de equipos (`src/team_names.py` + `data/reference/team_aliases.csv`)
- [x] Script `scripts/update_data.py` + 27 tests
- [ ] Tabla de estadios (coordenadas para viaje): pendiente, se hace con la variable estadio/viaje en la Fase 2
- [ ] Buscar fuente para Champions 2026/27 (temporada actual)

## 2. Variables (feature engineering)
- [x] Detección de temporada (`src/seasons.py`, adelantada en la Fase 1)
- [x] Forma 5/10 y con peso exponencial, rachas, local/visitante, H2H con respaldo (`src/features/`)
- [x] Fuerza ajustada al rival, choque de estilos, estilo (faltas, tarjetas, córners) y eficiencia
- [x] Elo propio (respaldo de ClubElo); pasa a ClubElo solo cuando haya datos
- [x] Descanso, partidos en 14/21/30 días, rotación (Europa cerca + "no se juega nada"), tabla, horario local
- [x] Calidad de alineación y bajas: código listo; se activa cuando haya datos de jugadores
- [x] Test anti fuga de datos (tests + `scripts/build_features.py --check`, 12/12 fechas OK)
- [x] Documentación: `docs/VARIABLES.md` (173 variables)
- [ ] Tabla de estadios con coordenadas (para `travel_km`); Wikidata responde desde la nube

## 3. Modelos
- [x] Validación temporal por temporadas (entrenamiento | validación | prueba), 3 temporadas de prueba
- [x] Dixon-Coles con peso por antigüedad, ajustado cada semana por país (`src/models/dixon_coles.py`)
- [x] Goles: XGBoost de Poisson + corrección rho; marcadores, más/menos de 2,5 y ambos marcan
- [x] Córners: binomial negativa (media con XGBoost, dispersión estimada)
- [x] 1X2: regresión logística, XGBoost y CatBoost en 3 versiones (solo estadísticas, sin cuotas del partido, con cuotas)
- [x] Calibración (isotónica y temperatura, elegida con datos aparte) + ensamble ponderado
- [x] Monte Carlo con incertidumbre del modelo (`src/models/simulate.py`)
- [x] Goleadores (`src/models/scorers.py`): listo, falta descargar datos de jugadores desde la PC
- [x] Evaluación: Log-Loss, Brier, RPS, calibración, acierto por confianza, por liga y contra las cuotas (docs/MODELOS.md)
- [x] Experimento con historia desde 2005: mejora, se adopta (22 temporadas)
- [x] Cuotas de próximos partidos (fixtures.csv de Football-Data)
- [x] `src/models/predict.py`: predicción de un partido futuro para la app
- [ ] Datos de jugadores (FBref/Understat) desde la PC para activar goleadores y alineación

## 4. Backend
- [x] FastAPI (`src/api/`): GET /salud, /competiciones, /equipos (búsqueda con alias), /equipos/{id}/plantilla, /analisis/{id}; POST /analizar y /alineacion. Documentación: docs/API.md
- [x] Impacto de cada factor (12 grupos, contra su valor típico) y datos para los gráficos (forma, local/visitante, H2H, mapa de marcadores)
- [x] Los análisis se guardan en la tabla `analyses`
- [x] Corregido: sin "próximo partido" el local salía ~7 puntos inflado; ahora se usa un calendario típico (docs/MODELOS.md, `scripts/experimento_proximo_partido.py`)
- [x] 13 tests nuevos (67 en total)
- [ ] Estadio automático del equipo local: falta la tabla de estadios

## 5. Interfaz
- [x] Streamlit (`frontend/`): flujo de 5 pasos + pestañas Resumen, Estadísticas y gráficos, Jugadores, Factores y Chat. Documentación: docs/INTERFAZ.md
- [x] Gráficos Plotly: 1X2, rango del 90 %, mapa de marcadores, goles totales, forma, local vs visitante, córners, historial directo, factores, goleadores
- [x] Tema oscuro, colores local/visitante revisados para daltonismo, vista de celular
- [x] Un solo comando en la PC (`streamlit run frontend/app.py`); con `API_URL` usa una API aparte (para Render)
- [x] 17 tests nuevos (84 en total), incluido el flujo completo con `AppTest`
- [x] Goleadores reales: FBref descargado desde la PC de Ester (12-dic-2026, 5 grandes ligas, 2025/26 y 2026/27) con scripts/descargar_jugadores.py

## 6. Alineación por captura y chatbot
- [x] Lectura de captura (`src/lineup_ocr.py`, POST /alineacion/captura): Gemini; respaldo EasyOCR + rapidfuzz (reparto por posición, corte en "Suplentes", aviso si la captura es de otro partido) + tabla de revisión en la interfaz
- [x] EasyOCR opcional (`requirements-ocr.txt`, no cabe en Render free). Probado con capturas dibujadas: 21 de 22 nombres en una cancha apretada
- [x] Chatbot (`src/chatbot.py`, POST /chat, pestaña Chat): 7 consultas fijas a la base (forma, temporada con córners, goleadores, historial, tabla, último análisis, factores); la IA elige y redacta, Python calcula; se descarta cualquier respuesta con una cifra que no esté en los datos
- [x] Sin clave: palabras clave + plantillas + preguntas de ejemplo. Proveedor cambiable en `src/llm.py`
- [x] Documentación: docs/CHAT_Y_CAPTURAS.md. 40 tests nuevos (124 en total), Gemini simulado
- [ ] Probar con la clave real de Gemini cuando exista (modelo por defecto `gemini-3.5-flash-lite`, cambiable con GEMINI_MODEL)

## 7. Portafolio y despliegue
- [x] README con capturas, explicación matemática (Elo, Dixon-Coles, gradient boosting, Log-Loss, ensamble, calibración, Monte Carlo) y resultados honestos
- [x] Supabase: proyecto `futbol-predictivo-ml` (free, us-west-1), esquema `futbol` con rol propio, 232.343 partidos cargados
- [x] Render (free): web https://futbol-predictivo.onrender.com y API https://futbol-predictivo-api.onrender.com
- [x] API liviana para 512 MB: modo liviano de variables (idéntico, probado), Elo una vez, lectura por partes; ~950 MB → ~400 MB, análisis 7 s → 1 s. Historia desde 2012 en la nube (experimento en docs/DESPLIEGUE.md)
- [x] Base y modelos para Render en la rama `datos-render` (huellas SHA-256 en scripts/preparar_render.py)
- [x] Workflow que visita la API dos veces por semana para que Supabase no se pause
- [x] Documentación: docs/DESPLIEGUE.md. 8 tests nuevos (132 en total)
- [ ] Agregar GEMINI_API_KEY en Render (servicio futbol-predictivo-api) cuando exista
- [ ] Revisión final con Ester (docs/PLAN.md, sección 13)

## 8. Mejoras según la guía de calibración (diciembre de 2026)
- [x] Nombres en español primero y el original entre paréntesis (equipos, países y competiciones); la búsqueda entiende los dos idiomas (`src/nombres_es.py`, `data/reference/nombres_es.csv`)
- [x] Auditoría de datos (`scripts/auditar_datos.py`): 0 duplicados; corregidas las fechas de Champions 2019/20 (lector y base); estadísticas imposibles y cuotas con margen raro quedan vacías (`clean_stats`)
- [x] Calibración: se suma vector scaling; la elección de pesos y calibrador ya no ve la mitad con la que se mide. Resultado: sigue sin hacer falta calibrar
- [x] Métricas: ECE por clase y del favorito; predicciones de prueba guardadas en `reports/predicciones_prueba.csv.gz`
- [x] Tabla de marcadores ajustada al 1X2 del ensamble (todo cuadra y el Log-Loss del marcador mejora un poco)
- [x] 1X2 en enteros que suman 100; confianza definida (alta ≥ 60 %, media 45-60 %, baja < 45 %) con el acierto medido; versión del modelo en cada análisis
- [x] Reentrenado: ensamble sin cuotas 1,0113 (antes 1,0116), con cuotas 1,0018. Datos v2 en `datos-render`. 143 tests
- [x] Chat: explica las métricas (con las cifras de reports/) y pasa el 1X2 a cuota justa y prudente, con advertencia (no es consejo de apuesta; +18). 148 tests
- [x] Chat: pronóstico completo del partido (ganador, más/menos 1,5-2,5-3,5, ambos marcan, córners) con fiabilidad de cada mercado. 150 tests
- [x] Clave de Gemini puesta en Render (12-dic-2026); el chat ya la usa
- [x] Partidos guardados: abrir un análisis anterior con todos sus datos, agregar alineación y volver a analizar (GET/DELETE /analisis)
