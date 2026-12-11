# Contexto para Claude (leer primero en cada sesión)

Proyecto de portafolio de **Ester Espinoza** (16 años, Santa Cruz, Bolivia; aspira a estudiar Ciencia de Datos con beca).
Sistema de análisis predictivo de fútbol con ML. Plan completo: `docs/PLAN.md`. Avance: `TASKS.md`.

## Reglas de trabajo
- Ester NO quiere intervenir: Claude construye todo y solo le avisa decisiones que requieren permiso o cuentas.
- Costo cero: solo planes gratuitos (Render free, Supabase free, Gemini API free tier).
- Antes de terminar cada bloque: tests pasando, commit y push, y actualizar `TASKS.md`.
- Si el contexto de la sesión se llena: no comprimir; dejar `TASKS.md` al día y avisar para abrir una sesión nueva.
- Respuestas a Ester en español, directas, vocabulario simple. Textos del README naturales, no "de IA".
- No inventar datos. Si una fuente no tiene un dato, decirlo en la interfaz.

## Decisiones confirmadas por Ester
- Interfaz: competición → equipo local/visitante (autocompletado) → fecha, hora, estadio (campo neutral) → alineación opcional por captura de pantalla → Analizar.
- Temporada detectada automáticamente por la fecha (jul–jun). Solo temporada vigente para analizar.
- Variables: forma 5/10, local vs visitante, Elo, H2H con respaldo, descanso, rotación por partidos importantes cercanos, bajas, horario, estadio/viaje, calidad de alineación, tendencia (racha + mercado), incertidumbre por Monte Carlo.
- Gráficos interactivos (Plotly): probabilidades, mapa de marcadores, forma, local/visitante, córners, goleadores, impacto de factores.
- Chatbot y lectura de capturas: **Gemini API capa gratuita** (clave creada por sus padres; guardar en variable de entorno `GEMINI_API_KEY`, nunca en el repo). Respaldo de capturas: EasyOCR + rapidfuzz.
- Modelo local (Ollama): descartado.
- Muchos datos: ~10 temporadas, todas las ligas disponibles de Football-Data + Champions/Europa de openfootball + jugadores de FBref + Elo.
- PC de Ester: Windows, ~12 GB RAM.
- Repo público en `mariaesterespinozavargas-pixel/football-predictive-analytics`.
- Despliegue: Render (workspace "My Workspace", plan free) + Supabase (proyecto nuevo, plan free). "my-closet" es otro proyecto: NO tocarlo.

## Publicado (Fase 7)
- Web: https://futbol-predictivo.onrender.com · API: https://futbol-predictivo-api.onrender.com · Supabase: proyecto `futbol-predictivo-ml` (esquema `futbol`). Detalle y cómo actualizar datos/modelos: `docs/DESPLIEGUE.md`.
- Render free = 512 MB: la API usa el modo liviano de variables y `HISTORIA_DESDE=2012-07-01`. No volver a calcular variables con toda la tabla en la API.

## Stack
Python 3.12 (models/modelos.pkl usa scikit-learn 1.10; versiones fijas en requirements-render-api.txt), pandas, numpy, scipy, statsmodels, scikit-learn, xgboost, FastAPI, Streamlit, Plotly, SQLAlchemy (SQLite local / PostgreSQL), rapidfuzz, google-genai, pytest.
