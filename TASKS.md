# Checklist del proyecto

Leyenda: [x] hecho · [ ] pendiente · [!] bloqueado

## 0. Preparación
- [x] Plan v2 aprobado (docs/PLAN.md)
- [x] Conexiones verificadas: GitHub, Supabase, Render
- [x] Repo creado y contexto subido (CLAUDE.md, TASKS.md)
- [!] Acceso de red a football-data.co.uk, fbref.com, api.clubelo.com (pendiente de permiso)
- [ ] Clave GEMINI_API_KEY (la crean los padres de Ester; se necesita en la fase 6)

## 1. Datos y ETL
- [ ] Esquema de base de datos (equipos, partidos, jugadores, estadios, análisis)
- [ ] Descarga Football-Data (~10 temporadas, todas las ligas)
- [ ] Descarga Champions/Europa (openfootball)
- [ ] Estadísticas de jugadores (FBref vía soccerdata)
- [ ] Ratings Elo (ClubElo)
- [ ] Unificación de nombres de equipos entre fuentes
- [ ] Script `scripts/update_data.py` + tests

## 2. Variables (feature engineering)
- [ ] Detección de temporada
- [ ] Forma 5/10, local/visitante, H2H con respaldo
- [ ] Descanso, rotación, horario, estadio/viaje
- [ ] Calidad de alineación y bajas
- [ ] Test anti fuga de datos

## 3. Modelos
- [ ] Dixon-Coles (goles), binomial negativa (córners)
- [ ] LogReg/XGBoost 1X2 + calibración isotónica
- [ ] Goleadores
- [ ] Monte Carlo e incertidumbre
- [ ] Evaluación temporal: Brier, Log-Loss, calibración, comparación con cuotas

## 4. Backend
- [ ] FastAPI: POST /analizar, /equipos, /competiciones, /alineacion

## 5. Interfaz
- [ ] Streamlit: flujo de 5 pasos + pestañas de resultados
- [ ] Gráficos Plotly

## 6. Alineación por captura y chatbot
- [ ] Lectura de captura (Gemini; respaldo EasyOCR) + tabla de revisión
- [ ] Chatbot con consultas a la base

## 7. Portafolio y despliegue
- [ ] README con capturas, explicación matemática y resultados de evaluación
- [ ] Supabase (proyecto nuevo) + Render (plan free)
- [ ] Revisión final con Ester (docs/PLAN.md, sección 13)
