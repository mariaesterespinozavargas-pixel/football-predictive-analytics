*Sistema de Análisis Predictivo de Fútbol con Machine Learning
(portafolio GitHub)*

Versión 2 · 10 de diciembre de 2026 · Actualizada con los requisitos de
interfaz, variables y chatbot definidos por Ester

# 1. Qué cambia en esta versión

- **Interfaz paso a paso:** competición → equipos → fecha, hora y
  estadio → alineación opcional → analizar.

- **Alineación por captura de pantalla:** se sube la imagen de Google y
  el sistema extrae los 22 titulares. Es opcional.

- **Temporada automática:** el sistema detecta la temporada por la fecha
  del partido. No hay que elegirla.

- **Chatbot:** permite hacer preguntas sobre todos los datos cargados.

- **Variables nuevas:** rotación por partidos importantes cercanos,
  bajas, rendimiento local/visitante por separado, horario, estadio y un
  componente de incertidumbre (“suerte”).

- **Gráficos:** panel visual con promedios, rachas, goles, córners y
  goleadores.

- **Ejecución:** Claude construye todo el proyecto en una sola tanda
  (datos, modelos, interfaz, pruebas y documentación).

# 2. Descripción general

Aplicación web en Python que calcula probabilidades de un partido de
fútbol (Champions League y ligas principales) a partir de datos
históricos gratuitos y de información que la usuaria ingresa antes del
partido. No depende de APIs de pago. Es un proyecto educativo y de
portafolio en Ciencia de Datos.

La usuaria solo indica la competición, los dos equipos, la fecha y hora,
y el estadio. Todo lo demás (temporada, historial, forma, estadísticas,
variables de contexto) lo calcula el sistema. La alineación se puede
añadir después, unos 30 minutos antes del partido, subiendo una captura.

# 3. Flujo de la interfaz

| **Paso**                  | **Qué ve la usuaria**                                                                                                                  | **Qué hace el sistema**                                                                     |
|---------------------------|----------------------------------------------------------------------------------------------------------------------------------------|---------------------------------------------------------------------------------------------|
| 1\. Competición           | Selector: Champions League y las ligas disponibles.                                                                                    | Carga los equipos de la temporada vigente de esa competición.                               |
| 2\. Equipos               | Dos campos con autocompletado: Equipo local y Equipo visitante.                                                                        | Evita errores de escritura (ej. “Atletico” → “Atlético de Madrid”).                         |
| 3\. Fecha, hora y estadio | Fecha, hora local y estadio. El estadio se rellena solo con el del equipo local y se puede cambiar. Casilla “campo neutral” (finales). | Detecta la temporada, calcula días de descanso, partidos cercanos y ventaja de localía.     |
| 4\. Alineación (opcional) | Botón “Subir captura de la alineación”. Luego una tabla editable con los 22 nombres detectados para revisar y corregir.                | Extrae nombres de la imagen y los empareja con la plantilla de cada equipo (ver sección 7). |
| 5\. Analizar              | Botón “Analizar partido”. Se puede analizar sin alineación y volver a analizar después de subirla.                                     | Ejecuta modelos y simulación, y guarda el análisis en la base de datos.                     |

## Pantalla de resultados (pestañas)

- **Resumen:** probabilidad de victoria local, empate y visitante;
  marcador más probable; goles esperados; nivel de confianza.

- **Estadísticas y gráficos:** forma reciente, rendimiento local vs.
  visitante, promedio de goles y córners, historial directo.

- **Jugadores:** ranking de posibles goleadores con su probabilidad de
  anotar.

- **Factores de contexto:** descanso, riesgo de rotación, bajas
  detectadas, efecto del estadio y horario, y cuánto movió cada factor
  la predicción.

- **Chat:** preguntas libres sobre los datos (ver sección 8).

# 4. Datos: fuentes y cobertura

Fuentes gratuitas verificadas para este proyecto:

| **Fuente**                  | **Qué aporta**                                                                                                                  | **Limitación**                                                     |
|-----------------------------|---------------------------------------------------------------------------------------------------------------------------------|--------------------------------------------------------------------|
| Football-Data.co.uk         | Ligas nacionales: resultados, tiros, córners, faltas, tarjetas y cuotas de mercado. Se actualiza durante la temporada en curso. | No incluye Champions League ni datos de jugadores.                 |
| openfootball (GitHub)       | Champions League y Europa League: calendario, resultados, goleadores y estadio. Dominio público.                                | Sin córners ni tiros.                                              |
| FBref (librería soccerdata) | Estadísticas por jugador: minutos, goles, tiros. Necesario para goleadores y alineaciones.                                      | Hay que respetar sus límites de descarga (pausas entre consultas). |
| ClubElo                     | Rating de fuerza de cada club, comparable entre ligas.                                                                          | Solo clubes europeos.                                              |

## Alcance de competiciones

Cubrir “todas las competiciones del mundo” con datos completos no es
posible gratis. Propuesta por niveles:

- **Nivel 1 (completo):** Champions League + Premier League, LaLiga,
  Serie A, Bundesliga y Ligue 1. Probabilidades, córners, goleadores y
  todos los gráficos.

- **Nivel 2 (básico):** otras ligas de Football-Data (Portugal, Países
  Bajos, Bélgica, Turquía, Escocia, etc.). Probabilidades de resultado y
  goles.

- **Córners en Champions:** como no hay datos gratuitos de córners en
  Champions, se estiman con el promedio de cada equipo en su liga,
  ajustado por la fuerza del rival.

## Temporadas

El modelo se entrena con las últimas 5 temporadas. La temporada del
partido se detecta sola: una temporada europea va de julio a junio, así
que un partido del 15 de marzo de 2027 pertenece a la 2026/27. Los
gráficos muestran por defecto la temporada vigente, con opción de ver
las anteriores.

## Actualización

Un botón “Actualizar datos” en la interfaz descarga los resultados
nuevos y vuelve a entrenar si hace falta. Así la temporada actual
siempre está al día sin depender de una API.

# 5. Variables del modelo

| **Variable**             | **Cómo se calcula**                                                                                                                                   | **Fuente**                         |
|--------------------------|-------------------------------------------------------------------------------------------------------------------------------------------------------|------------------------------------|
| Forma reciente           | Puntos, goles a favor y en contra en los últimos 5 y 10 partidos, con más peso a los recientes.                                                       | Históricos                         |
| Local vs. visitante      | Rendimiento separado de cada equipo jugando de local y de visitante.                                                                                  | Históricos                         |
| Fuerza del equipo        | Rating Elo; permite comparar equipos de ligas distintas.                                                                                              | ClubElo                            |
| Historial directo (H2H)  | Últimos enfrentamientos. Si hay pocos, se usa el respaldo: últimos 10 partidos + Elo.                                                                 | Históricos                         |
| Descanso y fatiga        | Días desde el último partido de cada equipo y partidos jugados en los últimos 14 días.                                                                | Calendario                         |
| Riesgo de rotación       | Sube si el equipo tiene un partido más importante en los 3–4 días siguientes (ej. Champions tras liga) o si el partido no le cambia nada en la tabla. | Calendario + tabla                 |
| Bajas y lesiones         | Con alineación: se detecta qué titulares habituales no juegan y cuánto aportaban. Sin alineación: campo manual opcional “bajas conocidas”.            | Alineación / manual                |
| Horario                  | Hora local del partido y si es entre semana.                                                                                                          | Ingreso manual                     |
| Estadio y viaje          | Ventaja de localía, campo neutral y distancia de viaje del visitante.                                                                                 | Ingreso manual + tabla de estadios |
| Calidad de la alineación | Suma del aporte ofensivo de los 11 titulares (goles y tiros por 90 min) comparada con el once habitual.                                               | Alineación + FBref                 |
| Tendencia y popularidad  | Racha actual y opinión del mercado (las cuotas reflejan información y expectativa pública).                                                           | Football-Data                      |
| Incertidumbre (“suerte”) | Ver explicación abajo.                                                                                                                                | Simulación                         |

## Cómo se trata la “suerte”

La suerte, por definición, no se puede predecir. Lo correcto no es
inventar una variable de suerte, sino medir cuánta incertidumbre hay. El
sistema simula el partido 10.000 veces (Monte Carlo) y muestra rangos,
no solo un número. También muestra la probabilidad de sorpresa: cuántas
veces gana el equipo con menos opciones. Un partido muy parejo aparecerá
con confianza baja, y eso es información útil.

Google Trends no tiene una API oficial estable, por eso la popularidad
se mide con la opinión del mercado. Queda como posible mejora futura.

# 6. Motor matemático

| **Qué predice**             | **Modelo**                                                                              | **Por qué**                                                            |
|-----------------------------|-----------------------------------------------------------------------------------------|------------------------------------------------------------------------|
| Goles y marcador exacto     | Poisson con ajuste Dixon-Coles                                                          | Estándar académico; corrige marcadores bajos (0-0, 1-1).               |
| Córners                     | Binomial negativa                                                                       | Los córners varían más de lo que Poisson permite.                      |
| Victoria / empate / derrota | Regresión logística y XGBoost con todas las variables                                   | Combina estadísticas con el contexto (rotación, descanso, alineación). |
| Goleadores                  | Probabilidad por jugador: goles por 90 min × minutos esperados × fuerza defensiva rival | Ranking de titulares con más opciones.                                 |
| Resultado final             | Promedio ponderado de los modelos + calibración isotónica                               | Porcentajes que significan lo que dicen.                               |

## Validación

- **Validación temporal:** se entrena con partidos pasados y se prueba
  con los siguientes. Nunca se usa información del futuro (evita fuga de
  datos).

- **Métricas:** Brier Score, Log-Loss y diagrama de calibración.

- **Comparación honesta:** se compara el modelo contra las
  probabilidades implícitas en las cuotas de cierre. Es la referencia
  más exigente y se reporta en el README.

# 7. Extracción de la alineación desde una captura

1.  La usuaria sube la captura de Google con los dos equipos.

2.  OCR (reconocimiento de texto) con EasyOCR, gratis y local. Extrae
    cada nombre con su posición en la imagen.

3.  Se asigna cada nombre a un equipo según su posición en la imagen
    (mitad de cada equipo) y se leen los encabezados con el nombre del
    club.

4.  Cada nombre se empareja con la plantilla real del equipo usando
    coincidencia aproximada (rapidfuzz). Así “Vini Jr.” se reconoce como
    Vinícius Júnior.

5.  Se muestra una tabla editable con los 22 jugadores y una marca de
    confianza. Los nombres dudosos se resaltan para corregirlos.

6.  Al confirmar, se recalcula el análisis con la alineación.

Límite conocido: el OCR puede fallar con apellidos muy cortos o con
capturas de baja calidad. Por eso siempre hay revisión antes de
confirmar. Si falla, se puede escribir la alineación a mano con
autocompletado.

# 8. Chatbot

Responde preguntas con los datos reales del sistema, por ejemplo:
“¿Cuántos córners promedia el Atlético de local esta temporada?” o “¿Por
qué el modelo le da más opciones al Madrid?”.

Funcionamiento: un modelo de lenguaje recibe la pregunta, elige una
consulta predefinida sobre la base de datos (forma, goleadores, H2H,
último análisis, factores) y responde con esos números. No inventa
datos: si algo no está en la base, lo dice.

| **Opción**                               | **Ventaja**                         | **Desventaja**                                                                                                              |
|------------------------------------------|-------------------------------------|-----------------------------------------------------------------------------------------------------------------------------|
| A. API con plan gratuito (Gemini o Groq) | Buena calidad; funciona en la nube. | Necesita una cuenta y una clave. Varios servicios exigen ser mayor de 18 años: la cuenta podría tener que ser de un adulto. |
| B. Modelo local (Ollama)                 | Gratis, sin cuentas, privado.       | Solo funciona en local; necesita una PC con al menos 8 GB de RAM; respuestas más lentas.                                    |
| C. Sin IA (preguntas guiadas)            | Cero costo y cero configuración.    | Solo preguntas de una lista; no es conversación libre.                                                                      |

Propuesta: construir el chatbot de forma que se pueda cambiar de A a B
sin reescribir código. Falta tu decisión (ver sección 12).

# 9. Gráficos

- Barras de probabilidad: local / empate / visitante.

- Mapa de calor de marcadores exactos más probables.

- Línea de forma: puntos de los últimos 10 partidos de cada equipo.

- Comparación local vs. visitante (goles, córners, tiros).

- Distribución de córners y de goles totales.

- Ranking de goleadores con su probabilidad de anotar.

- Gráfico de factores: cuánto subió o bajó la probabilidad cada variable
  de contexto.

Todos se hacen con Plotly: son interactivos y se ven bien en celular.

# 10. Arquitectura y despliegue

| **Característica** | **Opción A: Local**                                                | **Opción B: Nube (Render)**                                                                               |
|--------------------|--------------------------------------------------------------------|-----------------------------------------------------------------------------------------------------------|
| Disponibilidad     | Solo mientras se usa (localhost).                                  | 24/7 por URL, desde PC o celular. En el plan gratuito “duerme” tras un rato sin uso y tarda en despertar. |
| Base de datos      | SQLite (archivo futbol.db).                                        | PostgreSQL gratuito (Supabase).                                                                           |
| Stack              | Python, Pandas, Scikit-Learn, XGBoost, FastAPI, Streamlit, Plotly. | El mismo código, con despliegue automático desde GitHub.                                                  |

Orden de trabajo: primero todo funcionando en local; el despliegue en
Render + Supabase va al final de la misma tanda. FastAPI se mantiene
como capa de backend (endpoint POST /analizar), y la interfaz de
Streamlit lo consume.

# 11. Estructura del repositorio

football-predictive-analytics/

├── data/raw/ \# CSV descargados

├── data/futbol.db \# SQLite local

├── notebooks/01_exploracion_datos.ipynb

├── scripts/

│ ├── update_data.py \# descarga y actualiza datos

│ └── train.py \# entrena y evalúa modelos

├── src/

│ ├── database.py \# SQLite / PostgreSQL

│ ├── etl_pipeline.py \# limpieza y unificación de fuentes

│ ├── seasons.py \# detección automática de temporada

│ ├── features/ \# forma, H2H, Elo, descanso, rotación, bajas (ver docs/VARIABLES.md)

│ ├── models.py \# Dixon-Coles, binomial negativa, LogReg/XGBoost

│ ├── simulation.py \# Monte Carlo e incertidumbre

│ ├── lineup_ocr.py \# captura → 22 titulares

│ ├── chatbot.py \# chat con consultas a la base

│ └── api.py \# FastAPI

├── frontend/app.py \# Streamlit

├── tests/ \# pruebas automáticas

├── .gitignore requirements.txt README.md

# 12. Preguntas pendientes para Ester

7.  Chatbot: ¿opción A (API gratuita, posiblemente con cuenta de un
    adulto), B (modelo local) o C (preguntas guiadas)?

8.  GitHub: ¿el repositorio va en tu cuenta, público, con el nombre
    football-predictive-analytics?

9.  Tu computadora: ¿Windows o Mac, y cuánta RAM tiene? Define si el
    modelo local del chatbot es viable.

10. Supabase: ¿creo el proyecto de base de datos en tu cuenta conectada
    para el despliegue final?

# 13. Posibles cambios al revisar el proyecto

Decisiones tomadas por defecto. Al revisar el proyecto, marca lo que
quieras cambiar y se ajusta.

| **Tema**                     | **Decisión actual**                                    | **¿Cambiar? / Notas** |
|------------------------------|--------------------------------------------------------|-----------------------|
| Competiciones nivel 1        | Champions + 5 grandes ligas                            |                       |
| Temporadas de entrenamiento  | 5                                                      |                       |
| Idioma de la interfaz        | Español                                                |                       |
| Colores y diseño             | Tema oscuro, estilo panel deportivo                    |                       |
| Mercados mostrados           | 1X2, goles totales, ambos marcan, córners, goleadores  |                       |
| Motor de lectura de capturas | EasyOCR (gratis, local)                                |                       |
| Proveedor del chatbot        | Pendiente (pregunta 1)                                 |                       |
| Peso de factores de contexto | Lo aprende el modelo con datos históricos              |                       |
| Ajustes manuales             | Campo de bajas conocidas; sin deslizadores de “suerte” |                       |
| Despliegue                   | Local + Render/Supabase al final                       |                       |

# 14. Riesgos y límites

- **Ningún modelo acierta siempre:** el fútbol tiene mucha aleatoriedad.
  El objetivo es que las probabilidades estén bien calibradas, no
  adivinar cada resultado.

- **Acceso a datos desde la nube:** el entorno de trabajo de Claude
  puede bloquear descargas de algunos sitios. Si pasa, el script de
  descarga se deja listo y se ejecuta la primera vez en tu PC.

- **Duración:** si la sesión se corta, el progreso queda en GitHub con
  una lista de pendientes para continuar.

- **Uso:** proyecto educativo de análisis de datos; no está pensado para
  apuestas.

# 15. Directrices para asistentes de IA

11. Arquitectura desacoplada: interfaz (app.py), cálculos (models.py) y
    datos (database.py) separados.

12. Sin fuga de datos: toda variable se calcula solo con partidos
    anteriores a la fecha del encuentro.

13. Respaldo con poco historial: últimos 10 partidos + Elo cuando no hay
    H2H.

14. UX de alineaciones: captura + revisión en menos de 1 minuto;
    autocompletado ordenado por minutos jugados.

15. Probabilidades calibradas y evaluadas con Brier Score y Log-Loss.

16. No inventar datos: si una fuente no tiene un dato, se indica en la
    interfaz.

17. Cada módulo con pruebas automáticas antes de darlo por terminado.
