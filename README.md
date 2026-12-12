# Fútbol Predictivo ML

Aplicación web que calcula las probabilidades de un partido de fútbol
(local, empate o visitante, marcadores, goles, córners) con modelos de
machine learning entrenados en 232.343 partidos de 40 competiciones,
desde la temporada 2005/06 hasta diciembre de 2026.

**Probar la app:** https://futbol-predictivo.onrender.com

> Está en el plan gratuito de Render. Si nadie la abrió en los últimos
> 15 minutos, la primera visita tarda uno o dos minutos en despertar.

Proyecto de portafolio de **María Ester Espinoza Vargas** (Santa Cruz,
Bolivia), pensado para mostrar un flujo completo de ciencia de datos:
recolección y limpieza de datos, variables sin fuga de información,
modelos estadísticos y de gradient boosting, evaluación honesta contra
una referencia exigente, una API, una interfaz y el despliegue en la nube.

![Resumen de un análisis](docs/img/interfaz_resumen.png)

## Qué hace

1. Eliges la competición, el equipo local y el visitante, la fecha y, si
   quieres, la hora, el estadio y la alineación (escrita o desde una
   captura de pantalla).
2. El sistema reconstruye la situación de cada equipo justo antes de ese
   día: forma reciente, rendimiento como local o visitante, Elo, tabla,
   descanso, partidos europeos cercanos, historial directo, estilo de
   juego y lo que opinaba el mercado de apuestas en sus partidos
   anteriores. Son 173 variables.
3. Cinco modelos estiman el resultado y se combinan en un ensamble.
4. El partido se simula 10.000 veces para dar rangos de incertidumbre,
   marcadores probables, goles totales y córners.
5. La pestaña **Factores** muestra qué empujó la predicción hacia cada
   lado, y la pestaña **Chat** responde preguntas con datos de la base.

| Estadísticas y gráficos | Factores | Chat |
|---|---|---|
| ![](docs/img/interfaz_estadisticas.png) | ![](docs/img/interfaz_factores.png) | ![](docs/img/interfaz_chat.png) |

## Resultados

La evaluación usa 29.870 partidos de 38 ligas (julio de 2024 a diciembre
de 2026) que los modelos nunca vieron al entrenar ni al elegir
parámetros. La referencia son las cuotas de las casas de apuestas, que
reúnen a analistas profesionales e información de último momento.

| Modelo | Log-Loss | Brier | Acierto 1X2 |
|---|---|---|---|
| Siempre lo mismo (frecuencias históricas) | 1,0728 | 0,6489 | 44,0 % |
| Dixon-Coles solo | 1,0233 | 0,6135 | 48,9 % |
| **Ensamble sin las cuotas del partido** | **1,0113** | **0,6054** | **50,0 %** |
| **Ensamble con las cuotas del partido** | **1,0018** | **0,5990** | **50,5 %** |
| Cuotas de apertura | 1,0024 | 0,5993 | 50,5 % |
| Cuotas de cierre (justo antes del partido) | 1,0002 | 0,5979 | 50,8 % |

En Log-Loss y Brier, más bajo es mejor. Cómo leer esta tabla:

- **El modelo sin cuotas queda por detrás del mercado.** La diferencia
  (1,012 contra 1,002) es la distancia entre datos abiertos y la
  información que manejan las casas de apuestas: lesiones, alineaciones
  confirmadas, noticias. Es el modelo que usa la app cuando el partido
  todavía no tiene cuotas.
- **Con las cuotas como una variable más, el modelo empata con la
  apertura** (1,0018 contra 1,0024). Esa diferencia es muy pequeña y no
  alcanza para decir que el modelo es mejor que el mercado. La cuota de
  cierre sigue siendo la mejor referencia.
- **Un 50 % de acierto es lo normal en el 1X2.** Hay tres resultados
  posibles y el local gana el 44 % de las veces. Ni las casas de
  apuestas llegan al 51 %. Por eso la métrica principal es el Log-Loss,
  que mide si las probabilidades dicen la verdad, y no el acierto.

### ¿Las probabilidades dicen la verdad?

Si el modelo da 70 % a un equipo en muchos partidos, ese equipo debería
ganar cerca de 7 de cada 10. Eso se llama calibración:

| El favorito del modelo tiene | Partidos | Probabilidad media | Ganó de verdad |
|---|---|---|---|
| 40 % o más | 79 % | 52,9 % | 53,3 % |
| 50 % o más | 40 % | 60,9 % | 60,7 % |
| 60 % o más | 17 % | 69,3 % | 69,4 % |
| 70 % o más | 7 % | 76,9 % | 75,9 % |
| 80 % o más | 2 % | 84,1 % | 83,6 % |

<img src="docs/img/calibracion_ensamble_sin_cuotas.png" alt="Gráfico de calibración" width="480">

Las dos columnas de la derecha casi coinciden en todas las filas. Un
favorito al 75 % no es seguro: pierde o empata una de cada cuatro veces,
y la app lo dice así.

Otra forma de medirlo es el ECE (error de calibración esperado): la
diferencia media entre la probabilidad que da el favorito y lo que pasó.
El ensamble sin cuotas tiene 0,56 puntos; las cuotas de apertura, 1,12.
O sea, el modelo predice peor que el mercado quién gana, pero sus
porcentajes son igual de honestos o más.

**La confianza que muestra la app** está definida así y medida con estos
mismos partidos de prueba:

| Confianza | El favorito tiene | Partidos de prueba | El favorito ganó |
|---|---|---|---|
| Alta | 60 % o más | 5.369 | 69,3 % |
| Media | 45 a 60 % | 12.373 | 51,6 % |
| Baja | menos de 45 % | 12.713 | 40,5 % |

### Goles y córners

| Qué | Modelo | Sin modelo |
|---|---|---|
| Brier de más/menos de 2,5 goles | 0,2426 | 0,2495 |
| Brier de "ambos marcan" | 0,2456 | 0,2482 |
| Marcador exacto más probable acertado | 12,7 % | |
| Error medio en el total de córners | 2,69 | 2,76 |

El marcador exacto sale una vez de cada ocho incluso con el más probable,
así que la app muestra la tabla completa de marcadores. Los córners se
predicen apenas mejor que con un promedio: dependen mucho de cómo va el
partido.

Todo el detalle (por temporada, por liga, experimentos que no
funcionaron) está en [docs/MODELOS.md](docs/MODELOS.md).

## Cómo funciona por dentro

### 1. Datos

- [Football-Data.co.uk](https://www.football-data.co.uk): resultados,
  tiros, córners, tarjetas y cuotas de 38 ligas desde 2005/06.
- [openfootball](https://github.com/openfootball): Champions League y
  Europa League.
- Los nombres de equipos de cada fuente se unifican con alias y
  comparación aproximada de texto (`src/team_names.py`).

Regla central: **una variable de un partido solo puede usar partidos
jugados antes de ese día.** Hay un test que borra los resultados futuros
y comprueba que las variables no cambian (`scripts/build_features.py
--check`). Detalle de las 173 variables en [docs/VARIABLES.md](docs/VARIABLES.md).

### 2. Elo

Cada equipo tiene un rating que sube cuando gana y baja cuando pierde,
más o menos según lo esperado:

$$E_{local} = \frac{1}{1 + 10^{-(R_{local} + 65 - R_{visitante})/400}}$$

$$R'_{local} = R_{local} + K \cdot G \cdot (S - E_{local})$$

con $K = 20$, $S$ = 1, ½ o 0 según el resultado, 65 puntos de ventaja
por jugar en casa y $G$ creciendo con la diferencia de goles (fórmula de
World Football Elo Ratings).

### 3. Dixon-Coles

Modelo estadístico clásico para marcadores (Dixon y Coles, 1997). Cada
equipo tiene un número de ataque $a$ y uno de defensa $d$:

$$\lambda_{local} = e^{\mu + h + a_{local} - d_{visitante}}, \qquad \lambda_{visitante} = e^{\mu + a_{visitante} - d_{local}}$$

Los goles de cada lado siguen una distribución de Poisson con esas
medias, con una corrección $\tau_\rho$ para los marcadores bajos (0-0,
1-0, 0-1 y 1-1), que en la realidad son más frecuentes de lo que dice
Poisson:

$$P(X = x, Y = y) = \tau_\rho(x, y)\,\frac{\lambda_{local}^{x} e^{-\lambda_{local}}}{x!}\,\frac{\lambda_{visitante}^{y} e^{-\lambda_{visitante}}}{y!}$$

Los parámetros se estiman por máxima verosimilitud, dando a cada partido
un peso $e^{-0{,}0019 \cdot \text{días}}$: un partido de hace un año pesa
la mitad que uno de ayer. Se ajusta por país con todas sus divisiones
juntas, así un equipo recién ascendido llega con el nivel que traía.

### 4. Gradient boosting (XGBoost y CatBoost)

Para el resultado 1X2 se entrenan árboles de decisión en cadena: cada
árbol nuevo corrige los errores de los anteriores siguiendo el gradiente
de la función de pérdida. La pérdida es el Log-Loss multiclase:

$$\text{LogLoss} = -\frac{1}{N}\sum_{i=1}^{N} \log p_{i,\,y_i}$$

donde $p_{i,y_i}$ es la probabilidad que el modelo le dio al resultado
que de verdad ocurrió. Castiga mucho decir 90 % y fallar, y poco decir
55 % y fallar.

Se usan árboles poco profundos (profundidad 3 en XGBoost) con muchas
observaciones por hoja, y la cantidad de árboles se decide con un bloque
de validación (parada temprana). Para los goles se entrena otro XGBoost
con pérdida de Poisson, uno por cada equipo.

### 5. Ensamble y calibración

El 1X2 final es un promedio ponderado de cinco modelos: regresión
logística, XGBoost, CatBoost, el modelo de goles y Dixon-Coles. Los pesos
se buscan minimizando el Log-Loss en la validación.

Después se prueba si conviene calibrar con tres métodos: escalado por
temperatura (1 parámetro), *vector scaling* (un factor y un sesgo por
resultado, con penalización L2) y regresión isotónica. Para que la
prueba sea limpia, los pesos del ensamble y cada calibrador se aprenden
con la primera mitad de la validación y se miden con la segunda, que
ninguno vio. Resultado: **no hizo falta**. En las 9 pruebas (3
temporadas x 3 versiones) "no calibrar" quedó primero o empatado. La
isotónica empeoró siempre (de 1,013 a 1,026 en 2024/25) porque con unos
6.000 partidos memoriza ruido. Los modelos ya salen calibrados porque se
entrenan con Log-Loss y la parada temprana evita que se vuelvan
demasiado seguros.

La tabla de marcadores sale del modelo de goles y el 1X2 del ensamble, así
que antes podían no cuadrar (por ejemplo, 62 % de victoria local en el
1X2 y 58 % sumando las casillas). Ahora la tabla se ajusta para que sus
sumas den exactamente el 1X2 final, sin cambiar su forma dentro de cada
zona. Eso además mejoró un poco el Log-Loss del marcador exacto en las
tres temporadas (2,924 a 2,923 de media).

### 6. Monte Carlo

Cada análisis simula el partido 10.000 veces. Además del azar del
partido, los goles esperados se mueven un poco en cada lote de
simulaciones (10 % típico) para reflejar que son una estimación. De ahí
salen el rango del 90 % de cada probabilidad, la probabilidad de
sorpresa y el nivel de confianza. Ese 10 % es un supuesto fijado a
mano, no algo medido, y así se indica en la app.

### 7. Validación temporal

Los partidos nunca se mezclan al azar. Para cada temporada de prueba
(2024/25, 2025/26 y lo que va de 2026/27):

```
entrenamiento (2006 hasta 2 años antes) | validación (1 año) | prueba (1 temporada)
```

La prueba se mira una sola vez, al final. Los hiperparámetros de XGBoost
se eligieron antes, con la temporada 2023/24.

## Arquitectura

```
Navegador ──► Web (Streamlit, Render) ──HTTP──► API (FastAPI, Render) ──► PostgreSQL (Supabase)
                                                   │
                                                   └─ modelos entrenados (models/modelos.pkl)
```

- **API** (`src/api/`): FastAPI. Rutas `/analizar`, `/equipos`,
  `/competiciones`, `/chat`, `/alineacion/captura` y otras. Documentación
  en [docs/API.md](docs/API.md) y, con la API corriendo, en `/docs`.
- **Web** (`frontend/`): Streamlit con gráficos Plotly. No toca la base
  ni los modelos: todo lo pide a la API ([docs/INTERFAZ.md](docs/INTERFAZ.md)).
- **Chat** (`src/chatbot.py`): elige una de siete consultas fijas a la
  base y responde con esos números. Con una clave de Gemini redacta en
  lenguaje natural; sin clave usa plantillas. Cualquier cifra que no
  esté en los datos se descarta ([docs/CHAT_Y_CAPTURAS.md](docs/CHAT_Y_CAPTURAS.md)).
- **Base de datos**: SQLite en la computadora, PostgreSQL en Supabase.
  El mismo código sirve para las dos (`DATABASE_URL`).

### Publicarlo gratis con 512 MB de memoria

El plan gratuito de Render da 512 MB. La primera versión de la API
llegaba a unos 950 MB en cada análisis, porque calculaba las variables de
todos los equipos de la base para quedarse con dos. Se cambió a un modo
liviano que solo usa los partidos que cada variable necesita (los de los
dos equipos, sus últimos rivales y la competición). Un test y 50 partidos
reales comprueban que el resultado es idéntico al del cálculo completo.
Con eso y la lectura de la base por partes, cada análisis bajó de 7 s a
1 s, y la API publicada carga los partidos desde 2012 (unos 400 MB en
uso). Con historia desde 2012 las probabilidades cambian 0,07 puntos en
promedio frente a la historia completa. Detalle en
[docs/DESPLIEGUE.md](docs/DESPLIEGUE.md).

## Usarlo en tu computadora

Requiere Python 3.12.

```bash
git clone https://github.com/mariaesterespinozavargas-pixel/football-predictive-analytics
cd football-predictive-analytics
python -m venv .venv
.venv\Scripts\activate            # en Windows (en Mac/Linux: source .venv/bin/activate)
pip install -r requirements.txt

python scripts/update_data.py     # descarga los datos (unos 25 minutos)
python scripts/train_models.py    # entrena y evalúa (unos 40 minutos)
streamlit run frontend/app.py     # abre la app en el navegador
```

Para no esperar, `python scripts/preparar_render.py` descarga la base y
los modelos ya listos (los mismos que usa la versión publicada).

Pruebas: `python -m pytest` (132 pruebas, unos 30 segundos).

## Estructura

```
src/
  sources/      descarga de cada fuente (Football-Data, openfootball, ClubElo, FBref)
  features/     las 173 variables, una carpeta por tema
  models/       Dixon-Coles, XGBoost/CatBoost, goles, córners, ensamble, Monte Carlo
  api/          FastAPI
  chatbot.py    chat con datos de la base
  lineup_ocr.py lectura de alineaciones desde capturas
frontend/       interfaz Streamlit
scripts/        actualizar datos, entrenar, experimentos, preparar Render
tests/          pruebas automáticas
docs/           plan, datos, variables, modelos, API, interfaz, despliegue
reports/        resultados de la evaluación en CSV
```

## Límites

- Hay goles y minutos por jugador solo para las 5 grandes ligas
  (FBref, 2025/26 y 2026/27), descargados desde una PC porque FBref
  bloquea la nube. Con eso hay goleadores, pero la alineación todavía no
  cambia el 1X2: los modelos se entrenaron sin datos de jugadores.
- La Champions 2026/27 todavía no está en la fuente abierta.
- Las ligas fuera del grupo principal de Football-Data no tienen tiros,
  córners ni faltas.
- Es un proyecto educativo. Las probabilidades no son consejos de
  apuestas.

## Créditos de datos

Resultados y cuotas: Football-Data.co.uk. Competiciones europeas:
openfootball (dominio público). Fórmula Elo: World Football Elo Ratings.
Dixon, M. y Coles, S. (1997). *Modelling Association Football Scores and
Inefficiencies in the Football Betting Market*. Journal of the Royal
Statistical Society, Series C, 46(2), 265-280.
