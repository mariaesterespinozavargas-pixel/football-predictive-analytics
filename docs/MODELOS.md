# Modelos y resultados

Cómo se predice cada partido, cómo se midió y qué tan bien sale. Todos los
números de este documento vienen de `scripts/train_models.py` (11 de
diciembre de 2026) y están en la carpeta `reports/`.

## Resumen

| | Log-Loss | Acierto 1X2 |
|---|---|---|
| Siempre la misma predicción (frecuencias históricas) | 1,073 | 44,0 % |
| **Modelo sin cuotas del partido** (el principal de la app) | **1,012** | **50,0 %** |
| **Modelo con cuotas del partido** | **1,002** | **50,6 %** |
| Cuotas de las casas de apuestas al abrir el mercado | 1,002 | 50,5 % |
| Cuotas de cierre (justo antes del partido) | 1,000 | 50,8 % |

Prueba: 29.888 partidos con cuotas de 38 ligas, de julio de 2024 a
diciembre de 2026. Ninguno se usó para entrenar ni para elegir nada.

Lo más importante:

- Las probabilidades están bien calibradas. Cuando el modelo dice 70 %,
  el favorito gana cerca de 7 de cada 10 veces.
- Cuando el modelo tiene un favorito claro (60 % o más), acierta el 69,5 %
  de las veces. Pasa en uno de cada seis partidos.
- Con las cuotas del partido como una variable más, el modelo queda
  ligeramente por delante de las cuotas de apertura (1,0017 contra 1,0025)
  y apenas por detrás de las de cierre, que son la referencia más difícil
  que existe.

## Por qué el acierto no pasa del 50 %

En el 1X2 hay tres resultados posibles, y en esta base el local gana el
44 % de las veces. Las casas de apuestas, con equipos de analistas e
información de lesiones al minuto, aciertan el 50,8 %. Ningún modelo
publicado con datos abiertos supera de forma estable ese nivel: un palo,
una roja temprana o un penal fallado cambian el resultado y no hay forma
de verlos venir.

Por eso la métrica principal no es el acierto sino el **Log-Loss**, que
mide si las probabilidades son honestas. Un modelo que dice 90 % y falla
recibe un castigo enorme; uno que dice 55 % y falla, uno pequeño. Para la
app importa más que el 62 % de un partido signifique 62 % de verdad que
acertar un partido más de cada cien.

## Cómo se midió

Los partidos nunca se mezclan al azar. Para cada temporada de prueba:

```
entrenamiento (2006 hasta 2 años antes) | validación (1 año) | prueba (1 temporada)
```

- Con el entrenamiento aprenden los modelos.
- Con la validación se decide cuántos árboles usar, si hace falta
  calibrar y cuánto pesa cada modelo en el ensamble.
- La prueba se mira una sola vez, al final.

Se repite tres veces: prueba 2024/25, prueba 2025/26 y prueba con lo que
va de 2026/27. Los hiperparámetros de XGBoost se eligieron antes, con la
temporada 2023/24, para no tocar las temporadas de prueba.

Además de las variables, cada fila usa solo partidos anteriores a su fecha
(ver docs/VARIABLES.md y la prueba de fuga de datos).

## Los modelos

### Resultado 1X2

Tres modelos con las mismas variables:

| Modelo | Qué es |
|---|---|
| Regresión logística | Una fórmula lineal. Es la base para comparar |
| XGBoost | Cientos de árboles de decisión pequeños; cada uno corrige los errores de los anteriores |
| CatBoost | La misma idea, con otra forma de armar los árboles |

Y tres juegos de variables:

| Versión | Qué usa | Cuándo se usa |
|---|---|---|
| solo_estadisticas | Forma, Elo, Dixon-Coles, calendario, tabla, estilo, H2H, liga | Referencia |
| **sin_cuotas** | Lo anterior + la opinión del mercado en los partidos anteriores de cada equipo | En la app, cuando el partido todavía no tiene cuotas |
| con_cuotas | Lo anterior + las cuotas del propio partido | En la app, cuando ya hay cuotas publicadas |

### Goles y marcadores

Dos modelos:

- **Dixon-Coles** (1997): cada equipo tiene un número de ataque y otro de
  defensa, estimados con sus marcadores. Los partidos viejos pesan menos
  (un partido de hace un año pesa la mitad, más o menos). Se ajusta por
  país con todas sus divisiones juntas, así un equipo que asciende llega
  con el nivel que traía. Se vuelve a ajustar cada semana.
- **Modelo de goles con variables**: XGBoost con pérdida de Poisson, uno
  para los goles del local y otro para los del visitante. Usa todas las
  variables, incluida la salida de Dixon-Coles.

Con los goles esperados se arma la tabla de marcadores (Poisson con la
corrección de Dixon-Coles para 0-0, 1-0, 0-1 y 1-1). De ahí salen el
marcador más probable, más/menos de 2,5 goles y ambos marcan.

### Córners

Binomial negativa. Los córners varían más de lo que permite Poisson
(varianza = media + 0,08 x media²). La media de cada equipo la predice
XGBoost con las variables de estilo. Solo existe para las 22 ligas con
córners en Football-Data.

### Ensamble y calibración

El 1X2 final es un promedio ponderado de cinco modelos: regresión
logística, XGBoost, CatBoost, el modelo de goles y Dixon-Coles. Los pesos
se eligen con la validación. Después se prueba si hace falta calibrar
(isotónica o temperatura), aprendiendo con la primera mitad de la
validación y midiendo con la segunda.

### Monte Carlo

Cada partido se simula 10.000 veces. Además del azar del propio partido,
los goles esperados se mueven un poco en cada lote de simulaciones (un 10 %
típico) para reflejar que son una estimación. Ese 10 % es un supuesto, no
algo medido. Con eso se dan rangos del 90 % para cada probabilidad, la
probabilidad de sorpresa y un nivel de confianza (alta si el favorito
saca 25 puntos o más al segundo resultado, baja si saca menos de 10).

### Goleadores

`src/models/scorers.py` reparte los goles esperados del equipo entre los
jugadores según sus goles (y xG, si hay) por 90 minutos, con un ajuste
para jugadores con pocos minutos. Está listo y probado con datos de
ejemplo, pero no tiene resultados reales porque faltan los datos de
jugadores: FBref bloquea las descargas desde la nube y hay que correrlas
desde la PC.

## Resultados en detalle

### 1X2, todas las versiones

29.888 partidos de prueba con cuotas. En Log-Loss, Brier y RPS, más bajo
es mejor.

| Modelo | Log-Loss | Brier | RPS | Acierto |
|---|---|---|---|---|
| Frecuencias históricas | 1,0728 | 0,6489 | 0,2282 | 44,0 % |
| Dixon-Coles solo | 1,0234 | 0,6136 | 0,2112 | 48,8 % |
| Regresión logística, solo estadísticas | 1,0166 | 0,6089 | 0,2088 | 49,5 % |
| XGBoost, solo estadísticas | 1,0156 | 0,6083 | 0,2086 | 49,4 % |
| Modelo de goles | 1,0131 | 0,6066 | 0,2078 | 49,9 % |
| XGBoost, sin cuotas | 1,0123 | 0,6061 | 0,2075 | 50,0 % |
| CatBoost, sin cuotas | 1,0120 | 0,6059 | 0,2075 | 50,0 % |
| **Ensamble sin cuotas** | **1,0116** | **0,6056** | **0,2073** | **50,0 %** |
| Cuotas de apertura | 1,0025 | 0,5994 | 0,2045 | 50,5 % |
| XGBoost, con cuotas | 1,0019 | 0,5991 | 0,2043 | 50,5 % |
| **Ensamble con cuotas** | **1,0017** | **0,5990** | **0,2042** | **50,6 %** |
| Cuotas de cierre | 1,0003 | 0,5979 | 0,2038 | 50,8 % |

Por temporada, el ensamble sin cuotas da 1,0113 (2024/25), 1,0135
(2025/26) y 1,0042 (2026/27, 5.391 partidos hasta el 9 de diciembre).

### Calibración

![Calibración del ensamble sin cuotas](img/calibracion_ensamble_sin_cuotas.png)

Cada punto agrupa partidos con probabilidades parecidas. Si cae sobre la
diagonal, el modelo dice la verdad. El gráfico de las casas de apuestas
está en `docs/img/calibracion_mercado_apertura.png`.

Un resultado que no se esperaba: **la calibración no hizo falta**. En las
tres temporadas, y en las tres versiones, la opción "no calibrar" ganó en
la segunda mitad de la validación. La isotónica empeoró el Log-Loss (por
ejemplo, de 1,013 a 1,026 en 2024/25), porque con 6.000 partidos memoriza
ruido. Los
modelos ya salen calibrados porque se entrenan con Log-Loss y la parada
temprana evita que se vuelvan demasiado seguros. El código de calibración
queda en el proyecto y se vuelve a probar en cada entrenamiento.

### Acierto según la confianza

| El favorito del modelo tiene | Partidos | Probabilidad media | Acierto real |
|---|---|---|---|
| 40 % o más | 79 % | 52,9 % | 53,2 % |
| 50 % o más | 40 % | 60,8 % | 60,7 % |
| 60 % o más | 17 % | 69,3 % | 69,5 % |
| 70 % o más | 7 % | 77,0 % | 76,0 % |
| 80 % o más | 2 % | 84,1 % | 84,8 % |

Ensamble sin cuotas. La columna "probabilidad media" y la de "acierto
real" casi coinciden en cada fila, que es justo lo que se busca. Esta
tabla es la que conviene mostrar en la app: un 75 % no es seguro, pero
falla una de cada cuatro veces, no más.

### Por liga

`reports/resultados_por_liga.csv` tiene las 38 ligas. El modelo sin cuotas
queda más cerca del mercado en Rusia, Portugal, Escocia y Bélgica, y más
lejos en Noruega, China, Dinamarca, Irlanda y Francia (Ligue 1). En las
ligas extra (sin tiros ni córners) la diferencia suele ser mayor, como era
de esperar.

### Goles

| Qué | Modelo | Sin modelo |
|---|---|---|
| Brier de más de 2,5 goles | 0,2424 | 0,2495 |
| Brier de ambos marcan | 0,2457 | 0,2482 |
| Acierto en más/menos de 2,5 | 57,1 % | |
| Acierto del marcador exacto más probable | 12,6 % | |
| Log-Loss del marcador exacto, modelo de goles vs. Dixon-Coles | 2,893 | 2,912 |

El marcador exacto es muy difícil: hasta el marcador más probable sale
solo una vez de cada ocho. Por eso la app muestra la tabla completa de
marcadores y no uno solo. El modelo de goles con variables gana a
Dixon-Coles solo en las tres temporadas.

### Córners

| Qué | Modelo | Promedio de entrenamiento |
|---|---|---|
| Error medio en el total de córners (2024/25) | 2,69 | 2,76 |
| Brier de más de 9,5 córners | 0,247 | 0,250 |

La binomial negativa le gana a Poisson en verosimilitud en las tres
temporadas (-2,328 contra -2,362 por equipo y partido), así que la
elección está justificada. Pero hay que decirlo claro: los córners se
predicen poco mejor que con el promedio. Dependen mucho de cómo va el
marcador durante el partido.

### Variables que más usa XGBoost

![Importancia de variables](img/importancia_variables.png)

Las primeras son el Elo, la opinión del mercado en partidos anteriores y
Dixon-Coles. Las tres miden lo mismo desde ángulos distintos: el nivel
real del equipo. El resto (forma, tabla, descanso, liga) suma poco cada
una por separado, pero juntas mueven el Log-Loss de 1,016 a 1,012.

## Experimentos

### Más historia: desde 2005 en vez de 2016

Se descargaron 11 temporadas más (de 128.685 a 232.336 partidos) y se
entrenó desde julio de 2006 en vez de julio de 2017. Misma prueba, mismos
partidos:

| | Log-Loss XGBoost sin cuotas | Log-Loss ensamble sin cuotas |
|---|---|---|
| Datos desde 2016 | 1,0132 | 1,0130 |
| Datos desde 2005 | 1,0123 | 1,0122 |

Mejora en 2024/25 y 2025/26 y empata en 2026/27. Es poco, pero es gratis,
así que se adoptó: `update_data.py` ahora baja 22 temporadas.
Detalle en `reports/experimento_historia/`.

### Qué variables sumaron

Con XGBoost y la temporada de prueba 2024/25:

| Cambio | Log-Loss |
|---|---|
| Variables de la Fase 2 | 1,0164 |
| + nivel de cada liga | 1,0164 |
| + Dixon-Coles como variable | 1,0169 |
| + opinión del mercado en partidos anteriores | 1,0136 |

Las diferencias de 0,0005 son ruido. El nivel de liga y Dixon-Coles no
cambiaron casi nada dentro de XGBoost, pero el modelo de goles, que los
usa, sí aporta al ensamble. La opinión pasada del mercado fue la variable
nueva que más ayudó. Estas pruebas se hicieron con los datos desde 2016.

### Hiperparámetros

Se probaron 16 combinaciones de XGBoost (profundidad 3 o 5, tamaño mínimo
de hoja, columnas por árbol, regularización). Todas quedaron a menos de
0,001 de Log-Loss entre sí. En estos datos las variables importan mucho
más que el ajuste fino del modelo, como sugería la recomendación inicial
del proyecto.

### Partidos futuros sin "próximo partido" (Fase 4)

Al armar la API apareció un problema. Varias variables miran el siguiente
partido de cada equipo (días hasta el próximo, si es europeo, si es una
eliminatoria). En la historia ese dato casi siempre existe: para el
local solo falta en 594 de 232.336 partidos (por ejemplo, en la última
fecha de una temporada).
Pero en un partido futuro la base no tiene el siguiente, porque solo
guarda partidos jugados. Los modelos aprendieron algo raro de ese caso
tan poco común y le daban al local varios puntos de más.

Se midió con los 5.391 partidos que los modelos no vieron (desde julio de
2026), con el ensamble sin cuotas:

| Caso | Log-Loss | Probabilidad media del local |
|---|---|---|
| Próximo partido conocido (como en la evaluación) | 1,0042 | 44,0 % |
| Próximo partido desconocido (lo que pasaba en la app) | 1,0130 | 50,8 % |
| Desconocido, con un calendario típico | 1,0045 | 43,6 % |

El local ganó el 44,6 % de esos partidos. La solución es la tercera fila:
cuando no se conoce el próximo partido se usa la mediana del entrenamiento
(`fill_unknown_next` en `src/models/predict.py`). Queda a 0,0003 del caso
con el dato real. En el ejemplo Arsenal-Liverpool, el local pasó de 61,8 %
a 53,3 %. Para repetirlo: `python scripts/experimento_proximo_partido.py`.

## Cómo reproducir

```bash
python scripts/update_data.py                 # datos desde 2005/06 (unos 25 minutos)
python scripts/build_features.py              # variables (unos 2 minutos)
python scripts/train_models.py                # Dixon-Coles + modelos + evaluación (unos 40 minutos)
python scripts/predict_match.py E0 Arsenal Liverpool 2026-12-20 --hora 17:30
```

`train_models.py` guarda los modelos en `models/modelos.pkl`. Ese archivo
no se sube a GitHub (se regenera). Los modelos guardados son los del
último corte: aprendieron con partidos hasta junio de 2025 y se ajustaron
con la temporada 2025/26.

## Límites

- Sin datos de jugadores todavía: no hay goleadores reales ni efecto de
  bajas y alineaciones. Es lo que más podría mejorar el modelo sin cuotas.
- Champions y Europa League no tienen Dixon-Coles (sus equipos vienen de
  ligas distintas) ni córners. Para Champions 2026/27 falta la fuente.
- Las ligas extra no tienen tiros, córners ni faltas.
- El rango de Monte Carlo usa un 10 % de incertidumbre en los goles
  esperados que se fijó a mano.
