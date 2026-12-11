# Variables del modelo

Este documento explica qué se calcula para cada partido antes de entrenar
los modelos, de dónde sale cada número y qué pasa cuando falta un dato. El
código está en `src/features/`.

| | |
|---|---|
| Partidos con variables | 232.336 (julio 2005 a diciembre 2026) |
| Variables por partido | 185 (más 5 de Dixon-Coles que se agregan al entrenar) |
| Tiempo de cálculo | alrededor de 2 minutos |
| Revisión de fuga de datos | 12 de 12 fechas en la Fase 2 y 8 de 8 con las variables nuevas, sin diferencias (11-dic-2026) |

## Cómo generarlas

```bash
python scripts/update_data.py                 # primero, los datos
python scripts/build_features.py              # tabla de variables -> data/features.csv.gz
python scripts/build_features.py --check 20   # además revisa la fuga de datos en 20 fechas
```

Para un partido que todavía no se jugó, la interfaz llama a
`fixture_features()` en `src/features/build.py`. Usa el mismo código que la
tabla de entrenamiento, así el modelo recibe en la app las mismas variables
con las que aprendió.

## Sin datos del futuro

Cada variable usa solo partidos jugados antes de la fecha del encuentro.
Los partidos del mismo día tampoco cuentan. Hay dos controles:

1. En `tests/test_features.py` se borran los resultados desde una fecha y
   se vuelven a calcular las variables de ese día: tienen que salir
   idénticas. Otra prueba cambia el marcador de un partido y comprueba que
   sus propias variables no se mueven.
2. `scripts/build_features.py --check N` hace lo mismo con la base real en
   N fechas elegidas al azar.

Dos datos sí miran hacia adelante, porque se saben antes del partido: la
fecha del próximo partido de cada equipo (el calendario sale con semanas
de anticipación) y la lista de equipos de cada liga.

## Las variables

En los nombres, `home_` es el equipo local, `away_` el visitante y `diff_`
la resta entre los dos.

### Forma y momento

| Variable | Qué mide |
|---|---|
| `form5_*`, `form10_*` | Puntos por partido, goles a favor, goles en contra y porcentaje de victorias en los últimos 5 y 10 partidos, en cualquier competición |
| `form_ewm_*`, `ewm_sot_*`, `ewm_corners_*` | Lo mismo con media exponencial: el último partido pesa cerca de 18 % y el de hace diez partidos, cerca de 3 % |
| `streak_win`, `streak_unbeaten`, `streak_winless`, `streak_loss` | Partidos seguidos ganando, sin perder, sin ganar o perdiendo |
| `venue_ppg`, `venue_gf`, `venue_ga`, `venue_corners_*` | Últimos 10 partidos del local jugando en casa y del visitante jugando fuera |

### Nivel real del equipo

| Variable | Qué mide |
|---|---|
| `home_elo`, `away_elo`, `elo_diff`, `elo_exp_home` | Rating Elo y probabilidad esperada del local según el Elo (ver la sección del Elo propio) |
| `att_adj10`, `def_adj10` | Goles hechos menos los que el rival suele recibir, y goles que el rival suele marcar menos los recibidos. Promedio de 10 partidos. Marcarle 2 al líder pesa más que marcarle 2 al último |
| `sot_att_adj10`, `sot_def_adj10` | La misma idea con tiros a puerta |
| `clash_home_att_vs_away_def`, `clash_away_att_vs_home_def` | Ataque ajustado de un equipo frente a la defensa ajustada del otro |

En la fuerza ajustada se usa una resta y no una división: si un rival casi
no recibe goles, dividir entre un número cercano a cero daría valores
enormes.

### Estilo de juego

| Variable | Qué mide |
|---|---|
| `avg10_fouls_f`, `avg10_yellow_f`, `avg10_red_f` | Faltas y tarjetas por partido (agresividad) |
| `avg10_corners_*`, `avg10_corner_share`, `clash_corners` | Córners a favor y en contra, qué parte de los córners del partido saca el equipo, y cómo se cruzan los dos equipos |
| `avg10_shots_*`, `avg10_sot_*` | Tiros y tiros a puerta por partido |
| `conversion10`, `save_rate10` | Goles por cada tiro a puerta, y qué parte de los tiros a puerta del rival no terminan en gol |

### Historial directo

| Variable | Qué mide |
|---|---|
| `h2h_n`, `h2h_score`, `h2h_gd`, `h2h_goals` | Últimos 6 enfrentamientos: cuántos hay, resultado medio del local (1 gana, 0,5 empata, 0 pierde), diferencia de goles y goles totales |
| `h2h_score_adj` | El historial mezclado con un respaldo (forma de 10 partidos y Elo). Con pocos enfrentamientos manda el respaldo |
| `h2h_reliable` | 1 si hay al menos 3 enfrentamientos |

La mezcla es `(n x h2h + 3 x respaldo) / (n + 3)`, donde n es el número de
enfrentamientos.

### Calendario, cansancio y motivación

| Variable | Qué mide |
|---|---|
| `days_rest` | Días desde el último partido (tope de 60) |
| `matches_last14d`, `matches_last21d`, `matches_last30d` | Partidos jugados en esos días, sumando liga y copas europeas |
| `prev_european`, `next_european`, `days_to_next` | Si viene de jugar en Europa o tiene un partido europeo cerca |
| `rotation_calendar` | 1 si juega liga con un partido europeo en los 4 días siguientes |
| `nothing_to_play` | 1 si ya no puede ganar la liga, no pelea puesto europeo y está salvado |
| `rotation_risk` | 1 si se cumple cualquiera de las dos anteriores |
| `position`, `season_ppg`, `season_gd`, `games_left`, `gap_leader`, `gap_europe`, `gap_relegation` | Tabla de la liga antes del partido |

### Contexto del partido

| Variable | Qué mide |
|---|---|
| `kickoff_hour`, `weekday`, `is_weekday` | Hora local del partido y día de la semana |
| `neutral`, `cross_border`, `travel_km` | Campo neutral, equipos de países distintos y distancia de viaje del visitante |
| `market_p_home`, `market_p_draw`, `market_p_away` | Probabilidades que dan las cuotas, sin el margen de la casa de apuestas |

Las cuotas del partido sirven sobre todo como punto de comparación. En la
Fase 3 se entrena un modelo con ellas y otro sin ellas, porque la app
tiene que funcionar también cuando todavía no hay cuotas publicadas.

### Cómo se juega en cada liga

| Variable | Qué mide |
|---|---|
| `league_home_rate`, `league_draw_rate` | Qué parte de los partidos de esa liga terminó en victoria local y en empate, en los últimos dos años |
| `league_goals`, `league_home_goal_share` | Goles por partido y qué parte de ellos marca el local |
| `league_n` | Cuántos partidos hay en esa ventana. Con menos de 50 se usan valores de todas las ligas juntas |

La Ligue 2 y la Serie B tienen muchos más empates que la Bundesliga. Sin
esto, el modelo trataría igual un partido parejo en cualquier liga.

### Opinión del mercado en partidos anteriores

| Variable | Qué mide |
|---|---|
| `mkt_rating` | Promedio exponencial (span 10) de lo que las cuotas esperaban del equipo en sus partidos anteriores: probabilidad de ganar menos probabilidad de perder, corregida por jugar de local o de visitante |
| `mkt_last` | Lo mismo, solo del último partido |
| `mkt_n`, `diff_mkt_rating` | Cuántos partidos con cuotas tiene (tope 10) y la diferencia entre los dos equipos |

Son cuotas de partidos ya jugados, así que no hace falta que existan
cuotas para el partido que se analiza. Resumen información que los goles
no muestran: lesiones, un cambio de entrenador o un equipo que viene
perdiendo por mala suerte. El código está en `src/features/market_history.py`.

### Dixon-Coles

| Variable | Qué mide |
|---|---|
| `dc_lambda_home`, `dc_lambda_away` | Goles esperados de cada equipo según Dixon-Coles, ajustado cada semana solo con partidos anteriores |
| `dc_p_home`, `dc_p_draw`, `dc_p_away` | Las probabilidades 1X2 que salen de esos goles |

No están en `features.csv.gz` porque se calculan aparte (tarda unos 15
minutos). Se guardan en `data/dixon_coles.csv.gz` y se unen al entrenar.
Ver docs/MODELOS.md.

### Alineación y bajas

| Variable | Qué mide |
|---|---|
| `lineup_attack_ratio` | Aporte ofensivo del once confirmado comparado con el once habitual |
| `absent_minutes_share`, `absent_starters` | Qué parte de los minutos del once habitual falta, y cuántos titulares |

El once habitual son los 11 jugadores con más minutos en la temporada.
El aporte de cada jugador es goles por 90 minutos más 0,1 por tiros por 90
minutos; con menos de 270 minutos jugados se acerca al promedio del
equipo. Si la usuaria escribe bajas conocidas, entra en su lugar el
siguiente jugador con más minutos. Estas variables solo existen para
partidos futuros y necesitan los datos de jugadores, que todavía no están.

## Elo propio

ClubElo no responde desde la nube, así que el sistema calcula su propio Elo
con todos los partidos de la base. Usa la fórmula de eloratings.net:

```
esperado = 1 / (1 + 10^(-(R_local + 65 - R_visitante) / 400))
nuevo    = R + 20 x G x (resultado - esperado)
```

La ventaja de localía es de 65 puntos (0 en campo neutral). G premia las
goleadas: vale 1 con un gol de diferencia, 1,5 con dos y (11 + diferencia)
/ 8 con tres o más. Cada partido mueve el rating, así que los resultados
recientes pesan más que los viejos. Un equipo nuevo empieza con el promedio
de su liga en ese momento.

El límite está en comparar ligas: solo se conectan entre sí por los
partidos de Champions y Europa League, y una liga como la japonesa no
tiene ninguno. Cuando se cargue ClubElo y los dos equipos tengan rating, se
usa ClubElo (`elo_is_clubelo = 1`). Las dos escalas nunca se mezclan en un
mismo partido.

## Datos que faltan

| Falta | Qué hace el sistema |
|---|---|
| Tiros, córners, faltas y tarjetas en las 16 ligas extra (Argentina, Brasil, MLS y otras), cerca del 44 % de los partidos | Esas variables quedan vacías y el modelo las trata como dato faltante |
| Cuotas previas en las ligas extra | Se usan las cuotas de cierre y `market_is_closing = 1` |
| Hora en cerca del 18 % de los partidos | `kickoff_known = 0` |
| ClubElo | Se usa el Elo propio |
| Datos de jugadores (FBref o Understat) | `player_data_known = 0` y el análisis sigue sin alineación |
| Coordenadas de estadios | `travel_km` vacío; `cross_border` cubre los viajes largos de las copas europeas |
| Próximo partido de un partido futuro | `next_known = 0` |

La tabla de posiciones es aproximada. El desempate es por diferencia de
goles y después goles a favor, los partidos totales se calculan como 2 x
(equipos - 1), la zona europea son los 4 primeros y el descenso los 3
últimos. En ligas con otro formato, como Argentina, México o la MLS, estas
variables son solo orientativas.

Football-Data guarda la hora del Reino Unido. La Bundesliga aparece a las
14:30, que en Alemania son las 15:30, así que se convierte a la hora del
país de la liga. En países con varios husos (Estados Unidos, Brasil,
México, Rusia) se usa el de la capital o la ciudad más grande.

## Primera prueba

Antes de la Fase 3 se hizo una prueba simple para ver si las variables
sirven. Se entrenó una regresión logística con partidos de julio de 2017 a
junio de 2024 y se evaluó con los 29.888 partidos con cuotas jugados desde
julio de 2024. Las variables de cuotas no se usaron.

| Predicción | Log-Loss | Brier | Acierto 1X2 |
|---|---|---|---|
| Frecuencias históricas (siempre la misma predicción) | 1,073 | 0,649 | 44,0 % |
| Variables de esta fase | 1,019 | 0,610 | 49,5 % |
| Cuotas de las casas de apuestas | 1,003 | 0,599 | 50,5 % |

En Log-Loss y Brier, cuanto más bajo, mejor. Las cuotas son la referencia
más difícil de superar. Los modelos definitivos (XGBoost, Dixon-Coles y
calibración) se entrenaron en la Fase 3: los resultados están en
docs/MODELOS.md.
