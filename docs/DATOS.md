# Datos del proyecto

Cómo se consiguen los datos, qué hay en la base y qué falta. Se actualiza
con cada cambio en las fuentes.

## Cómo actualizar

```bash
pip install -r requirements.txt
python scripts/update_data.py            # descarga todo desde 2005/06 (unos 25 minutos la primera vez)
python scripts/update_data.py --offline  # recarga la base con lo ya descargado
python scripts/update_data.py --rebuild  # borra la base y la crea de nuevo
```

Los archivos descargados quedan en `data/raw/` y la base en `data/futbol.db`.
Ninguno de los dos se sube a GitHub: se regeneran con el script. Las temporadas
pasadas se guardan y no se vuelven a bajar; la temporada actual se refresca
cada vez.

## Fuentes

| Fuente | Qué trae | Estado (11-dic-2026) |
|---|---|---|
| Football-Data.co.uk | Resultados, tiros, córners, faltas, tarjetas y cuotas de 22 ligas principales; resultados y cuotas de 16 ligas extra | Funciona |
| openfootball (GitHub) | Champions y Europa League: resultados, ronda, prórroga y penales | Funciona |
| ClubElo | Rating Elo de clubes europeos | El servidor no responde desde la nube. Correr desde la PC. |
| FBref (soccerdata) | Goles, minutos y tiros por jugador | Bloquea descargas automáticas desde la nube (Cloudflare). Correr desde la PC. |
| Understat | Lo mismo que FBref más xG (5 grandes ligas) | Sitio en mantenimiento el 11-dic-2026. Es el respaldo de FBref. |

## Qué hay en la base (11-dic-2026)

- 229.529 partidos de Football-Data, de julio de 2005 al 9 de diciembre de 2026.
  Las ligas extra empiezan más tarde (la mayoría en 2012).
- 2.814 partidos de Champions (desde 2011/12) y Europa League (2020/21 a 2024/25).
- Los próximos partidos de las ligas con sus cuotas (`fixtures.csv` y
  `new_league_fixtures.csv` de Football-Data). Se cargan como "scheduled"
  y se completan cuando se juegan. No incluyen Champions.

En la Fase 2 la base empezaba en 2016. En la Fase 3 se probó con historia
desde 2005 y el modelo mejoró un poco (ver docs/MODELOS.md), así que ahora
se descargan 22 temporadas por defecto.
- Córners y tiros solo en las 22 ligas principales. En las ligas extra
  (Argentina, Brasil, MLS, etc.) solo hay resultado y cuotas.

## Límites conocidos

- **Champions 2026/27 todavía no está en openfootball.** Sin esa temporada,
  el análisis de Champions se apoya en las ligas nacionales y el Elo
  hasta que la fuente se actualice o se agregue otra.
- Champions falta en openfootball antes de 2011/12, y Europa League antes de 2020/21 y en 2025/26.
- En Champions 2019/20 la fuente escribe las fechas sin año. Los partidos
  de agosto de 2020 (final a ocho en Lisboa) se guardaban como agosto de
  2019. Se corrigió el lector (`src/sources/openfootball.py`: si una fecha
  sin año cae más de dos meses antes que la anterior, es del año
  siguiente) y los 11 partidos en la base.
- No hay córners gratis para Champions: se estiman con el promedio de liga
  de cada equipo (ver docs/PLAN.md).

## Jugadores desde la PC

FBref y Understat no dejan descargar desde servidores en la nube (el 12 de
diciembre de 2026 Understat devolvía su página de error y FBref un 403).
Desde una casa sí funcionan, así que se hace en dos pasos:

1. En la PC: `python scripts/descargar_jugadores.py` (necesita
   `pip install pandas requests soccerdata`). Deja `data/jugadores.csv`.
2. Donde está la base: `python scripts/update_data.py --offline --seasons 3 --jugadores data/jugadores.csv`.
   Los equipos del CSV se emparejan con los de la base igual que en
   cualquier otra descarga.

## Auditoría (diciembre de 2026)

`python scripts/auditar_datos.py` revisa la base y deja el detalle en
`reports/auditoria_datos.json`. No cambia nada; solo informa.

| Qué se revisó | Resultado |
|---|---|
| Partidos repetidos (misma fecha y equipos) | 0 |
| Mismo cruce con un día de diferencia | 0 |
| Equipo con dos partidos el mismo día | 2 (era el error de fechas de Champions 2019/20, ya corregido) |
| Goles negativos, local = visitante, jugados en el futuro | 0 |
| Partidos con más de 10 goles de un equipo | 1 (VVV Venlo 0-13 Ajax, 24-10-2020: es real) |
| Más tiros a puerta que tiros | 9 |
| Hubo goles, pero 0 tiros a puerta de los dos equipos | 10 de 57 con tiros a puerta en cero |
| Cuotas de cierre con margen fuera de 0,98-1,30 | 35 de 173.602 |
| Estados | 232.336 jugados, 4 por jugar, 2 cancelados, 1 adjudicado en mesa |

Lo imposible se deja vacío al cargar los partidos (`clean_stats` en
`src/features/data.py`), para que un 0 que en realidad es "sin dato" no
cuente como un partido sin tiros. Son unos 50 partidos de 232.000, así
que no cambia los resultados, pero evita errores raros en partidos
concretos. Los partidos cancelados y adjudicados en mesa nunca entraron a
los modelos (solo cuentan los `played`).

Otras reglas que ya se cumplían y se comprobaron:

- Todas las variables usan solo partidos anteriores a la fecha del
  partido (`scripts/build_features.py --check` lo prueba al azar).
- Un dato que falta queda vacío, nunca en 0. XGBoost y CatBoost saben
  manejar vacíos; la regresión logística usa la mediana del entrenamiento.
- Cada partido guarda de qué fuente vino (`source`) y cada descarga queda
  en la tabla `data_updates`.

## Nombres de equipos

Cada fuente escribe los nombres a su manera ("Club Atlético de Madrid",
"Ath Madrid", "Atletico"). El nombre oficial dentro del proyecto es el de
Football-Data. `src/team_names.py` empareja los demás así, siempre dentro
del mismo país:

1. alias escritos a mano en `data/reference/team_aliases.csv`;
2. mismo nombre sin acentos ni siglas (FC, CF, SC...);
3. un nombre contiene al otro ("Bayer Leverkusen" y "Leverkusen"), solo si hay un único candidato;
4. parecido alto con rapidfuzz, solo si el segundo candidato queda lejos.

Lo que no se puede emparejar con seguridad se guarda como equipo nuevo y
aparece en `data/reports/team_name_matches.csv` para revisarlo. Si se
agrega un alias, hay que correr el script con `--rebuild`.
