# Datos del proyecto

Cómo se consiguen los datos, qué hay en la base y qué falta. Se actualiza
con cada cambio en las fuentes.

## Cómo actualizar

```bash
pip install -r requirements.txt
python scripts/update_data.py            # descarga todo (unos 12 minutos la primera vez)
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

## Qué hay en la base (primera carga, 11-dic-2026)

- 126.502 partidos de Football-Data, de julio de 2016 al 9 de diciembre de 2026.
- 2.189 partidos de Champions (2016/17 a 2025/26) y Europa League (2020/21 a 2024/25).
- Córners y tiros solo en las 22 ligas principales. En las ligas extra
  (Argentina, Brasil, MLS, etc.) solo hay resultado y cuotas.

## Límites conocidos

- **Champions 2026/27 todavía no está en openfootball.** Sin esa temporada,
  el análisis de Champions se apoya en las ligas nacionales y el Elo
  hasta que la fuente se actualice o se agregue otra.
- Europa League falta en openfootball para 2016/17–2019/20 y 2025/26.
- Champions 2019/20 está incompleta en la fuente (faltan los partidos de
  agosto de 2020 en Lisboa).
- No hay córners gratis para Champions: se estiman con el promedio de liga
  de cada equipo (ver docs/PLAN.md).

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
