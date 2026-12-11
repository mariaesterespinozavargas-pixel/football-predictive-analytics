"""Estadio y viaje del visitante.

- neutral: 1 si se juega en campo neutral (finales); ahí no hay localía.
- cross_border: 1 si los equipos son de países distintos (copas europeas).
- travel_km: distancia entre el estadio del partido y el estadio del
  visitante (fórmula del haversine). Necesita coordenadas en la tabla
  stadiums; mientras esa tabla esté vacía queda vacía y travel_known = 0.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

EARTH_KM = 6371.0


def haversine_km(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 2 * EARTH_KM * np.arcsin(np.sqrt(a))


def travel_features(fixtures: pd.DataFrame, stadiums: pd.DataFrame | None = None) -> pd.DataFrame:
    out = pd.DataFrame(index=fixtures.index)
    out["neutral"] = fixtures["neutral"].astype(int)
    out["cross_border"] = (fixtures["home_country"] != fixtures["away_country"]).astype(int)
    lat = pd.Series(np.nan, index=fixtures.index)
    lon = pd.Series(np.nan, index=fixtures.index)
    if "stadium_lat" in fixtures:  # estadio elegido por la usuaria
        lat, lon = fixtures["stadium_lat"].astype(float), fixtures["stadium_lon"].astype(float)
    if stadiums is not None and not stadiums.empty:
        st = stadiums.dropna(subset=["team_id", "latitude", "longitude"]).drop_duplicates("team_id")
        st = st.set_index("team_id")
        home_lat = fixtures["home_team_id"].map(st["latitude"])
        home_lon = fixtures["home_team_id"].map(st["longitude"])
        lat, lon = lat.fillna(home_lat), lon.fillna(home_lon)
        away_lat = fixtures["away_team_id"].map(st["latitude"])
        away_lon = fixtures["away_team_id"].map(st["longitude"])
        out["travel_km"] = haversine_km(lat, lon, away_lat, away_lon)
    else:
        out["travel_km"] = np.nan
    out["travel_known"] = out["travel_km"].notna().astype(int)
    return out
