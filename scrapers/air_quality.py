"""Source 2 - Open-Meteo Air Quality API (CAMS model), hourly PM2.5 / PM10 / NO2 / CO at every camera.

    python -m scrapers.air_quality
"""
from __future__ import annotations

import argparse

import numpy as np

from scrapers.common import C, fetch_open_meteo, write_csv

URL = "https://air-quality-api.open-meteo.com/v1/air-quality"
VARS = ["pm2_5", "pm10", "nitrogen_dioxide", "carbon_monoxide", "ozone", "us_aqi"]
VALID = {"pm2_5": (0, 1000), "pm10": (0, 1500), "nitrogen_dioxide": (0, 1000),
         "carbon_monoxide": (0, 50000), "ozone": (0, 1000), "us_aqi": (0, 500)}


def aqi_band(v: float) -> str:
    if np.isnan(v):
        return "unknown"
    for hi, name in ((50, "Good"), (100, "Moderate"), (150, "Unhealthy for sensitive"), (200, "Unhealthy")):
        if v <= hi:
            return name
    return "Very unhealthy"


def run(refresh: bool = False):
    print("[air] Open-Meteo air quality ...")
    df = fetch_open_meteo(URL, VARS, "air/openmeteo_aq", refresh=refresh)
    df = df.drop_duplicates(["camera_id", "time"]).sort_values(["camera_id", "time"])
    for col, (lo, hi) in VALID.items():
        bad = ~df[col].between(lo, hi) & df[col].notna()
        df.loc[bad, col] = np.nan
    num = list(VALID)
    df[num] = df.groupby("camera_id")[num].transform(lambda s: s.interpolate(limit=2, limit_area="inside"))
    df["aqi_band"] = df.us_aqi.apply(aqi_band)
    df = df.rename(columns={"time": "slot_hour"})
    print(f"  distinct model grid cells: {df[['grid_lat', 'grid_lon']].drop_duplicates().shape[0]}")
    write_csv(df, C.AIR_CSV)
    return df


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--refresh", action="store_true")
    run(ap.parse_args().refresh)
