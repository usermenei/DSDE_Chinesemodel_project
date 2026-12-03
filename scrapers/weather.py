"""Source 1 - Open-Meteo Historical Weather API (ERA5 reanalysis), hourly, at every camera.

    python -m scrapers.weather
"""
from __future__ import annotations

import argparse

import numpy as np

from scrapers.common import C, fetch_open_meteo, write_csv

URL = "https://archive-api.open-meteo.com/v1/archive"
VARS = ["temperature_2m", "relative_humidity_2m", "apparent_temperature", "precipitation", "rain",
        "cloud_cover", "wind_speed_10m", "weather_code", "is_day"]

# physically plausible ranges for Bangkok -> anything outside is set to NaN
VALID = {"temperature_2m": (10, 45), "apparent_temperature": (10, 60), "relative_humidity_2m": (0, 100),
         "precipitation": (0, 200), "rain": (0, 200), "cloud_cover": (0, 100), "wind_speed_10m": (0, 150)}


def run(refresh: bool = False):
    print("[weather] Open-Meteo archive ...")
    df = fetch_open_meteo(URL, VARS, "weather/openmeteo", refresh=refresh)

    # ---- cleansing ---------------------------------------------------------
    df = df.drop_duplicates(["camera_id", "time"]).sort_values(["camera_id", "time"])
    for col, (lo, hi) in VALID.items():
        bad = ~df[col].between(lo, hi) & df[col].notna()
        if bad.any():
            print(f"  {col}: {bad.sum()} out-of-range values -> NaN")
        df.loc[bad, col] = np.nan
    # short gaps (<=2 h) interpolated per camera; longer gaps stay missing
    num = list(VALID)
    df[num] = df.groupby("camera_id")[num].transform(lambda s: s.interpolate(limit=2, limit_area="inside"))

    # ---- features ----------------------------------------------------------
    df["is_rain"] = df.precipitation >= C.RAIN_THRESHOLD_MM
    df["rain_intensity"] = np.select(
        [df.precipitation < C.RAIN_THRESHOLD_MM, df.precipitation < 2.5, df.precipitation < 7.6],
        ["none", "light", "moderate"], "heavy")                    # WMO-style hourly thresholds
    df["rain_prev_3h"] = df.groupby("camera_id").precipitation.transform(lambda s: s.rolling(3, min_periods=1).sum())
    df = df.rename(columns={"time": "slot_hour"})
    write_csv(df, C.WEATHER_CSV)
    return df


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--refresh", action="store_true", help="ignore cached raw responses")
    run(ap.parse_args().refresh)
