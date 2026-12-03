"""Shared helpers for all scrapers: polite HTTP session, raw-response archive, geo utils."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as C  # noqa: E402


def session() -> requests.Session:
    """requests session with a descriptive User-Agent and exponential-backoff retries."""
    s = requests.Session()
    s.headers["User-Agent"] = C.HTTP_USER_AGENT
    retry = Retry(total=5, backoff_factor=2, status_forcelist=[429, 500, 502, 503, 504],
                  allowed_methods=["GET", "POST"], respect_retry_after_header=True)
    s.mount("https://", HTTPAdapter(max_retries=retry))
    s.mount("http://", HTTPAdapter(max_retries=retry))
    return s


def save_raw(name: str, obj) -> Path:
    """Keep every raw API response so the cleaning step can be re-run offline."""
    p = C.RAW_DIR / name
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, ensure_ascii=False), encoding="utf-8")
    return p


def load_raw(name: str):
    p = C.RAW_DIR / name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def load_cameras() -> pd.DataFrame:
    cams = pd.read_csv(C.CCTV_INFO)[["camera_id", "location", "location_en", "latitude", "longitude"]]
    return cams.drop_duplicates("camera_id").reset_index(drop=True)


def haversine_m(lat1, lon1, lat2, lon2) -> np.ndarray:
    """Pairwise distance in metres; inputs broadcast (use [:, None] for a matrix)."""
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 2 * 6_371_000 * np.arcsin(np.sqrt(a))


def write_csv(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, encoding="utf-8-sig")
    print(f"  -> {path.relative_to(C.ROOT)}  ({len(df):,} rows)")


# --------------------------------------------------------------------------- Open-Meteo
def fetch_open_meteo(url: str, variables: list[str], raw_prefix: str, chunk: int = 25,
                     refresh: bool = False) -> pd.DataFrame:
    """Hourly time-series for every camera location (Open-Meteo accepts many coordinates per call)."""
    cams = load_cameras()
    s = session()
    frames = []
    for i in range(0, len(cams), chunk):
        part = cams.iloc[i:i + chunk]
        raw_name = f"{raw_prefix}_{i:03d}.json"
        data = None if refresh else load_raw(raw_name)
        if data is None:
            params = {
                "latitude": ",".join(f"{v:.5f}" for v in part.latitude),
                "longitude": ",".join(f"{v:.5f}" for v in part.longitude),
                "start_date": C.STUDY_START, "end_date": C.STUDY_END,
                "hourly": ",".join(variables), "timezone": "Asia/Bangkok",
            }
            r = s.get(url, params=params, timeout=120)
            r.raise_for_status()
            data = r.json()
            save_raw(raw_name, data)
        if isinstance(data, dict):           # single location -> dict, many -> list
            data = [data]
        for cam, loc in zip(part.itertuples(), data):
            df = pd.DataFrame(loc["hourly"])
            df["camera_id"] = cam.camera_id
            df["grid_lat"], df["grid_lon"] = loc["latitude"], loc["longitude"]
            frames.append(df)
    out = pd.concat(frames, ignore_index=True)
    out["time"] = pd.to_datetime(out["time"])
    return out
