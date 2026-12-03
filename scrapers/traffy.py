"""Source 3 - Traffy Fondue (BMA citizen complaints) public API, paginated.

The API's `type` field is empty for this period, so complaints are categorised from the
free-text description with a Thai keyword dictionary (multi-label).

    python -m scrapers.traffy
"""
from __future__ import annotations

import argparse
import re
import time

import numpy as np
import pandas as pd

from scrapers.common import C, haversine_m, load_cameras, load_raw, save_raw, session, write_csv

URL = "https://publicapi.traffy.in.th/share/teamchadchart/search"
PAGE = 1000

CATEGORIES = {
    "traffic":    ["จราจร", "รถติด", "สัญญาณไฟ", "ไฟแดง", "ไฟเขียว", "ฝ่าไฟ", "จอดรถ", "จอดซ้อน", "จอดขวาง",
                   "กีดขวาง", "ย้อนศร", "วินมอเตอร์ไซค์", "แท็กซี่", "รถเมล์", "ป้ายรถเมล์"],
    "road":       ["ถนนชำรุด", "ถนนพัง", "หลุม", "บ่อ", "ผิวถนน", "ผิวจราจร", "ยุบ", "ทรุด", "ฝาท่อ", "ลูกระนาด",
                   "เส้นจราจร", "ทางม้าลาย", "สะพาน"],
    "flood":      ["น้ำท่วม", "น้ำขัง", "ท่อระบาย", "ระบายน้ำ", "ท่อตัน", "รอระบาย"],
    "sidewalk":   ["ทางเท้า", "ฟุตบาท", "ฟุตปาธ", "หาบเร่", "แผงลอย", "ทางเดิน"],
    "lighting":   ["ไฟส่องสว่าง", "ไฟดับ", "ไฟทาง", "เสาไฟ", "ไฟฟ้า", "สายไฟ"],
    "pollution":  ["ฝุ่น", "ควัน", "เสียงดัง", "กลิ่น", "pm2.5", "pm 2.5", "มลพิษ"],
    "cleanliness": ["ขยะ", "สกปรก", "ความสะอาด"],
    "safety":     ["อันตราย", "อุบัติเหตุ", "ความปลอดภัย", "ไม่ปลอดภัย"],
}
BKK_BBOX = (13.45, 14.10, 100.30, 100.95)   # lat_min, lat_max, lon_min, lon_max


def fetch(refresh: bool) -> list[dict]:
    s = session()
    rows, offset, total = [], 0, None
    while total is None or offset < total:
        name = f"traffy/page_{offset:06d}.json"
        page = None if refresh else load_raw(name)
        if page is None:
            r = s.get(URL, params={"start": C.STUDY_START, "end": C.STUDY_END, "limit": PAGE, "offset": offset},
                      timeout=180)
            r.raise_for_status()
            page = r.json()
            save_raw(name, page)
            time.sleep(1.0)            # be polite
        total = page["total"]
        rows.extend(page["results"])
        print(f"  {min(offset + PAGE, total):,}/{total:,}")
        if not page["results"]:
            break
        offset += PAGE
    return rows


def categorise(text: str) -> list[str]:
    t = text.lower()
    return [cat for cat, kws in CATEGORIES.items() if any(k in t for k in kws)] or ["other"]


def clean(rows: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    n0 = len(df)
    df = df.drop_duplicates("ticket_id")

    # coordinates arrive as ["lon", "lat"] strings
    coords = df.coords.apply(lambda c: c if isinstance(c, list) and len(c) == 2 else [None, None])
    df["longitude"] = pd.to_numeric(coords.str[0], errors="coerce")
    df["latitude"] = pd.to_numeric(coords.str[1], errors="coerce")
    lat0, lat1, lon0, lon1 = BKK_BBOX
    in_bkk = df.latitude.between(lat0, lat1) & df.longitude.between(lon0, lon1)

    # UTC -> Bangkok local time (CCTV timestamps are local)
    df["timestamp"] = (pd.to_datetime(df.timestamp, utc=True, format="mixed")
                       .dt.tz_convert("Asia/Bangkok").dt.tz_localize(None))
    df["last_activity"] = (pd.to_datetime(df.last_activity, utc=True, format="mixed", errors="coerce")
                           .dt.tz_convert("Asia/Bangkok").dt.tz_localize(None))
    in_window = df.timestamp.between(pd.Timestamp(C.STUDY_START), pd.Timestamp(C.STUDY_END) + pd.Timedelta(days=1))

    print(f"  removed: {n0 - len(df)} duplicates, {(~in_bkk).sum()} outside Bangkok / no coords, "
          f"{(in_bkk & ~in_window).sum()} outside study window")
    df = df[in_bkk & in_window].copy()

    df["description"] = (df.description.fillna("").str.replace(r"\s+", " ", regex=True).str.strip())
    df["categories"] = df.description.apply(categorise)
    for cat in [*CATEGORIES, "other"]:
        df[f"cat_{cat}"] = df.categories.apply(lambda c: cat in c)
    df["categories"] = df.categories.str.join("|")
    df["district"] = df.address.fillna("").str.extract(r"เขต\s*([^\s]+)", expand=False)
    df["resolved"] = df.state.eq("เสร็จสิ้น")
    df["hours_to_last_activity"] = (df.last_activity - df.timestamp).dt.total_seconds() / 3600
    df["slot_hour"] = df.timestamp.dt.floor("h")

    # nearest CCTV camera
    cams = load_cameras()
    d = haversine_m(df.latitude.values[:, None], df.longitude.values[:, None],
                    cams.latitude.values[None, :], cams.longitude.values[None, :])
    df["nearest_camera_id"] = cams.camera_id.values[d.argmin(1)]
    df["dist_to_camera_m"] = d.min(1).round(1)
    df["near_camera"] = df.dist_to_camera_m <= C.NEAR_RADIUS_M

    keep = ["ticket_id", "timestamp", "slot_hour", "latitude", "longitude", "district", "address", "org", "state",
            "resolved", "count_reopen", "hours_to_last_activity", "categories",
            *[c for c in df.columns if c.startswith("cat_")], "nearest_camera_id", "dist_to_camera_m",
            "near_camera", "description", "photo_url"]
    return df[keep].sort_values("timestamp")


def run(refresh: bool = False):
    print("[traffy] Traffy Fondue API ...")
    df = clean(fetch(refresh))
    print("  category counts:", {c[4:]: int(df[c].sum()) for c in df.columns if c.startswith("cat_")})
    print(f"  within {C.NEAR_RADIUS_M} m of a camera: {df.near_camera.sum():,}")
    write_csv(df, C.TRAFFY_CSV)
    return df


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--refresh", action="store_true")
    run(ap.parse_args().refresh)
