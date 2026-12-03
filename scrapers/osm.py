"""Source 4 - OpenStreetMap via the Overpass API: road attributes and points of interest around each camera.

  * one bbox query of major roads (with geometry): nearest road to each camera -> class, lanes, maxspeed, oneway
  * one bounding-box query: traffic signals, bus stops, BTS/MRT/rail stations, schools, hospitals,
    markets, malls, offices -> counts within NEAR_RADIUS_M and distance to nearest rail station

    python -m scrapers.osm
"""
from __future__ import annotations

import argparse
import re
import time

import numpy as np
import pandas as pd

from scrapers.common import C, haversine_m, load_cameras, load_raw, save_raw, session, write_csv

ENDPOINTS = ["https://overpass-api.de/api/interpreter", "https://lz4.overpass-api.de/api/interpreter",
             "https://z.overpass-api.de/api/interpreter"]
ROAD_RANK = {"motorway": 7, "trunk": 6, "primary": 5, "secondary": 4, "tertiary": 3,
             "unclassified": 2, "residential": 1, "service": 0, "living_street": 0}
MAJOR_ROAD_REGEX = "^(motorway|trunk|primary|secondary|tertiary|unclassified)(_link)?$"


def overpass(s, query: str) -> dict:
    last = None
    for url in ENDPOINTS:
        try:
            r = s.post(url, data={"data": query}, timeout=240)
            if r.status_code == 200 and r.headers.get("content-type", "").startswith("application/json"):
                return r.json()
            last = f"{url} -> HTTP {r.status_code}"
        except Exception as e:  # noqa: BLE001
            last = f"{url} -> {e}"
        time.sleep(3)
    raise RuntimeError(f"All Overpass endpoints failed: {last}")


def parse_int(v) -> float:
    if v is None:
        return np.nan
    nums = [int(x) for x in re.findall(r"\d+", str(v))]
    return float(max(nums)) if nums else np.nan


# --------------------------------------------------------------------------- roads per camera
def camera_roads(s, cams: pd.DataFrame, refresh: bool) -> pd.DataFrame:
    """One bbox query for all non-residential roads (with geometry), then the nearest road to each
    camera is found locally. Per-camera Overpass queries get rate-limited (~1/min), this needs one call."""
    name = "osm/roads_bbox.json"
    data = None if refresh else load_raw(name)
    if data is None:
        pad = 0.005
        bb = f"{cams.latitude.min()-pad},{cams.longitude.min()-pad},{cams.latitude.max()+pad},{cams.longitude.max()+pad}"
        q = (f'[out:json][timeout:240];way[highway~"{MAJOR_ROAD_REGEX}"]({bb});'
             f'out tags geom;')
        data = overpass(s, q)
        save_raw(name, data)

    # explode ways into line segments in a local metric projection
    lat0, lon0 = cams.latitude.mean(), cams.longitude.mean()
    kx, ky = 111_320 * np.cos(np.radians(lat0)), 110_540

    def proj(lat, lon):
        return np.column_stack([(np.asarray(lon) - lon0) * kx, (np.asarray(lat) - lat0) * ky])

    tags, A, B, wid = [], [], [], []
    for e in data["elements"]:
        g = e.get("geometry")
        if not g or len(g) < 2:
            continue
        pts = proj([p["lat"] for p in g], [p["lon"] for p in g])
        A.append(pts[:-1]); B.append(pts[1:]); wid.append(np.full(len(pts) - 1, len(tags)))
        tags.append(e.get("tags", {}))
    A, B, wid = np.vstack(A), np.vstack(B), np.concatenate(wid)
    AB = B - A
    L2 = np.maximum((AB ** 2).sum(1), 1e-9)
    print(f"  roads: {len(tags):,} ways, {len(A):,} segments")

    def rank(t):
        return ROAD_RANK.get(t["highway"].replace("_link", ""), -1)

    rows = []
    for cam, P in zip(cams.itertuples(), proj(cams.latitude, cams.longitude)):
        tt = np.clip(((P - A) * AB).sum(1) / L2, 0, 1)
        d = np.hypot(*(A + tt[:, None] * AB - P).T)
        # min distance per way
        dway = pd.Series(d).groupby(wid).min()
        near = dway[dway <= 60]
        rec = {"camera_id": cam.camera_id, "dist_nearest_major_road_m": round(float(dway.min()), 1),
               "n_major_ways_60m": int(len(near))}
        if len(near):
            ways = [tags[i] for i in near.sort_values().index]
            surface = [t for t in ways if not t["highway"].startswith("motorway")]
            best = (surface or ways)[0]         # nearest surface road = the road the camera watches
            rec["near_expressway"] = any(t["highway"].startswith("motorway") for t in ways)
        else:
            best = tags[int(dway.idxmin())]
            ways = [best]
        rec.update(
            road_name=best.get("name:en") or best.get("name"),
            road_class=best["highway"].replace("_link", "") if len(near) else "minor",
            road_rank=rank(best) if len(near) else 1,
            lanes=parse_int(best.get("lanes")),
            max_lanes_nearby=max((v for v in (parse_int(t.get("lanes")) for t in ways) if not np.isnan(v)), default=np.nan),
            maxspeed=parse_int(best.get("maxspeed")),
            oneway=best.get("oneway") == "yes",
            has_bridge_or_flyover=any(t.get("bridge") == "yes" for t in ways),
            is_intersection=len({t.get("name") for t in ways if t.get("name")}) >= 2,
        )
        rows.append(rec)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- POIs in bbox
def pois(s, cams: pd.DataFrame, refresh: bool) -> pd.DataFrame:
    name = "osm/pois_bbox.json"
    data = None if refresh else load_raw(name)
    if data is None:
        pad = 0.01
        bb = f"{cams.latitude.min()-pad},{cams.longitude.min()-pad},{cams.latitude.max()+pad},{cams.longitude.max()+pad}"
        q = f"""[out:json][timeout:200];
        (
          node[highway=traffic_signals]({bb});
          node[highway=bus_stop]({bb});
          nwr[railway=station]({bb});
          nwr[public_transport=station]({bb});
          nwr[amenity~"^(school|university|college|hospital|marketplace)$"]({bb});
          nwr[shop=mall]({bb});
          nwr[office]({bb});
        );
        out center tags;"""
        data = overpass(s, q)
        save_raw(name, data)
    rows = []
    for e in data["elements"]:
        t = e.get("tags", {})
        lat = e.get("lat", e.get("center", {}).get("lat"))
        lon = e.get("lon", e.get("center", {}).get("lon"))
        if lat is None:
            continue
        if t.get("highway") == "traffic_signals":
            cat = "traffic_signal"
        elif t.get("highway") == "bus_stop":
            cat = "bus_stop"
        elif t.get("railway") == "station" or t.get("public_transport") == "station":
            cat = "rail_station"
        elif t.get("amenity") in ("school", "university", "college"):
            cat = "school"
        elif t.get("amenity") == "hospital":
            cat = "hospital"
        elif t.get("amenity") == "marketplace":
            cat = "market"
        elif t.get("shop") == "mall":
            cat = "mall"
        elif "office" in t:
            cat = "office"
        else:
            continue
        rows.append((f"{e['type']}/{e['id']}", cat, t.get("name:en") or t.get("name"), lat, lon))
    df = pd.DataFrame(rows, columns=["osm_id", "category", "name", "latitude", "longitude"])
    # the same station is often both a node and a way -> dedupe by category + name + ~100 m grid
    df["_k"] = df.category + "|" + df.name.fillna(df.osm_id) + "|" + (df.latitude * 1000).round().astype(str) \
        + (df.longitude * 1000).round().astype(str)
    return df.drop_duplicates("_k").drop(columns="_k").reset_index(drop=True)


def poi_features(cams: pd.DataFrame, p: pd.DataFrame) -> pd.DataFrame:
    d = haversine_m(cams.latitude.values[:, None], cams.longitude.values[:, None],
                    p.latitude.values[None, :], p.longitude.values[None, :])
    feats = pd.DataFrame({"camera_id": cams.camera_id})
    for cat in sorted(p.category.unique()):
        m = (p.category == cat).values
        feats[f"n_{cat}_{C.NEAR_RADIUS_M}m"] = (d[:, m] <= C.NEAR_RADIUS_M).sum(1)
        feats[f"dist_{cat}_m"] = d[:, m].min(1).round(0)
    return feats


def run(refresh: bool = False):
    print("[osm] Overpass API ...")
    s = session()
    cams = load_cameras()
    roads = camera_roads(s, cams, refresh)
    p = pois(s, cams, refresh)
    print("  POIs:", p.category.value_counts().to_dict())
    feats = cams[["camera_id", "latitude", "longitude"]].merge(roads, on="camera_id", how="left") \
        .merge(poi_features(cams, p), on="camera_id", how="left")
    # cleansing: lanes missing for many OSM ways -> impute with median of the same road class
    feats["near_expressway"] = feats.near_expressway.fillna(False).astype(bool)
    feats["lanes_imputed"] = feats.lanes.isna()
    feats["lanes"] = feats.lanes.fillna(feats.groupby("road_class").lanes.transform("median")).fillna(feats.lanes.median())
    write_csv(p, C.OSM_POI_CSV)
    write_csv(feats, C.OSM_CSV)
    return feats


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--refresh", action="store_true")
    run(ap.parse_args().refresh)
