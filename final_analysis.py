"""Read-only analytical layer for Final. No scraping, inference or file writes."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

VEHICLES = ["n_car", "n_motorcycle", "n_bus", "n_truck"]
POI_NAMES = {
    "rail_station": "สถานีรถไฟ/รถไฟฟ้า",
    "school": "โรงเรียน/วิทยาลัย", "university": "มหาวิทยาลัย",
    "hospital": "โรงพยาบาล", "market": "ตลาด", "mall": "ห้าง",
    "office": "สำนักงาน",
}
HOURS = list(range(6, 21))


def read_csv(root, name, optional=False):
    path = Path(root) / name
    if optional and not path.exists():
        return pd.DataFrame()
    df = pd.read_csv(path, dtype={"camera_id": str, "nearest_camera_id": str, "ticket_id": str})
    for col in ("slot_hour", "timestamp"):
        if col in df:
            df[col] = pd.to_datetime(df[col], errors="coerce")
    return df


def boolean(series):
    return series.astype(str).str.lower().isin(["true", "1"])


def load_data(root, start, end):
    cameras = read_csv(root, "cctv_info.csv").drop_duplicates("camera_id")
    start, end = pd.Timestamp(start), pd.Timestamp(end) + pd.Timedelta(days=1)
    panel = read_csv(root, "external/panel_camera_hour.csv")
    duplicates = int(panel.duplicated(["camera_id", "slot_hour"]).sum())
    panel = panel.drop_duplicates(["camera_id", "slot_hour"], keep="last")
    panel = panel[panel.slot_hour.ge(start) & panel.slot_hour.lt(end) & panel.slot_hour.dt.hour.isin(HOURS)].copy()
    panel["hour"] = panel.slot_hour.dt.hour
    panel["date"] = panel.slot_hour.dt.normalize()
    panel["is_weekend"] = panel.slot_hour.dt.dayofweek.ge(5)
    # Rejoin original files: the saved integrated panel predates rain interval alignment.
    weather = read_csv(root, "external/weather_hourly.csv", optional=True)
    air = read_csv(root, "external/air_quality_hourly.csv", optional=True)
    if not weather.empty:
        # Precipitation labelled t covers the preceding hour; other weather variables
        # are instantaneous at t. Shift only precipitation, then recompute flags.
        rain = weather[["camera_id", "slot_hour", "precipitation"]].copy()
        rain["slot_hour"] -= pd.Timedelta(hours=1)
        weather = weather.drop(columns=[c for c in ("precipitation", "is_rain", "rain_intensity", "rain_prev_3h") if c in weather])
        weather = weather.merge(rain, on=["camera_id", "slot_hour"], how="left", validate="one_to_one")
        weather = weather.rename(columns={"grid_lat": "weather_lat", "grid_lon": "weather_lon"})
        overlap = [c for c in weather if c in panel and c not in ("camera_id", "slot_hour")]
        panel = panel.drop(columns=overlap + [c for c in ("is_rain", "rain_intensity", "rain_prev_3h") if c in panel])
        panel = panel.merge(weather, on=["camera_id", "slot_hour"], how="left", validate="one_to_one")
    else:
        panel = panel.drop(columns=[c for c in ("precipitation", "is_rain", "rain_intensity", "rain_prev_3h") if c in panel])
    if not air.empty:
        air = air.rename(columns={"grid_lat": "air_lat", "grid_lon": "air_lon"})
        overlap = [c for c in air if c in panel and c not in ("camera_id", "slot_hour")]
        panel = panel.drop(columns=overlap).merge(air, on=["camera_id", "slot_hour"], how="left", validate="one_to_one")
    else:
        panel = panel.drop(columns=[c for c in ("pm2_5", "pm10", "nitrogen_dioxide", "aq_lat", "aq_lon") if c in panel])
    panel = panel.merge(cameras[["camera_id", "location", "latitude", "longitude"]], on="camera_id", how="left", validate="many_to_one")
    tickets = read_csv(root, "external/traffy_complaints.csv", optional=True)
    if not tickets.empty:
        tickets = tickets.drop_duplicates("ticket_id")
        tickets = tickets[tickets.timestamp.ge(start) & tickets.timestamp.lt(end)].copy()
    return {"cameras": cameras, "panel": panel, "weather": weather, "air": air,
            "tickets": tickets, "duplicates_removed": duplicates}


def weighted_summary(panel, keys):
    """Frame-weighted means, never rounded detection reconstructions."""
    metrics = [c for c in ["n_total", "pcu", *VEHICLES] if c in panel]
    p = panel.copy()
    for col in metrics:
        p[col] = p[col] * p.frames
    out = p.groupby(keys, observed=True)[metrics + ["frames"]].sum(min_count=1)
    out[metrics] = out[metrics].div(out.frames.replace(0, np.nan), axis=0)
    out["camera_hours"] = panel.groupby(keys, observed=True).size()
    for col in VEHICLES:
        if col in out:
            out[col + "_share"] = out[col] / out.n_total.replace(0, np.nan)
    return out.reset_index()


def cluster_place_names(counts, labels):
    """Describe relative POI concentration, without forcing one land use per cluster."""
    if counts.empty or labels.empty:
        return {}
    z = (counts - counts.mean()) / counts.std(ddof=0).replace(0, 1)
    means = z.groupby(labels).mean()
    raw = counts.groupby(labels).mean()
    result = {}
    for cluster, row in means.iterrows():
        ranked = row[row.gt(.25)].sort_values(ascending=False, kind="stable")
        if ranked.empty:
            result[int(cluster)] = "พื้นที่ผสม" if raw.loc[cluster].sum() > 0 and raw.loc[cluster].sum() >= counts.sum(axis=1).mean() else "สถานที่โดยรวมเบาบาง"
            continue
        columns = [ranked.index[0]]
        if len(ranked) > 1 and ranked.iloc[1] >= .5 * ranked.iloc[0]:
            columns.append(ranked.index[1])
        result[int(cluster)] = "ใกล้" + "และ".join(POI_NAMES[c.removeprefix("poi_count_")] for c in columns)
    return result


def fit_clusters(features, requested_k=None, already_scaled=False):
    if features.empty:
        return pd.Series(dtype="Int64", name="cluster"), pd.DataFrame(), 0
    x = features.replace([np.inf, -np.inf], np.nan)
    x = x.dropna(axis=1, how="all")
    if x.empty:
        return pd.Series(dtype="Int64", name="cluster"), pd.DataFrame(), 0
    x = x.fillna(x.median())
    z = x.to_numpy() if already_scaled else StandardScaler().fit_transform(x)
    max_k = min(10, len(x), len(np.unique(z, axis=0)))
    rows, models = [], {}
    for k in range(1, max_k + 1):
        model = KMeans(n_clusters=k, random_state=42, n_init=20).fit(z)
        models[k] = model
        score = silhouette_score(z, model.labels_) if 1 < k < len(z) else np.nan
        rows.append({"K": k, "inertia": model.inertia_, "silhouette": score})
    diagnostics = pd.DataFrame(rows)
    chosen = 1
    if max_k >= 3:
        xx = np.linspace(0, 1, max_k)
        yy = diagnostics.inertia.to_numpy()
        yy = (yy - yy[-1]) / ((yy[0] - yy[-1]) or 1)
        distance = np.abs(xx + yy - 1)
        chosen = int(np.argmax(distance[1:-1]) + 2) if distance[1:-1].max() > 1e-8 else 2
    elif max_k == 2:
        chosen = 2
    if requested_k is not None:
        chosen = max(1, min(int(requested_k), max_k))
    raw = pd.Series(models[chosen].labels_, index=x.index)
    # Deterministic ordering for a fixed fit. Never promise identity across fits.
    order = x.groupby(raw).mean().sum(axis=1).sort_values(kind="stable").index
    labels = raw.map({old: i + 1 for i, old in enumerate(order)}).astype("Int64").rename("cluster")
    return labels, diagnostics, chosen


def poi_features(root, cameras, radius):
    # Import the repository parser: retain its OSM deduplication rules.
    from poi_clustering import load_poi_distances, radius_features
    path = Path(root) / "external/raw/osm/pois_bbox.json"
    if not path.exists():
        return pd.DataFrame(), pd.DataFrame(), "ไม่พบ POI ต้นฉบับ"
    valid = cameras.dropna(subset=["latitude", "longitude"]).copy()
    pois, distances = load_poi_distances(path, valid)
    if pois.empty:
        return pd.DataFrame(), pd.DataFrame(), "ไม่มี POI ที่อ่านได้"
    counts, links = radius_features(valid, pois, distances, radius, list(POI_NAMES))
    # The cache contains returned features, not the exact downloaded polygon.
    # Its point envelope is only a conservative boundary diagnostic.
    margin_lat = radius / 111195
    margin_lon = radius / (111195 * np.cos(np.radians(valid.latitude)))
    edge = ((valid.latitude - margin_lat < pois.latitude.min()) |
            (valid.latitude + margin_lat > pois.latitude.max()) |
            (valid.longitude - margin_lon < pois.longitude.min()) |
            (valid.longitude + margin_lon > pois.longitude.max()))
    note = (f"วงรัศมีของ {int(edge.sum())} กล้องเกินกรอบจุด POI ที่พบ: จำนวนอาจไม่ครบ "
            "กรอบจุดนี้ไม่ใช่ขอบเขตดาวน์โหลดที่ยืนยันแล้ว") if edge.any() else "ขอบเขตดาวน์โหลด OSM ไม่ได้บันทึกไว้ จึงยืนยันความครบถ้วนของ POI ไม่ได้"
    return counts, links, note


def filter_panel(panel, dates, hours, day_type, camera_ids):
    lo, hi = pd.Timestamp(dates[0]), pd.Timestamp(dates[-1]) + pd.Timedelta(days=1)
    p = panel[panel.slot_hour.ge(lo) & panel.slot_hour.lt(hi) & panel.hour.between(*hours) & panel.camera_id.isin(camera_ids)]
    if day_type == "วันธรรมดา":
        p = p[~p.is_weekend]
    elif day_type == "เสาร์–อาทิตย์":
        p = p[p.is_weekend]
    return p.copy()


def select_tickets(tickets, dates, hours, day_type, camera_ids):
    if tickets.empty:
        return tickets.copy()
    lo, hi = pd.Timestamp(dates[0]), pd.Timestamp(dates[-1]) + pd.Timedelta(days=1)
    t = tickets[tickets.timestamp.ge(lo) & tickets.timestamp.lt(hi) &
                tickets.timestamp.dt.hour.between(*hours) &
                tickets.nearest_camera_id.isin(camera_ids) &
                pd.to_numeric(tickets.dist_to_camera_m, errors="coerce").le(500)].copy()
    if day_type == "วันธรรมดา":
        t = t[t.timestamp.dt.dayofweek.lt(5)]
    elif day_type == "เสาร์–อาทิตย์":
        t = t[t.timestamp.dt.dayofweek.ge(5)]
    return t


def rain_pairs(panel, metric, threshold=.5):
    if "precipitation" not in panel:
        return pd.DataFrame()
    p = panel.dropna(subset=["precipitation", metric]).copy()
    keys = ["camera_id", "hour", "is_weekend"]
    dry = p[p.precipitation.lt(threshold)]
    base = weighted_summary(dry, keys)[keys + [metric]].rename(columns={metric: "dry_baseline"})
    wet = p[p.precipitation.ge(threshold)].merge(base, on=keys, how="inner", validate="many_to_one")
    wet["difference"] = wet[metric] - wet.dry_baseline
    wet["percent_difference"] = 100 * wet.difference / wet.dry_baseline.replace(0, np.nan)
    return wet


def grid_hour(panel, value, kind):
    keys = [kind + "_lat", kind + "_lon", "slot_hour"]
    if not all(c in panel for c in keys + [value]):
        return pd.DataFrame(columns=keys + [value])
    return panel.dropna(subset=keys + [value]).groupby(keys, as_index=False)[value].mean()


def group_profile(panel, metric):
    per_camera = weighted_summary(panel, ["group", "camera_id"])
    cols = [metric] + [c + "_share" for c in VEHICLES]
    result = per_camera.groupby("group")[cols].mean()
    result.insert(0, "cameras", per_camera.groupby("group").size())
    result["camera_hours"] = panel.groupby("group").size()
    result["frames"] = panel.groupby("group").frames.sum()
    return result.reset_index()


PERIOD_NAMES = ["เช้า", "เที่ยง", "เย็น"]
REPORT_CATEGORIES = {
    "cat_traffic": "จราจร", "cat_road": "ถนน", "cat_flood": "น้ำท่วม/ระบายน้ำ",
    "cat_sidewalk": "ทางเท้า", "cat_lighting": "ไฟฟ้า/แสงสว่าง", "cat_pollution": "มลพิษ",
    "cat_cleanliness": "ความสะอาด", "cat_safety": "ความปลอดภัย", "cat_other": "อื่น ๆ",
}


def assign_periods(panel, boundaries=(10, 15)):
    morning, midday = boundaries
    if not 6 <= morning < midday < 20:
        raise ValueError("ช่วงเช้าต้องสิ้นสุดก่อนช่วงเที่ยง และช่วงเที่ยงต้องสิ้นสุดก่อน 20 น.")
    p = panel.copy()
    p["period"] = np.select([p.hour.le(morning), p.hour.le(midday)], PERIOD_NAMES[:2], default=PERIOD_NAMES[2])
    return p


def period_summary(panel, metric, boundaries=(10, 15)):
    p = assign_periods(panel, boundaries)
    cam = weighted_summary(p, ["group", "camera_id", "period"])
    g = cam.groupby(["group", "period"], as_index=False).agg(
        value=(metric, "mean"), cameras=("camera_id", "nunique"), frames=("frames", "sum"),
        camera_hours=("camera_hours", "sum"))
    dates = p.groupby(["group", "period"]).date.nunique()
    g = g.join(dates.rename("days"), on=["group", "period"])
    return g


def report_selection(tickets, dates, day_type="ทั้งหมด", hours=(0, 23), categories=None, camera_ids=None):
    """All-area reports do not inherit the CCTV-hour or 500 m filters."""
    if tickets.empty:
        return tickets.copy()
    t = tickets.drop_duplicates("ticket_id").copy()
    lo, hi = pd.Timestamp(dates[0]), pd.Timestamp(dates[-1]) + pd.Timedelta(days=1)
    t = t[t.timestamp.ge(lo) & t.timestamp.lt(hi) & t.timestamp.dt.hour.between(*hours)]
    if day_type == "วันธรรมดา":
        t = t[t.timestamp.dt.dayofweek.lt(5)]
    elif day_type == "เสาร์–อาทิตย์":
        t = t[t.timestamp.dt.dayofweek.ge(5)]
    if camera_ids is not None:
        t = t[t.nearest_camera_id.isin(camera_ids) & pd.to_numeric(t.dist_to_camera_m, errors="coerce").le(500)]
    if categories is not None:
        available = [c for c in categories if c in t]
        mask = pd.Series(False, index=t.index)
        for col in available:
            mask |= boolean(t[col])
        t = t[mask]
    return t.copy()


def complaint_grid(tickets, cell_m=250):
    """Approximate local metric grid; one ticket counted once per cell."""
    if tickets.empty:
        return pd.DataFrame(columns=["grid_id", "latitude", "longitude", "complaints"])
    t = tickets.drop_duplicates("ticket_id").dropna(subset=["latitude", "longitude"]).copy()
    t = t[t.latitude.between(-90, 90) & t.longitude.between(-180, 180)]
    sx = 111195 * np.cos(np.radians(13.75))
    t["gx"] = np.floor((t.longitude - 100) * sx / cell_m).astype(int)
    t["gy"] = np.floor((t.latitude - 13) * 111195 / cell_m).astype(int)
    result = t.groupby(["gx", "gy"]).ticket_id.nunique().rename("complaints").reset_index()
    result["longitude"] = 100 + (result.gx + .5) * cell_m / sx
    result["latitude"] = 13 + (result.gy + .5) * cell_m / 111195
    result["grid_id"] = result.gx.astype(str) + ":" + result.gy.astype(str)
    if "district" in t:
        districts = t.groupby(["gx", "gy"]).district.agg(lambda s: ", ".join(s.dropna().astype(str).unique()[:3]))
        result = result.join(districts.rename("district"), on=["gx", "gy"])
    if "address" in t:
        addresses = t.groupby(["gx", "gy"]).address.first()
        result = result.join(addresses.rename("example_address"), on=["gx", "gy"])
    return result.sort_values(["complaints", "grid_id"], ascending=[False, True]).reset_index(drop=True)


def rain_group_summary(panel, metric, threshold=.5):
    pairs = rain_pairs(panel, metric, threshold)
    columns = ["group", "dry", "wet", "difference", "percent_difference", "cameras", "pairs", "enough"]
    if pairs.empty:
        return pd.DataFrame(columns=columns), pairs
    cam_rows = []
    for (group, camera), subset in pairs.groupby(["group", "camera_id"]):
        cam_rows.append({"group": group, "camera_id": camera,
                         "dry": np.average(subset.dry_baseline, weights=subset.frames),
                         "wet": np.average(subset[metric], weights=subset.frames)})
    cam = pd.DataFrame(cam_rows)
    summary = cam.groupby("group").agg(dry=("dry", "mean"), wet=("wet", "mean"), cameras=("camera_id", "nunique"))
    summary["pairs"] = pairs.groupby("group").size()
    summary["difference"] = summary.wet - summary.dry
    summary["percent_difference"] = 100 * summary.difference / summary.dry.replace(0, np.nan)
    summary["enough"] = summary.pairs.ge(20) & summary.cameras.ge(5)
    return summary.reset_index()[columns], pairs


def weekend_comparison(panel, metric):
    columns = ["group", "weekday", "weekend", "difference", "percent_difference", "cameras", "matched_hours"]
    hourly = weighted_summary(panel, ["group", "camera_id", "hour", "is_weekend"])
    if hourly.empty:
        return pd.DataFrame(columns=columns), pd.DataFrame()
    wide = hourly.pivot(index=["group", "camera_id", "hour"], columns="is_weekend", values=metric)
    if False not in wide or True not in wide:
        return pd.DataFrame(columns=columns), pd.DataFrame()
    matched = wide.reindex(columns=[False, True]).dropna().rename(columns={False: "weekday", True: "weekend"}).reset_index()
    if matched.empty:
        return pd.DataFrame(columns=columns), matched
    matched["difference"] = matched.weekend - matched.weekday
    cam = matched.groupby(["group", "camera_id"])[["weekday", "weekend"]].mean().reset_index()
    summary = cam.groupby("group").agg(weekday=("weekday", "mean"), weekend=("weekend", "mean"), cameras=("camera_id", "nunique"))
    summary["difference"] = summary.weekend - summary.weekday
    summary["percent_difference"] = 100 * summary.difference / summary.weekday.replace(0, np.nan)
    summary["matched_hours"] = matched.groupby("group").size()
    return summary.reset_index()[columns], matched
