"""
Step 2 - Spatio-temporal analysis of vehicle counts (run after detect_vehicles.py).

Joins per-image YOLO counts with camera locations (cctv_info.csv) and produces

  output/maps/
    map_overview.html                 folium: heat layer + camera markers + Gi* hot/cold-spot layer
    map_heatmap_by_hour.html          folium HeatMapWithTime: average day, one frame per hour (06-20)
    map_heatmap_week.html             folium HeatMapWithTime: every hour of the whole week
    map_density_animated.html         plotly density map animated by hour-of-day
  output/figures/
    camera_hour_heatmap.png           camera x hour matrix (mean vehicles / frame)
    day_hour_heatmap.png              date x hour matrix (city-wide mean per camera)
    vehicle_mix_by_hour.png           stacked area by vehicle class
    weekday_vs_weekend.png            hourly profile weekday vs weekend
    top_cameras.png                   busiest 20 locations
    kde_by_period.png                 weighted kernel-density surface per time period
    hotspots_gistar.png               Getis-Ord Gi* hot/cold spots
  output/in_frame_heatmaps/           where vehicles appear inside each camera view
  output/*.csv, spatial_stats.json    tables for further work

Usage:  python spatial_analysis.py
"""
from __future__ import annotations

import json
import warnings

import cv2
import folium
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
from folium.plugins import HeatMap, HeatMapWithTime
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from scipy.ndimage import gaussian_filter
from scipy.stats import gaussian_kde

import config as C
from detect_vehicles import imread_unicode, imwrite_unicode

warnings.filterwarnings("ignore", category=FutureWarning)

# ---- palette (validated reference palette; light mode) ----------------------
CLASS_COLORS = {"car": "#257de0", "motorcycle": "#f47230", "bus": "#00b894", "truck": "#f2a600"}
CLASSES = list(C.VEHICLE_CLASSES.values())
BLUE_RAMP = ["#f4f8fd", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
SEQ_CMAP = LinearSegmentedColormap.from_list("seq_blue", BLUE_RAMP)
DIV_CMAP = LinearSegmentedColormap.from_list("div_br", ["#1757ac", "#6aabf1", "#efefef", "#f08a8a", "#c42b2c"])
HEAT_GRADIENT = {0.2: "#9dc8f7", 0.4: "#519ced", 0.6: "#2370cd", 0.8: "#1757ac", 1.0: "#0e3d7e"}
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "font.family": ["Tahoma", "DejaVu Sans"],   # Tahoma renders Thai on Windows
    "axes.edgecolor": "#bbbbbb", "axes.labelcolor": TEXT2, "xtick.color": TEXT2, "ytick.color": TEXT2,
    "axes.titlecolor": TEXT, "axes.titleweight": "bold", "axes.titlesize": 12, "axes.titlelocation": "left",
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": False,
    "grid.color": GRID, "grid.linewidth": 0.6, "figure.dpi": 110, "savefig.dpi": 150, "savefig.bbox": "tight",
})


# =========================================================================== data
def load_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    if not C.COUNTS_CSV.exists():
        raise SystemExit(f"{C.COUNTS_CSV} not found - run detect_vehicles.py first")
    counts = pd.read_csv(C.COUNTS_CSV, parse_dates=["timestamp"])
    counts = counts.drop_duplicates("rel_path", keep="last")
    info = pd.read_csv(C.CCTV_INFO)
    info["label"] = info.camera_id.astype(str) + " " + info.location_en.str.slice(0, 45)

    n_all = len(counts)
    counts = counts[counts["valid"].astype(bool)].copy()
    # keep hours with regular coverage (21:00 has only a single frame per camera)
    counts = counts[counts.timestamp.dt.hour.between(*C.ANALYSIS_HOURS)]
    print(f"Images: {n_all:,} total, {len(counts):,} valid ({n_all - len(counts):,} blank/unreadable removed)")

    counts["date"] = counts.timestamp.dt.date
    counts["hour"] = counts.timestamp.dt.hour
    counts["dow"] = counts.timestamp.dt.day_name()
    counts["is_weekend"] = counts.timestamp.dt.dayofweek >= 5
    counts["slot_hour"] = counts.timestamp.dt.floor("h")
    df = counts.merge(info[["camera_id", "latitude", "longitude", "location", "location_en",
                            "location_detail_en", "label"]], on="camera_id", how="inner")
    return df, info


# =========================================================================== spatial statistics
def haversine_matrix(lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    lat, lon = np.radians(lat), np.radians(lon)
    dlat = lat[:, None] - lat[None, :]
    dlon = lon[:, None] - lon[None, :]
    a = np.sin(dlat / 2) ** 2 + np.cos(lat[:, None]) * np.cos(lat[None, :]) * np.sin(dlon / 2) ** 2
    return 2 * 6371.0 * np.arcsin(np.sqrt(a))   # km


def knn_weights(dist: np.ndarray, k: int) -> np.ndarray:
    n = len(dist)
    w = np.zeros((n, n))
    d = dist.copy()
    np.fill_diagonal(d, np.inf)
    nn = np.argsort(d, axis=1)[:, :k]
    w[np.repeat(np.arange(n), k), nn.ravel()] = 1.0
    return w


def morans_i(x: np.ndarray, w: np.ndarray, perms: int, rng: np.random.Generator) -> dict:
    """Global Moran's I with row-standardised weights and a permutation pseudo p-value."""
    ws = w / w.sum(axis=1, keepdims=True)

    def stat(v):
        z = v - v.mean()
        return (len(v) / ws.sum()) * (z @ ws @ z) / (z @ z)

    i_obs = stat(x)
    sims = np.array([stat(rng.permutation(x)) for _ in range(perms)])
    p = (np.sum(np.abs(sims - sims.mean()) >= abs(i_obs - sims.mean())) + 1) / (perms + 1)
    return {"I": float(i_obs), "expected_I": float(-1 / (len(x) - 1)), "p_value": float(p),
            "z_sim": float((i_obs - sims.mean()) / sims.std())}


def getis_ord_gi_star(x: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Local Getis-Ord Gi* z-scores (binary weights, self included)."""
    n = len(x)
    w = w.copy()
    np.fill_diagonal(w, 1.0)
    xbar, s = x.mean(), np.sqrt((x ** 2).mean() - x.mean() ** 2)
    wsum, w2sum = w.sum(1), (w ** 2).sum(1)
    num = w @ x - xbar * wsum
    den = s * np.sqrt((n * w2sum - wsum ** 2) / (n - 1))
    return num / den


def classify_gi(z: float) -> str:
    for thr, conf in ((2.576, "99%"), (1.960, "95%"), (1.645, "90%")):
        if z >= thr:
            return f"Hot spot {conf}"
        if z <= -thr:
            return f"Cold spot {conf}"
    return "Not significant"


# =========================================================================== tables
def build_tables(df: pd.DataFrame, info: pd.DataFrame) -> dict[str, pd.DataFrame]:
    agg = {f"n_{c}": "mean" for c in CLASSES} | {"n_total": "mean", "pcu": "mean"}
    cam = df.groupby("camera_id").agg(**{f"mean_{k[2:] if k.startswith('n_') else k}": (k, v) for k, v in agg.items()},
                                      max_total=("n_total", "max"), n_images=("n_total", "size"))
    cam_hour = df.groupby(["camera_id", "hour"]).n_total.mean().unstack("hour")
    cam["peak_hour"] = cam_hour.idxmax(axis=1)
    cam["peak_hour_mean"] = cam_hour.max(axis=1)
    for name, (h0, h1) in C.PEAK_PERIODS.items():
        cam[name] = df[(df.hour >= h0) & (df.hour < h1)].groupby("camera_id").n_total.mean()
    cam = info.set_index("camera_id")[["location", "location_en", "location_detail_en", "label",
                                       "latitude", "longitude"]].join(cam, how="inner").reset_index()

    city_hour_cls = df.groupby("hour")[[f"n_{c}" for c in CLASSES]].mean()
    day_hour = df.groupby(["date", "hour"]).n_total.mean().unstack("hour")
    wk = df.groupby(["is_weekend", "hour"]).n_total.mean().unstack("is_weekend")
    cam_slot = df.groupby(["camera_id", "slot_hour"]).agg(n_total=("n_total", "mean"), pcu=("pcu", "mean")).reset_index()
    return dict(cam=cam, cam_hour=cam_hour, city_hour_cls=city_hour_cls, day_hour=day_hour, wk=wk, cam_slot=cam_slot)


def spatial_statistics(cam: pd.DataFrame) -> dict:
    rng = np.random.default_rng(0)
    dist = haversine_matrix(cam.latitude.values, cam.longitude.values)
    w = knn_weights(dist, C.KNN_NEIGHBOURS)
    out = {"weights": f"kNN k={C.KNN_NEIGHBOURS} (haversine)", "n_cameras": int(len(cam)),
           "mean_nn_distance_km": float(np.sort(dist + np.eye(len(dist)) * 1e9, axis=1)[:, 0].mean()),
           "morans_I": {}}
    for col in ["mean_total", "mean_pcu", *C.PEAK_PERIODS.keys()]:
        x = cam[col].fillna(cam[col].mean()).values
        out["morans_I"][col] = morans_i(x, w, C.N_PERMUTATIONS, rng)
    cam["gi_star_z"] = getis_ord_gi_star(cam.mean_total.values, w)
    cam["gi_star_class"] = cam.gi_star_z.apply(classify_gi)
    out["gi_star_counts"] = cam.gi_star_class.value_counts().to_dict()
    return out


# =========================================================================== figures
def fig_camera_hour(cam_hour: pd.DataFrame, cam: pd.DataFrame) -> None:
    order = cam.sort_values("mean_total", ascending=False)
    m = cam_hour.loc[order.camera_id]
    fig, ax = plt.subplots(figsize=(11, max(8, 0.2 * len(m))))
    im = ax.imshow(m.values, aspect="auto", cmap=SEQ_CMAP, interpolation="nearest")
    ax.set_yticks(range(len(m)), order.label, fontsize=6.5)
    ax.set_xticks(range(m.shape[1]), [f"{h:02d}:00" for h in m.columns], fontsize=8, rotation=45)
    ax.set_title("Average vehicles per frame - camera x hour of day (sorted busiest first)")
    ax.set_xlabel("Hour of day")
    cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.01)
    cb.set_label("Mean vehicles / frame")
    fig.savefig(C.FIG_DIR / "camera_hour_heatmap.png")
    plt.close(fig)


def fig_day_hour(day_hour: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(11, 3.8))
    im = ax.imshow(day_hour.values, aspect="auto", cmap=SEQ_CMAP)
    ax.set_yticks(range(len(day_hour)), [pd.Timestamp(d).strftime("%a %d %b") for d in day_hour.index])
    ax.set_xticks(range(day_hour.shape[1]), [f"{h:02d}" for h in day_hour.columns])
    for (i, j), v in np.ndenumerate(day_hour.values):
        if not np.isnan(v):
            ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=7,
                    color="white" if v > np.nanpercentile(day_hour.values, 60) else TEXT)
    ax.set_title("City-wide mean vehicles per camera frame - date x hour")
    ax.set_xlabel("Hour of day")
    fig.colorbar(im, ax=ax, fraction=0.02, pad=0.01).set_label("Mean vehicles / frame")
    fig.savefig(C.FIG_DIR / "day_hour_heatmap.png")
    plt.close(fig)


def fig_vehicle_mix(city_hour_cls: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(10, 4.5))
    x = city_hour_cls.index.values
    ys = [city_hour_cls[f"n_{c}"].values for c in CLASSES]
    ax.stackplot(x, *ys, colors=[CLASS_COLORS[c] for c in CLASSES], labels=CLASSES,
                 edgecolor="white", linewidth=1.5, alpha=0.95)
    cum = np.cumsum(ys, axis=0)
    for c, top, y in zip(CLASSES, cum, ys):           # direct labels at the widest point
        j = int(np.argmax(y))
        if y[j] > 0.6:
            ax.text(x[j], top[j] - y[j] / 2, c, ha="center", va="center", fontsize=9, color="white", weight="bold")
    ax.set_xticks(x, [f"{h:02d}" for h in x])
    ax.set_xlabel("Hour of day")
    ax.set_ylabel("Mean vehicles / frame")
    ax.set_title("Vehicle mix by hour of day (all cameras, all days)")
    ax.grid(axis="y")
    ax.legend(loc="upper left", frameon=False, ncol=4)
    ax.margins(x=0)
    fig.savefig(C.FIG_DIR / "vehicle_mix_by_hour.png")
    plt.close(fig)


def fig_weekday_weekend(wk: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(10, 4))
    for col, color, name in ((False, "#257de0", "Weekday"), (True, "#f47230", "Weekend")):
        if col in wk:
            ax.plot(wk.index, wk[col], color=color, lw=2, marker="o", ms=4, label=name)
            ax.text(wk.index[-1] + 0.2, wk[col].iloc[-1], name, color=TEXT, va="center", fontsize=9)
    ax.set_xticks(wk.index, [f"{h:02d}" for h in wk.index])
    ax.set_xlabel("Hour of day")
    ax.set_ylabel("Mean vehicles / frame")
    ax.set_title("Hourly traffic profile - weekday vs weekend")
    ax.grid(axis="y")
    ax.legend(frameon=False)
    fig.savefig(C.FIG_DIR / "weekday_vs_weekend.png")
    plt.close(fig)


def fig_top_cameras(cam: pd.DataFrame, n: int = 20) -> None:
    top = cam.nlargest(n, "mean_total").iloc[::-1]
    fig, ax = plt.subplots(figsize=(10, 0.35 * n + 1))
    left = np.zeros(len(top))
    for c in CLASSES:
        v = top[f"mean_{c}"].values
        ax.barh(top.label, v, left=left, color=CLASS_COLORS[c], label=c, height=0.7, edgecolor="white", linewidth=1)
        left += v
    for y, total in enumerate(left):
        ax.text(total + 0.2, y, f"{total:.1f}", va="center", fontsize=8, color=TEXT2)
    ax.set_xlabel("Mean vehicles / frame")
    ax.set_title(f"Top {n} busiest camera locations")
    ax.tick_params(axis="y", labelsize=8)
    ax.legend(frameon=False, ncol=4, loc="lower right")
    ax.grid(axis="x")
    fig.savefig(C.FIG_DIR / "top_cameras.png")
    plt.close(fig)


def _extent(cam: pd.DataFrame, pad: float = 0.02):
    return (cam.longitude.min() - pad, cam.longitude.max() + pad, cam.latitude.min() - pad, cam.latitude.max() + pad)


def fig_kde_periods(df: pd.DataFrame, cam: pd.DataFrame) -> None:
    x0, x1, y0, y1 = _extent(cam)
    gx, gy = np.mgrid[x0:x1:250j, y0:y1:250j]
    periods = list(C.PEAK_PERIODS.items())
    ncol = 2
    nrow = int(np.ceil(len(periods) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(12, 5.2 * nrow), sharex=True, sharey=True,
                             layout="constrained")
    axes = np.atleast_1d(axes).ravel()
    surfaces = []
    for name, (h0, h1) in periods:
        w = df[(df.hour >= h0) & (df.hour < h1)].groupby("camera_id").n_total.mean()
        sub = cam.set_index("camera_id").loc[w.index]
        kde = gaussian_kde(np.vstack([sub.longitude, sub.latitude]), weights=w.values, bw_method=0.18)
        # scale density by total volume so periods are comparable
        surfaces.append(kde(np.vstack([gx.ravel(), gy.ravel()])).reshape(gx.shape) * w.sum())
    vmax = max(s.max() for s in surfaces)
    for ax, (name, _), s in zip(axes, periods, surfaces):
        im = ax.imshow(s.T, origin="lower", extent=(x0, x1, y0, y1), cmap=SEQ_CMAP, vmin=0, vmax=vmax, aspect="equal")
        ax.scatter(cam.longitude, cam.latitude, s=6, c="#191919", alpha=0.6, linewidths=0)
        ax.set_title(name, fontsize=11)
    for ax in axes[len(periods):]:
        ax.set_visible(False)
    for ax in axes[-ncol:]:
        ax.set_xlabel("Longitude")
    for ax in axes[::ncol]:
        ax.set_ylabel("Latitude")
    fig.suptitle("Vehicle-weighted kernel density by time of day (dots = cameras)", x=0.01, ha="left",
                 fontweight="bold", color=TEXT)
    cb = fig.colorbar(im, ax=axes, fraction=0.03, pad=0.01, ticks=[0, vmax])
    cb.ax.set_yticklabels(["low", "high"])
    cb.set_label("Relative traffic intensity")
    fig.savefig(C.FIG_DIR / "kde_by_period.png")
    plt.close(fig)


def fig_hotspots(cam: pd.DataFrame, stats: dict) -> None:
    fig, ax = plt.subplots(figsize=(8, 7.5))
    lim = max(3.0, np.abs(cam.gi_star_z).max())
    sc = ax.scatter(cam.longitude, cam.latitude, c=cam.gi_star_z, cmap=DIV_CMAP,
                    norm=TwoSlopeNorm(0, -lim, lim), s=30 + 12 * cam.mean_total,
                    edgecolors="white", linewidths=1.2)
    for _, r in cam[cam.gi_star_class != "Not significant"].iterrows():
        ax.annotate(str(r.camera_id), (r.longitude, r.latitude), fontsize=7, color=TEXT2,
                    xytext=(4, 4), textcoords="offset points")
    mi = stats["morans_I"]["mean_total"]
    ax.set_title(f"Getis-Ord Gi* hot/cold spots of mean traffic\n"
                 f"Global Moran's I = {mi['I']:.3f} (p = {mi['p_value']:.3f}), marker size = mean vehicles")
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.set_aspect("equal")
    fig.colorbar(sc, ax=ax, fraction=0.035, pad=0.02).set_label("Gi* z-score (red = hot, blue = cold)")
    fig.savefig(C.FIG_DIR / "hotspots_gistar.png")
    plt.close(fig)


# =========================================================================== maps
def _center(cam):
    return [cam.latitude.mean(), cam.longitude.mean()]


# OSM's own tile server blocks requests without a Referer (e.g. HTML opened from disk),
# so use CartoDB / Esri tiles which work from file:// as well.
CARTO_LIGHT = "https://{s}.basemaps.cartocdn.com/light_all/{z}/{x}/{y}{r}.png"
ESRI_STREET = "https://server.arcgisonline.com/ArcGIS/rest/services/World_Street_Map/MapServer/tile/{z}/{y}/{x}"


def _base_map(cam) -> folium.Map:
    m = folium.Map(location=_center(cam), zoom_start=12, tiles=None)
    folium.TileLayer(CARTO_LIGHT, attr="&copy; OpenStreetMap contributors &copy; CARTO",
                     name="CartoDB Light", subdomains="abcd", max_zoom=20).add_to(m)
    folium.TileLayer(ESRI_STREET, attr="Tiles &copy; Esri", name="Esri Street", max_zoom=19, show=False).add_to(m)
    return m


def map_overview(cam: pd.DataFrame, cam_hour: pd.DataFrame) -> None:
    m = _base_map(cam)
    vmax = cam.mean_total.max()
    HeatMap(cam[["latitude", "longitude", "mean_total"]].assign(mean_total=lambda d: d.mean_total / vmax).values.tolist(),
            name="Traffic heatmap (mean vehicles)", radius=35, blur=25, min_opacity=0.25,
            gradient=HEAT_GRADIENT).add_to(m)

    markers = folium.FeatureGroup(name="Cameras (size = mean vehicles)")
    gi = folium.FeatureGroup(name="Gi* hot / cold spots", show=False)
    gi_color = lambda z: "#c42b2c" if z >= 1.96 else "#f08a8a" if z >= 1.645 else \
        "#1757ac" if z <= -1.96 else "#6aabf1" if z <= -1.645 else "#9c9c9c"
    for _, r in cam.iterrows():
        hourly = cam_hour.loc[r.camera_id].dropna()
        rows = "".join(f"<tr><td>{h:02d}:00</td><td style='text-align:right'>{v:.1f}</td></tr>" for h, v in hourly.items())
        popup = (f"<b>{r.camera_id} - {r.location}</b><br>{r.location_en}<br><i>{r.location_detail_en}</i><hr style='margin:4px 0'>"
                 f"Mean vehicles/frame: <b>{r.mean_total:.1f}</b> (PCU {r.mean_pcu:.1f})<br>"
                 f"car {r.mean_car:.1f} | moto {r.mean_motorcycle:.1f} | bus {r.mean_bus:.1f} | truck {r.mean_truck:.1f}<br>"
                 f"Peak hour: {int(r.peak_hour):02d}:00 ({r.peak_hour_mean:.1f})<br>Gi*: {r.gi_star_z:.2f} - {r.gi_star_class}"
                 f"<details><summary>Hourly profile</summary><table style='font-size:11px'>{rows}</table></details>")
        folium.CircleMarker([r.latitude, r.longitude], radius=4 + 14 * r.mean_total / vmax, color="white", weight=1,
                            fill=True, fill_color="#2370cd", fill_opacity=0.85,
                            popup=folium.Popup(popup, max_width=320),
                            tooltip=f"{r.camera_id}: {r.mean_total:.1f} veh/frame").add_to(markers)
        folium.CircleMarker([r.latitude, r.longitude], radius=9, color="white", weight=1, fill=True,
                            fill_color=gi_color(r.gi_star_z), fill_opacity=0.9,
                            tooltip=f"{r.camera_id}: Gi* {r.gi_star_z:.2f} ({r.gi_star_class})").add_to(gi)
    markers.add_to(m)
    gi.add_to(m)
    folium.LayerControl(collapsed=False).add_to(m)
    m.save(C.MAP_DIR / "map_overview.html")


def _heatmap_with_time(frames: list, index: list[str], cam: pd.DataFrame, path) -> None:
    m = _base_map(cam)
    HeatMapWithTime(frames, index=index, radius=35, min_opacity=0.2, max_opacity=0.85, auto_play=False,
                    gradient=HEAT_GRADIENT, use_local_extrema=False, position="bottomright").add_to(m)
    for _, r in cam.iterrows():
        folium.CircleMarker([r.latitude, r.longitude], radius=2, color="#191919", fill=True, weight=0,
                            fill_opacity=0.6, tooltip=f"{r.camera_id} {r.location_en}").add_to(m)
    folium.LayerControl(collapsed=True).add_to(m)
    m.save(path)


def map_heatmap_by_hour(cam_hour: pd.DataFrame, cam: pd.DataFrame) -> None:
    pos = cam.set_index("camera_id")[["latitude", "longitude"]]
    vmax = np.nanmax(cam_hour.values)
    frames, index = [], []
    for h in cam_hour.columns:
        s = cam_hour[h].dropna()
        frames.append([[pos.at[c, "latitude"], pos.at[c, "longitude"], float(v / vmax)] for c, v in s.items()])
        index.append(f"{h:02d}:00 (average day)")
    _heatmap_with_time(frames, index, cam, C.MAP_DIR / "map_heatmap_by_hour.html")


def map_heatmap_week(cam_slot: pd.DataFrame, cam: pd.DataFrame) -> None:
    pos = cam.set_index("camera_id")[["latitude", "longitude"]]
    vmax = cam_slot.n_total.quantile(0.99)
    frames, index = [], []
    for slot, g in cam_slot.groupby("slot_hour"):
        g = g[g.camera_id.isin(pos.index)]
        frames.append([[pos.at[c, "latitude"], pos.at[c, "longitude"], float(min(v / vmax, 1.0))]
                       for c, v in zip(g.camera_id, g.n_total)])
        index.append(slot.strftime("%a %d %b %H:00"))
    _heatmap_with_time(frames, index, cam, C.MAP_DIR / "map_heatmap_week.html")


def map_density_animated(df: pd.DataFrame) -> None:
    g = (df.groupby(["camera_id", "hour", "latitude", "longitude", "location_en"])
           .agg(vehicles=("n_total", "mean"), pcu=("pcu", "mean")).reset_index()
           .sort_values("hour"))
    g["hour_label"] = g.hour.map(lambda h: f"{h:02d}:00")
    fig = px.density_map(g, lat="latitude", lon="longitude", z="vehicles", radius=30,
                         animation_frame="hour_label", hover_name="location_en",
                         hover_data={"camera_id": True, "vehicles": ":.1f", "pcu": ":.1f",
                                     "latitude": False, "longitude": False, "hour_label": False},
                         center={"lat": g.latitude.mean(), "lon": g.longitude.mean()}, zoom=11,
                         map_style="carto-positron", range_color=(0, g.vehicles.quantile(0.98)),
                         color_continuous_scale=BLUE_RAMP,
                         title="Bangkok CCTV - average vehicles per frame by hour of day")
    fig.update_layout(height=750, margin=dict(l=0, r=0, t=50, b=0), coloraxis_colorbar_title="Vehicles")
    fig.write_html(C.MAP_DIR / "map_density_animated.html", include_plotlyjs="cdn")


# =========================================================================== in-frame heatmaps
def in_frame_heatmaps(df: pd.DataFrame, cam: pd.DataFrame, grid=(144, 176)) -> None:
    """Where do vehicles appear within each camera view? Uses the bottom-centre of each box
    (the point touching the road) accumulated over the whole week, overlaid on a median
    background frame (the median of many frames removes moving vehicles)."""
    if not C.BOXES_CSV.exists():
        print("  boxes file missing - skipping in-frame heatmaps")
        return
    boxes = pd.read_csv(C.BOXES_CSV, usecols=["camera_id", "x1", "y1", "x2", "y2"])
    boxes["cx"], boxes["cy"] = (boxes.x1 + boxes.x2) / 2, boxes.y2
    C.FRAME_HEAT_DIR.mkdir(parents=True, exist_ok=True)
    cmap = matplotlib.colormaps["inferno"]
    tiles = []
    day = df[(df.hour >= 10) & (df.hour <= 15)]
    for cid in cam.sort_values("mean_total", ascending=False).camera_id:
        b = boxes[boxes.camera_id == cid]
        paths = day[day.camera_id == cid].rel_path
        if b.empty or paths.empty:
            continue
        frames = [imread_unicode(C.IMAGE_DIR / p) for p in paths.sample(min(25, len(paths)), random_state=0)]
        frames = [f for f in frames if f is not None]
        if not frames:
            continue
        h, w = frames[0].shape[:2]
        frames = [cv2.resize(f, (w, h)) for f in frames]
        bg = np.median(np.stack(frames), axis=0).astype(np.uint8)

        hist, _, _ = np.histogram2d(b.cy.clip(0, 0.999), b.cx.clip(0, 0.999), bins=grid, range=[[0, 1], [0, 1]])
        hist = gaussian_filter(hist, sigma=2.0)
        hist = hist / (hist.max() + 1e-9)
        heat = cv2.resize(hist, (w, h), interpolation=cv2.INTER_LINEAR)
        rgba = (cmap(heat)[..., :3][..., ::-1] * 255).astype(np.uint8)   # RGB->BGR
        alpha = (np.clip(heat * 1.4, 0, 1) * 0.75)[..., None]
        over = (bg * (1 - alpha) + rgba * alpha).astype(np.uint8)
        cv2.putText(over, f"cam {cid}  n={len(b):,}", (4, h - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1, cv2.LINE_AA)
        imwrite_unicode(C.FRAME_HEAT_DIR / f"{cid}.jpg", over)
        if len(tiles) < 12:
            tiles.append(cv2.resize(over, (352, 288)))
    if tiles:
        while len(tiles) % 4:
            tiles.append(np.zeros_like(tiles[0]))
        rows = [np.hstack(tiles[i:i + 4]) for i in range(0, len(tiles), 4)]
        imwrite_unicode(C.FIG_DIR / "in_frame_heatmaps_top12.jpg", np.vstack(rows))


# =========================================================================== main
def main() -> None:
    for d in (C.FIG_DIR, C.MAP_DIR):
        d.mkdir(parents=True, exist_ok=True)

    df, info = load_data()
    t = build_tables(df, info)
    cam = t["cam"]
    stats = spatial_statistics(cam)
    stats["period"] = f"{df.timestamp.min()} -> {df.timestamp.max()} ({C.TIMEZONE_NOTE})"
    stats["images_used"] = int(len(df))
    stats["city_mean_vehicles_per_frame"] = float(df.n_total.mean())
    stats["city_peak_hour"] = int(t["cam_hour"].mean().idxmax())

    print("Writing tables ...")
    cam.sort_values("mean_total", ascending=False).to_csv(C.OUT_DIR / "camera_summary.csv", index=False, encoding="utf-8-sig")
    t["cam_hour"].round(2).to_csv(C.OUT_DIR / "camera_hourly_mean.csv", encoding="utf-8-sig")
    t["day_hour"].round(2).to_csv(C.OUT_DIR / "city_date_hour_mean.csv")
    t["cam_slot"].to_csv(C.OUT_DIR / "camera_hourly_timeseries.csv", index=False)
    (C.OUT_DIR / "spatial_stats.json").write_text(json.dumps(stats, indent=2, default=str), encoding="utf-8")

    print("Drawing figures ...")
    fig_camera_hour(t["cam_hour"], cam)
    fig_day_hour(t["day_hour"])
    fig_vehicle_mix(t["city_hour_cls"])
    fig_weekday_weekend(t["wk"])
    fig_top_cameras(cam)
    fig_kde_periods(df, cam)
    fig_hotspots(cam, stats)

    print("Building interactive maps ...")
    map_overview(cam, t["cam_hour"])
    map_heatmap_by_hour(t["cam_hour"], cam)
    map_heatmap_week(t["cam_slot"], cam)
    map_density_animated(df)

    print("Building in-frame heatmaps ...")
    in_frame_heatmaps(df, cam)

    mi = stats["morans_I"]["mean_total"]
    print("\n=== Summary ===")
    print(f"Images analysed           : {stats['images_used']:,}")
    print(f"City mean vehicles/frame  : {stats['city_mean_vehicles_per_frame']:.2f}")
    print(f"City peak hour            : {stats['city_peak_hour']:02d}:00")
    print(f"Global Moran's I          : {mi['I']:.3f} (p={mi['p_value']:.3f})")
    print(f"Gi* classes               : {stats['gi_star_counts']}")
    print("Top 5 busiest cameras:")
    for _, r in cam.nlargest(5, "mean_total").iterrows():
        print(f"  {r.camera_id:>5}  {r.mean_total:5.1f} veh/frame  peak {int(r.peak_hour):02d}:00  {r.location_en}")
    print(f"\nOutputs in {C.OUT_DIR}")


if __name__ == "__main__":
    main()
