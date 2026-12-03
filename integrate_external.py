"""
Step 3 - Integrate scraped external data with CCTV vehicle counts and analyse.

Inputs : output/detections/image_counts.csv, output/camera_summary.csv (from spatial_analysis.py),
         external/*.csv (from `python -m scrapers`)
Outputs: external/panel_camera_hour.csv        integrated camera x hour dataset
         external/camera_features.csv           integrated camera-level dataset
         output/external_analysis/*.csv, insights.json
         output/figures/ext_*.png

Analyses
  A. Rain   : does rain change traffic density / vehicle mix?  (camera x hour-of-day x day-type fixed effects)
  B. Air    : do NO2 / PM2.5 track traffic over the day?       (correlation + lag)
  C. Traffy : are busy / hotspot locations complained about more? (Spearman, Mann-Whitney)
  D. OSM    : which road / land-use features explain busy locations? (standardised OLS + random forest)
"""
from __future__ import annotations

import json
import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

import config as C
from spatial_analysis import CLASS_COLORS, CLASSES, TEXT, TEXT2  # also applies plot style

warnings.filterwarnings("ignore", category=FutureWarning)
OUT = C.EXT_ANALYSIS_DIR
INSIGHTS: dict = {}


def _save(fig, name):
    fig.savefig(C.FIG_DIR / name)
    plt.close(fig)


# =========================================================================== build integrated datasets
def build_panel() -> pd.DataFrame:
    cnt = pd.read_csv(C.COUNTS_CSV, parse_dates=["timestamp"]).drop_duplicates("rel_path", keep="last")
    cnt = cnt[cnt["valid"].astype(bool) & cnt.timestamp.dt.hour.between(*C.ANALYSIS_HOURS)]
    cnt["slot_hour"] = cnt.timestamp.dt.floor("h")
    agg = {f"n_{c}": "mean" for c in CLASSES} | {"n_total": "mean", "pcu": "mean", "brightness": "mean",
                                                   "mean_conf": "mean", "rel_path": "size"}
    panel = cnt.groupby(["camera_id", "slot_hour"]).agg(agg).rename(columns={"rel_path": "frames"}).reset_index()
    panel["hour"] = panel.slot_hour.dt.hour
    panel["date"] = panel.slot_hour.dt.normalize()
    panel["is_weekend"] = panel.slot_hour.dt.dayofweek >= 5
    panel["moto_share"] = panel.n_motorcycle / panel.n_total.replace(0, np.nan)

    if C.WEATHER_CSV.exists():
        w = pd.read_csv(C.WEATHER_CSV, parse_dates=["slot_hour"])
        panel = panel.merge(w.drop(columns=["grid_lat", "grid_lon"]), on=["camera_id", "slot_hour"], how="left")
    if C.AIR_CSV.exists():
        a = pd.read_csv(C.AIR_CSV, parse_dates=["slot_hour"]).rename(columns={"grid_lat": "aq_lat", "grid_lon": "aq_lon"})
        panel = panel.merge(a, on=["camera_id", "slot_hour"], how="left")
    if C.TRAFFY_CSV.exists():
        t = pd.read_csv(C.TRAFFY_CSV, parse_dates=["slot_hour"])
        t = t[t.near_camera]
        th = t.groupby(["nearest_camera_id", "slot_hour"]).size().rename("traffy_new_near").reset_index() \
              .rename(columns={"nearest_camera_id": "camera_id"})
        panel = panel.merge(th, on=["camera_id", "slot_hour"], how="left")
        panel["traffy_new_near"] = panel.traffy_new_near.fillna(0).astype(int)

    # quality report of the join
    q = {"rows": int(len(panel)), "cameras": int(panel.camera_id.nunique())}
    for col in ("precipitation", "nitrogen_dioxide"):
        if col in panel:
            q[f"missing_{col}"] = int(panel[col].isna().sum())
    INSIGHTS["panel_quality"] = q
    panel.to_csv(C.EXT_DIR / "panel_camera_hour.csv", index=False)
    print(f"Panel camera x hour: {q}")
    return panel


def build_camera_features() -> pd.DataFrame:
    cam = pd.read_csv(C.OUT_DIR / "camera_summary.csv")
    if C.OSM_CSV.exists():
        osm = pd.read_csv(C.OSM_CSV).drop(columns=["latitude", "longitude"])
        cam = cam.merge(osm, on="camera_id", how="left")
    if C.TRAFFY_CSV.exists():
        t = pd.read_csv(C.TRAFFY_CSV)
        t = t[t.near_camera]
        cats = [c for c in t.columns if c.startswith("cat_")]
        tc = t.groupby("nearest_camera_id").agg(traffy_total=("ticket_id", "size"),
                                                 traffy_resolved_rate=("resolved", "mean"),
                                                 **{f"traffy_{c[4:]}": (c, "sum") for c in cats})
        cam = cam.merge(tc, left_on="camera_id", right_index=True, how="left")
        fill = [c for c in cam.columns if c.startswith("traffy_") and c != "traffy_resolved_rate"]
        cam[fill] = cam[fill].fillna(0)
    cam.to_csv(C.EXT_DIR / "camera_features.csv", index=False, encoding="utf-8-sig")
    return cam


# =========================================================================== A. rain
def analyse_rain(panel: pd.DataFrame) -> None:
    if "precipitation" not in panel:
        return
    p = panel.dropna(subset=["precipitation"]).copy()
    # Fixed-effect baseline: same camera, same hour of day, same day type.
    keys = ["camera_id", "hour", "is_weekend"]
    for col in ["n_total", *[f"n_{c}" for c in CLASSES], "brightness", "mean_conf"]:
        base = p.groupby(keys)[col].transform("mean")
        p[f"{col}_resid"] = p[col] - base
        p[f"{col}_base"] = base
    order = ["none", "light", "moderate", "heavy"]
    rows = []
    for lvl in order:
        g = p[p.rain_intensity == lvl]
        if len(g) < 10:
            continue
        r = {"rain_intensity": lvl, "camera_hours": len(g)}
        for col in ["n_total", *[f"n_{c}" for c in CLASSES]]:
            r[f"{col}_pct_change"] = 100 * g[f"{col}_resid"].sum() / g[f"{col}_base"].sum()
        r["brightness_change"] = g.brightness_resid.mean()
        r["detection_conf_change"] = g.mean_conf_resid.mean()
        rows.append(r)
    eff = pd.DataFrame(rows)
    eff.to_csv(OUT / "rain_effect.csv", index=False)

    wet, dry = p[p.is_rain], p[~p.is_rain]
    t = stats.ttest_ind(wet.n_total_resid, dry.n_total_resid, equal_var=False)
    tm = stats.ttest_ind(wet.n_motorcycle_resid, dry.n_motorcycle_resid, equal_var=False)
    # dose-response: residual vs precipitation (Spearman)
    rho = stats.spearmanr(p.precipitation, p.n_total_resid)
    INSIGHTS["rain"] = {
        "share_rain_hours": float(p.is_rain.mean()),
        "total_pct_change_when_raining": float(100 * wet.n_total_resid.sum() / wet.n_total_base.sum()),
        "total_t_pvalue": float(t.pvalue),
        "motorcycle_pct_change_when_raining": float(100 * wet.n_motorcycle_resid.sum() / wet.n_motorcycle_base.sum()),
        "motorcycle_t_pvalue": float(tm.pvalue),
        "spearman_precip_vs_resid": float(rho.statistic), "spearman_p": float(rho.pvalue),
        "detection_conf_change_when_raining": float(wet.mean_conf_resid.mean()),
        "method": "residual vs mean of same camera x hour-of-day x weekday/weekend",
    }

    fig, ax = plt.subplots(figsize=(10, 4.5))
    eff = eff[eff.rain_intensity != "none"]
    x = np.arange(len(eff))
    width = 0.8 / (len(CLASSES) + 1)
    series = [("n_total", "all vehicles", "#191919")] + [(f"n_{c}", c, CLASS_COLORS[c]) for c in CLASSES]
    for i, (col, name, color) in enumerate(series):
        ax.bar(x + (i - len(series) / 2 + 0.5) * width, eff[f"{col}_pct_change"], width * 0.9,
               color=color, label=name)
    ax.axhline(0, color="#999999", lw=1)
    ax.set_xticks(x, [f"{r} rain\n(n={n:,} camera-hours)" for r, n in zip(eff.rain_intensity, eff.camera_hours)])
    ax.set_ylabel("% change vs same camera/hour baseline")
    ax.set_title("How rain changes vehicles in frame (vs. dry baseline of same camera, hour, day type)")
    ax.legend(frameon=False, ncol=5, loc="upper left")
    ax.grid(axis="y")
    _save(fig, "ext_rain_effect.png")


# =========================================================================== B. air quality
def analyse_air(panel: pd.DataFrame) -> None:
    if "nitrogen_dioxide" not in panel:
        return
    city = panel.groupby("slot_hour").agg(traffic=("n_total", "mean"), pcu=("pcu", "mean"),
                                          no2=("nitrogen_dioxide", "mean"), pm25=("pm2_5", "mean"),
                                          co=("carbon_monoxide", "mean"), rain=("precipitation", "mean")).dropna()
    city.to_csv(OUT / "city_hourly_traffic_air.csv")
    res = {}
    for pol in ["no2", "pm25", "co"]:
        r = stats.spearmanr(city.pcu, city[pol])
        lags = {}
        for lag in range(0, 4):     # pollutant responding `lag` hours after traffic
            s = city[pol].shift(-lag)
            ok = s.notna()
            lags[lag] = float(stats.spearmanr(city.pcu[ok], s[ok]).statistic)
        res[pol] = {"spearman": float(r.statistic), "p": float(r.pvalue), "by_lag_hours": lags}
    # partial out the diurnal cycle: correlate deviations from each hour-of-day mean
    dev = city.groupby(city.index.hour).transform(lambda s: s - s.mean())
    res["no2_deviation_spearman"] = float(stats.spearmanr(dev.pcu, dev.no2).statistic)
    INSIGHTS["air"] = res

    hourly = city.groupby(city.index.hour).mean()
    z = (hourly - hourly.mean()) / hourly.std()
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5), gridspec_kw={"width_ratios": [1.4, 1]})
    ax = axes[0]
    for col, name, color in (("pcu", "Traffic (PCU / frame)", "#257de0"), ("no2", "NO₂", "#f47230"),
                             ("pm25", "PM2.5", "#00b894")):
        ax.plot(z.index, z[col], color=color, lw=2, marker="o", ms=4, label=name)
    ax.set_xticks(z.index, [f"{h:02d}" for h in z.index])
    ax.set_xlabel("Hour of day")
    ax.set_ylabel("Standardised (z-score)")
    ax.set_title("Average daily cycle: traffic vs pollutants")
    ax.legend(frameon=False)
    ax.grid(axis="y")
    ax = axes[1]
    sc = ax.scatter(city.pcu, city.no2, c=city.index.hour, cmap="viridis", s=22, alpha=0.8, linewidths=0)
    ax.set_xlabel("City mean PCU / frame")
    ax.set_ylabel("NO₂ (µg/m³, CAMS model)")
    ax.set_title(f"Hourly traffic vs NO₂ (Spearman ρ = {res['no2']['spearman']:.2f})")
    fig.colorbar(sc, ax=ax).set_label("Hour")
    _save(fig, "ext_air_quality.png")


# =========================================================================== C. traffy
def analyse_traffy(cam: pd.DataFrame) -> None:
    if "traffy_total" not in cam:
        return
    t = pd.read_csv(C.TRAFFY_CSV, parse_dates=["timestamp"])
    res = {"complaints_total": int(len(t)), "complaints_near_cameras": int(t.near_camera.sum()),
           "category_counts": {c[4:]: int(t[c].sum()) for c in t.columns if c.startswith("cat_")}}
    for col in ["traffy_total", "traffy_traffic", "traffy_road", "traffy_flood", "traffy_sidewalk"]:
        r = stats.spearmanr(cam.mean_total, cam[col])
        res[f"spearman_mean_traffic_vs_{col}"] = {"rho": float(r.statistic), "p": float(r.pvalue)}
    hot = cam.gi_star_class.str.startswith("Hot")
    cold = cam.gi_star_class.str.startswith("Cold")
    if hot.sum() >= 3 and (~hot).sum() >= 3:
        mw = stats.mannwhitneyu(cam.loc[hot, "traffy_traffic"], cam.loc[~hot, "traffy_traffic"], alternative="greater")
        res["hotspot_vs_rest_traffic_complaints"] = {
            "hot_median": float(cam.loc[hot, "traffy_traffic"].median()),
            "rest_median": float(cam.loc[~hot, "traffy_traffic"].median()),
            "hot_mean": float(cam.loc[hot, "traffy_traffic"].mean()),
            "rest_mean": float(cam.loc[~hot, "traffy_traffic"].mean()),
            "cold_mean": float(cam.loc[cold, "traffy_traffic"].mean()) if cold.any() else None,
            "mannwhitney_p": float(mw.pvalue)}
    # daily rainfall vs flood complaints
    if C.WEATHER_CSV.exists():
        w = pd.read_csv(C.WEATHER_CSV, parse_dates=["slot_hour"])
        rain_day = w.groupby(w.slot_hour.dt.date).precipitation.mean() * 24
        flood_day = t[t.cat_flood].groupby(t.timestamp.dt.date).size()
        dd = pd.DataFrame({"rain_mm": rain_day, "flood_complaints": flood_day}).fillna(0)
        dd.to_csv(OUT / "daily_rain_vs_flood_complaints.csv")
        res["daily_rain_vs_flood_spearman"] = float(stats.spearmanr(dd.rain_mm, dd.flood_complaints).statistic)
    INSIGHTS["traffy"] = res

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    ax = axes[0]
    colors = np.where(hot, "#c42b2c", np.where(cold, "#1757ac", "#9c9c9c"))
    ax.scatter(cam.mean_total, cam.traffy_traffic + cam.traffy_road, c=colors, s=40, edgecolors="white", linewidths=1)
    r = res["spearman_mean_traffic_vs_traffy_traffic"]
    ax.set_xlabel("Mean vehicles / frame (CCTV + YOLO)")
    ax.set_ylabel(f"Traffic + road complaints within {C.NEAR_RADIUS_M} m")
    ax.set_title(f"Busy locations vs complaints (ρ traffic-complaints = {r['rho']:.2f}, p = {r['p']:.3f})\n"
                 "red = Gi* hot spot, blue = cold spot")
    ax.grid()
    ax = axes[1]
    cc = pd.Series(res["category_counts"]).sort_values()
    ax.barh(cc.index, cc.values, color="#2370cd", height=0.7)
    for y, v in enumerate(cc.values):
        ax.text(v + 15, y, f"{v:,}", va="center", fontsize=8, color=TEXT2)
    ax.set_title(f"Traffy Fondue complaints {C.STUDY_START} – {C.STUDY_END} (multi-label)")
    ax.set_xlabel("Complaints")
    _save(fig, "ext_traffy.png")


# =========================================================================== D. OSM drivers
def analyse_osm(cam: pd.DataFrame) -> None:
    if "road_rank" not in cam:
        return
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.inspection import permutation_importance
    from sklearn.model_selection import KFold, cross_val_score

    r = C.NEAR_RADIUS_M
    feats = ["road_rank", "lanes", "oneway", "is_intersection", "near_expressway", f"n_traffic_signal_{r}m", f"n_bus_stop_{r}m", "dist_rail_station_m",
             f"n_office_{r}m", f"n_school_{r}m", f"n_mall_{r}m", f"n_market_{r}m", f"n_hospital_{r}m"]
    feats = [f for f in feats if f in cam]
    d = cam.dropna(subset=["road_rank"]).copy()
    X = d[feats].astype(float).fillna(d[feats].astype(float).median())
    y = d.mean_total.values

    # standardised OLS (coefficients comparable across features)
    Xs = (X - X.mean()) / X.std().replace(0, 1)
    A = np.column_stack([np.ones(len(Xs)), Xs.values])
    beta, *_ = np.linalg.lstsq(A, y, rcond=None)
    resid = y - A @ beta
    dof = len(y) - A.shape[1]
    sigma2 = resid @ resid / dof
    se = np.sqrt(np.diag(sigma2 * np.linalg.pinv(A.T @ A)))
    tval = beta / se
    pval = 2 * stats.t.sf(np.abs(tval), dof)
    r2 = 1 - (resid @ resid) / ((y - y.mean()) @ (y - y.mean()))
    ols = pd.DataFrame({"feature": ["intercept", *feats], "std_coef": beta, "se": se, "t": tval, "p": pval})
    ols.to_csv(OUT / "osm_ols.csv", index=False)

    rf = RandomForestRegressor(n_estimators=500, min_samples_leaf=3, random_state=0)
    cv = cross_val_score(rf, X, y, cv=KFold(5, shuffle=True, random_state=0), scoring="r2")
    rf.fit(X, y)
    pi = permutation_importance(rf, X, y, n_repeats=30, random_state=0)
    imp = pd.DataFrame({"feature": feats, "importance": pi.importances_mean, "std": pi.importances_std}) \
        .sort_values("importance", ascending=False)
    imp.to_csv(OUT / "osm_rf_importance.csv", index=False)
    by_class = d.groupby("road_class").mean_total.agg(["mean", "size"]).sort_values("mean", ascending=False)
    by_class.to_csv(OUT / "traffic_by_road_class.csv")

    INSIGHTS["osm"] = {"ols_r2": float(r2), "ols_n": int(len(y)),
                       "significant_ols": ols[(ols.p < 0.05) & (ols.feature != "intercept")]
                       .set_index("feature").std_coef.round(3).to_dict(),
                       "rf_cv_r2_mean": float(cv.mean()), "rf_cv_r2_std": float(cv.std()),
                       "rf_top_features": imp.head(5).set_index("feature").importance.round(3).to_dict(),
                       "mean_traffic_by_road_class": by_class["mean"].round(2).to_dict()}

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    ax = axes[0]
    o = ols[ols.feature != "intercept"].sort_values("std_coef")
    ax.barh(o.feature, o.std_coef, xerr=1.96 * o.se, color=np.where(o.p < 0.05, "#2370cd", "#b6d5f8"),
            height=0.65, error_kw=dict(ecolor="#999999", lw=1))
    ax.axvline(0, color="#999999", lw=1)
    ax.set_xlabel("Standardised coefficient (veh/frame per 1 SD), 95% CI")
    ax.set_title(f"OLS: what explains busy cameras? (R² = {r2:.2f}, n = {len(y)})\ndark = p < 0.05")
    ax = axes[1]
    i2 = imp.iloc[::-1]
    ax.barh(i2.feature, i2.importance, xerr=i2["std"], color="#2370cd", height=0.65,
            error_kw=dict(ecolor="#999999", lw=1))
    ax.set_xlabel("Permutation importance (drop in R²)")
    ax.set_title(f"Random forest (5-fold CV R² = {cv.mean():.2f} ± {cv.std():.2f})")
    _save(fig, "ext_osm_drivers.png")


# =========================================================================== main
def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    C.FIG_DIR.mkdir(parents=True, exist_ok=True)
    if not (C.OUT_DIR / "camera_summary.csv").exists():
        raise SystemExit("Run spatial_analysis.py first")
    panel = build_panel()
    cam = build_camera_features()
    for name, fn, arg in (("rain", analyse_rain, panel), ("air", analyse_air, panel),
                          ("traffy", analyse_traffy, cam), ("osm", analyse_osm, cam)):
        try:
            fn(arg)
        except Exception as e:  # noqa: BLE001
            print(f"  [{name}] analysis failed: {e}")
    (OUT / "insights.json").write_text(json.dumps(INSIGHTS, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    print(json.dumps(INSIGHTS, indent=2, ensure_ascii=False, default=str))


if __name__ == "__main__":
    main()
