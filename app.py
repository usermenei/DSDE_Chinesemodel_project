"""
Streamlit dashboard: Bangkok CCTV traffic - AI vehicle detection + spatial analysis.

Run (after detect_vehicles.py has produced output/detections/*):
    streamlit run app.py
"""
from __future__ import annotations

import cv2
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import pydeck as pdk
import streamlit as st

import config as C
from image_utils import COLORS as BOX_COLORS, imread_unicode
from road_network_dashboard import main as render_road_network
from spatial_analysis import (BLUE_RAMP, CLASS_COLORS, CLASSES, classify_gi, getis_ord_gi_star,
                              haversine_matrix, knn_weights, morans_i)

st.set_page_config(page_title="Bangkok CCTV Traffic", page_icon="🚦", layout="wide")

METRICS = {
    "รถทั้งหมด (Total vehicles)": "n_total",
    "PCU (Passenger Car Unit)": "pcu",
    "รถยนต์ (Car)": "n_car",
    "มอเตอร์ไซค์ (Motorcycle)": "n_motorcycle",
    "รถบัส (Bus)": "n_bus",
    "รถบรรทุก (Truck)": "n_truck",
}


def hex_rgb(h: str) -> list[int]:
    h = h.lstrip("#")
    return [int(h[i:i + 2], 16) for i in (0, 2, 4)]


HEAT_RANGE = [hex_rgb(c) for c in BLUE_RAMP[1:]]
PLOTLY_SEQ = BLUE_RAMP


# =========================================================================== data
@st.cache_data(show_spinner="กำลังโหลดผลการตรวจจับรถ ...")
def load_counts() -> pd.DataFrame:
    df = pd.read_csv(C.COUNTS_CSV, parse_dates=["timestamp"]).drop_duplicates("rel_path", keep="last")
    df = df[df["valid"].astype(bool)]
    df = df[df.timestamp.dt.hour.between(*C.ANALYSIS_HOURS)].copy()
    info = pd.read_csv(C.CCTV_INFO)
    info["label"] = info.camera_id.astype(str) + " · " + info.location_en.str.slice(0, 50)
    df["date"] = df.timestamp.dt.normalize()
    df["hour"] = df.timestamp.dt.hour
    df["is_weekend"] = df.timestamp.dt.dayofweek >= 5
    df["slot_hour"] = df.timestamp.dt.floor("h")
    return df.merge(info[["camera_id", "latitude", "longitude", "location", "location_en",
                          "location_detail_en", "label"]], on="camera_id")


@st.cache_data(show_spinner="กำลังโหลด bounding boxes ...")
def load_boxes() -> pd.DataFrame:
    if not C.BOXES_CSV.exists():
        return pd.DataFrame(columns=["camera_id", "timestamp", "cls", "conf", "x1", "y1", "x2", "y2"])
    return pd.read_csv(C.BOXES_CSV, parse_dates=["timestamp"])


@st.cache_data
def camera_stats(f: pd.DataFrame, metric: str) -> pd.DataFrame:
    g = f.groupby(["camera_id", "label", "location", "location_en", "location_detail_en", "latitude", "longitude"])
    cam = g.agg(value=(metric, "mean"), total=("n_total", "mean"), pcu=("pcu", "mean"),
                car=("n_car", "mean"), motorcycle=("n_motorcycle", "mean"), bus=("n_bus", "mean"),
                truck=("n_truck", "mean"), frames=("n_total", "size")).reset_index()
    hourly = f.groupby(["camera_id", "hour"])[metric].mean().unstack()
    cam["peak_hour"] = cam.camera_id.map(hourly.idxmax(axis=1))
    return cam


@st.cache_data(show_spinner="คำนวณ Moran's I / Gi* ...")
def spatial_stats(cam: pd.DataFrame, k: int, perms: int):
    dist = haversine_matrix(cam.latitude.values, cam.longitude.values)
    w = knn_weights(dist, k)
    x = cam.value.values
    mi = morans_i(x, w, perms, np.random.default_rng(0))
    out = cam.copy()
    out["gi_z"] = getis_ord_gi_star(x, w)
    out["gi_class"] = out.gi_z.apply(classify_gi)
    return out, mi


# =========================================================================== helpers
def draw_frame(rel_path: str, boxes: pd.DataFrame) -> np.ndarray | None:
    img = imread_unicode(C.IMAGE_DIR / rel_path)
    if img is None:
        return None
    img = cv2.resize(img, (img.shape[1] * 2, img.shape[0] * 2))
    h, w = img.shape[:2]
    for r in boxes.itertuples():
        p1, p2 = (int(r.x1 * w), int(r.y1 * h)), (int(r.x2 * w), int(r.y2 * h))
        cv2.rectangle(img, p1, p2, BOX_COLORS[r.cls], 2)
        cv2.putText(img, f"{r.cls} {r.conf:.2f}", (p1[0], max(p1[1] - 4, 12)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, BOX_COLORS[r.cls], 1, cv2.LINE_AA)
    return img


def gi_color(z: float) -> list[int]:
    if z >= 2.576: return [196, 43, 44, 230]
    if z >= 1.96: return [228, 90, 90, 220]
    if z >= 1.645: return [240, 138, 138, 210]
    if z <= -2.576: return [23, 87, 172, 230]
    if z <= -1.96: return [51, 140, 237, 220]
    if z <= -1.645: return [106, 171, 241, 210]
    return [170, 170, 170, 150]


def deck(layers, cam, height=620):
    view = pdk.ViewState(latitude=cam.latitude.mean(), longitude=cam.longitude.mean(), zoom=11.3, pitch=0)
    return pdk.Deck(layers=layers, initial_view_state=view, map_provider="carto", map_style="light",
                    tooltip={"html": "{tip}", "style": {"fontSize": "12px"}}, height=height)


# =========================================================================== sidebar
if not C.COUNTS_CSV.exists():
    st.error(f"ไม่พบ {C.COUNTS_CSV} — รัน `python detect_vehicles.py` ก่อน")
    st.stop()

df = load_counts()

st.sidebar.title("🚦 ตัวกรอง")
metric_label = st.sidebar.selectbox("ตัวชี้วัด", list(METRICS))
metric = METRICS[metric_label]

all_dates = sorted(df.date.unique())
date_lbl = {d: pd.Timestamp(d).strftime("%a %d %b") for d in all_dates}
dates = st.sidebar.multiselect("วันที่", all_dates, default=all_dates, format_func=lambda d: date_lbl[d])
day_type = st.sidebar.radio("ประเภทวัน", ["ทั้งหมด", "วันธรรมดา", "เสาร์-อาทิตย์"], horizontal=True)
hours = st.sidebar.slider("ช่วงเวลา (ชั่วโมง)", C.ANALYSIS_HOURS[0], C.ANALYSIS_HOURS[1], C.ANALYSIS_HOURS,
                          format="%02d:00")

f = df[df.date.isin(dates) & df.hour.between(*hours)]
if day_type == "วันธรรมดา":
    f = f[~f.is_weekend]
elif day_type == "เสาร์-อาทิตย์":
    f = f[f.is_weekend]
if f.empty:
    st.warning("ไม่มีข้อมูลตามตัวกรองที่เลือก")
    st.stop()

st.sidebar.caption(f"{len(f):,} ภาพ จาก {f.camera_id.nunique()} กล้อง\n\n"
                   "ค่า = จำนวนรถที่เห็นในเฟรม ณ เวลานั้น (ความหนาแน่น ไม่ใช่ flow)")

cam = camera_stats(f, metric)
road_vehicle_averages = f.groupby("camera_id")["n_total"].mean()

# =========================================================================== header + KPIs
st.title("Bangkok CCTV Traffic — AI Vehicle Detection & Spatial Analysis")
st.caption(f"YOLO11 · {df.camera_id.nunique()} กล้อง · {df.timestamp.min():%d %b %Y} – {df.timestamp.max():%d %b %Y} · "
           f"ภาพทุก ~10 นาที")

city_hour = f.groupby("hour")[metric].mean()
busiest = cam.loc[cam.value.idxmax()]
k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("ภาพที่วิเคราะห์", f"{len(f):,}")
k2.metric(f"เฉลี่ย / เฟรม", f"{f[metric].mean():.2f}")
k3.metric("ชั่วโมงที่หนาแน่นสุด", f"{city_hour.idxmax():02d}:00", f"{city_hour.max():.1f} / เฟรม", delta_color="off")
k4.metric("กล้องที่หนาแน่นสุด", f"#{busiest.camera_id}", f"{busiest.value:.1f} / เฟรม", delta_color="off")
mix = f[[f"n_{c}" for c in CLASSES]].sum()
k5.metric("สัดส่วนมอเตอร์ไซค์", f"{mix['n_motorcycle'] / mix.sum():.0%}")

tab_map, tab_time, tab_hot, tab_cam, tab_pt, tab_scene, tab_ext, tab_osm, tab_data = st.tabs(
    ["🗺️ Heatmap แผนที่", "⏱️ รูปแบบตามเวลา", "🔥 Hotspot (Gi*)", "📷 ดูรายกล้อง + AI detection",
     "🚕 รถสาธารณะ", "🚸 ทางม้าลาย & คนข้าม", "🌧️ ข้อมูลภายนอก", "🛣️ Road Network & POI", "📄 ข้อมูล"])

# =========================================================================== map tab
with tab_map:
    c1, c2, c3 = st.columns([3, 1, 1])
    hour_opts = ["ทุกชั่วโมงที่เลือก"] + [f"{h:02d}:00" for h in range(hours[0], hours[1] + 1)]
    hsel = c1.select_slider("ชั่วโมง (เลื่อนเพื่อดูการเปลี่ยนแปลงตามเวลา)", hour_opts, value=hour_opts[0])
    radius = c2.slider("รัศมี heatmap (px)", 20, 150, 70)
    style3d = c3.toggle("แท่ง 3 มิติ", value=False)

    if hsel == hour_opts[0]:
        mcam = cam
    else:
        mcam = camera_stats(f[f.hour == int(hsel[:2])], metric)
    vmax = float(cam.value.quantile(0.98)) or 1.0    # fixed scale across hours so frames are comparable
    mcam = mcam.assign(
        w=lambda d: (d.value / vmax).clip(0, 1),
        r=lambda d: 60 + 340 * (d.value / vmax).clip(0, 1.2),
        tip=lambda d: "<b>" + d.label + "</b><br>" + d.location + "<br>" + metric_label + ": <b>"
        + d.value.round(1).astype(str) + "</b> / เฟรม<br>car " + d.car.round(1).astype(str)
        + " · moto " + d.motorcycle.round(1).astype(str) + " · bus " + d.bus.round(1).astype(str)
        + " · truck " + d.truck.round(1).astype(str),
    )
    layers = [pdk.Layer("HeatmapLayer", mcam, get_position=["longitude", "latitude"], get_weight="w",
                        radius_pixels=radius, intensity=1.2, threshold=0.03, color_range=HEAT_RANGE,
                        aggregation="SUM")]
    if style3d:
        layers.append(pdk.Layer("ColumnLayer", mcam, get_position=["longitude", "latitude"],
                                get_elevation="value", elevation_scale=150, radius=180,
                                get_fill_color=[35, 112, 205, 200], pickable=True, auto_highlight=True))
    else:
        layers.append(pdk.Layer("ScatterplotLayer", mcam, get_position=["longitude", "latitude"],
                                get_radius="r", get_fill_color=[14, 61, 126, 170], get_line_color=[255, 255, 255],
                                line_width_min_pixels=1, stroked=True, pickable=True, auto_highlight=True))
    d = deck(layers, mcam)
    if style3d:
        d.initial_view_state.pitch = 45
    st.pydeck_chart(d, width="stretch")

    with st.expander("▶️ Animation: heatmap ตามชั่วโมง (กด play)", expanded=False):
        g = (f.groupby(["camera_id", "hour", "latitude", "longitude", "location_en"])[metric].mean()
               .reset_index(name="value").sort_values("hour"))
        g["เวลา"] = g.hour.map(lambda h: f"{h:02d}:00")
        fig = px.density_map(g, lat="latitude", lon="longitude", z="value", radius=30, animation_frame="เวลา",
                             hover_name="location_en", center={"lat": g.latitude.mean(), "lon": g.longitude.mean()},
                             zoom=10.8, map_style="carto-positron", color_continuous_scale=PLOTLY_SEQ,
                             range_color=(0, g.value.quantile(0.98)))
        fig.update_layout(height=650, margin=dict(l=0, r=0, t=10, b=0), coloraxis_colorbar_title="/ เฟรม")
        st.plotly_chart(fig, width="stretch")

    st.subheader("Top 15 จุดที่รถหนาแน่นที่สุด")
    top = cam.nlargest(15, "value").iloc[::-1]
    fig = go.Figure()
    for c in CLASSES:
        fig.add_bar(y=top.label, x=top[c], name=c, orientation="h", marker_color=CLASS_COLORS[c],
                    marker_line_color="white", marker_line_width=1)
    fig.update_layout(barmode="stack", height=480, margin=dict(l=0, r=10, t=10, b=0),
                      xaxis_title="เฉลี่ยรถ / เฟรม", legend=dict(orientation="h", y=1.05))
    st.plotly_chart(fig, width="stretch")

# =========================================================================== time tab
with tab_time:
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("สัดส่วนประเภทรถตามชั่วโมง")
        mixh = f.groupby("hour")[[f"n_{c}" for c in CLASSES]].mean().reset_index()
        fig = go.Figure()
        for c in CLASSES:
            fig.add_scatter(x=mixh.hour, y=mixh[f"n_{c}"], name=c, stackgroup="one", mode="lines",
                            line=dict(width=1.5, color="white"), fillcolor=CLASS_COLORS[c])
        fig.update_layout(height=380, margin=dict(l=0, r=0, t=10, b=0), hovermode="x unified",
                          xaxis=dict(title="ชั่วโมง", dtick=1), yaxis_title="เฉลี่ยรถ / เฟรม",
                          legend=dict(orientation="h", y=1.08))
        st.plotly_chart(fig, width="stretch")
    with c2:
        st.subheader("วันธรรมดา vs เสาร์-อาทิตย์")
        wk = f.groupby(["is_weekend", "hour"])[metric].mean().reset_index()
        wk["ประเภทวัน"] = wk.is_weekend.map({False: "วันธรรมดา", True: "เสาร์-อาทิตย์"})
        fig = px.line(wk, x="hour", y=metric, color="ประเภทวัน", markers=True,
                      color_discrete_map={"วันธรรมดา": "#257de0", "เสาร์-อาทิตย์": "#f47230"})
        fig.update_traces(line_width=2)
        fig.update_layout(height=380, margin=dict(l=0, r=0, t=10, b=0), hovermode="x unified",
                          xaxis=dict(title="ชั่วโมง", dtick=1), yaxis_title=f"{metric_label} / เฟรม",
                          legend=dict(orientation="h", y=1.08, title=None))
        st.plotly_chart(fig, width="stretch")

    st.subheader("วัน × ชั่วโมง (เฉลี่ยทุกกล้อง)")
    dh = f.groupby(["date", "hour"])[metric].mean().unstack()
    fig = px.imshow(dh.values, x=[f"{h:02d}" for h in dh.columns], y=[date_lbl[d] for d in dh.index],
                    color_continuous_scale=PLOTLY_SEQ, aspect="auto", text_auto=".1f",
                    labels=dict(x="ชั่วโมง", y="", color="/ เฟรม"))
    fig.update_layout(height=60 + 42 * len(dh), margin=dict(l=0, r=0, t=10, b=0))
    st.plotly_chart(fig, width="stretch")

    st.subheader("กล้อง × ชั่วโมง")
    n_show = st.slider("จำนวนกล้อง (เรียงจากหนาแน่นสุด)", 10, len(cam), min(30, len(cam)), step=5)
    order = cam.nlargest(n_show, "value")
    ch = f[f.camera_id.isin(order.camera_id)].groupby(["camera_id", "hour"])[metric].mean().unstack()
    ch = ch.loc[order.camera_id]
    fig = px.imshow(ch.values, x=[f"{h:02d}" for h in ch.columns], y=order.label.tolist(),
                    color_continuous_scale=PLOTLY_SEQ, aspect="auto",
                    labels=dict(x="ชั่วโมง", y="", color="/ เฟรม"))
    fig.update_layout(height=120 + 20 * n_show, margin=dict(l=0, r=0, t=10, b=0))
    fig.update_yaxes(tickfont_size=10)
    st.plotly_chart(fig, width="stretch")

# =========================================================================== hotspot tab
with tab_hot:
    c1, c2 = st.columns([1, 3])
    with c1:
        k = st.slider("k nearest neighbours", 3, 12, C.KNN_NEIGHBOURS)
        perms = st.select_slider("Permutations", [99, 499, 999], value=499)
        hot, mi = spatial_stats(cam, k, perms)
        st.metric("Global Moran's I", f"{mi['I']:.3f}", f"p = {mi['p_value']:.3f}", delta_color="off")
        st.caption("I > 0 และ p < 0.05 → ปริมาณรถกระจุกตัวเชิงพื้นที่ (จุดหนาแน่นอยู่ใกล้กัน)\n\n"
                   "Gi* z > 1.96 = Hot spot 95%, z < −1.96 = Cold spot 95%")
        counts = hot.gi_class.value_counts().rename("กล้อง")
        st.dataframe(counts, width="stretch")
    with c2:
        hot = hot.assign(color=hot.gi_z.apply(gi_color), r=150 + 25 * hot.value,
                         tip="<b>" + hot.label + "</b><br>Gi* z = " + hot.gi_z.round(2).astype(str)
                         + " (" + hot.gi_class + ")<br>" + metric_label + ": " + hot.value.round(1).astype(str))
        layer = pdk.Layer("ScatterplotLayer", hot, get_position=["longitude", "latitude"], get_radius="r",
                          get_fill_color="color", get_line_color=[255, 255, 255], line_width_min_pixels=1,
                          stroked=True, pickable=True, auto_highlight=True)
        st.pydeck_chart(deck([layer], hot, 560), width="stretch")
        st.caption("🔴 Hot spot · 🔵 Cold spot · ⚪ ไม่มีนัยสำคัญ (ขนาดวง = ค่าเฉลี่ยรถ)")
    sig = hot[hot.gi_class != "Not significant"].sort_values("gi_z", ascending=False)
    st.dataframe(sig[["camera_id", "location", "location_en", "value", "gi_z", "gi_class"]]
                 .rename(columns={"value": metric_label}).round(2), width="stretch", hide_index=True)

# =========================================================================== camera tab
with tab_cam:
    opts = cam.sort_values("value", ascending=False)
    cid = st.selectbox("เลือกกล้อง", opts.camera_id, format_func=lambda c: opts.set_index("camera_id").at[c, "label"])
    row = cam.set_index("camera_id").loc[cid]
    cf = f[f.camera_id == cid].sort_values("timestamp")

    st.markdown(f"**{row.location}** — {row.location_en}  \n_{row.location_detail_en}_  \n"
                f"📍 {row.latitude:.5f}, {row.longitude:.5f}")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric(f"เฉลี่ย / เฟรม", f"{row.value:.1f}")
    m2.metric("สูงสุด / เฟรม", f"{cf[metric].max():.0f}")
    m3.metric("ชั่วโมงที่หนาแน่นสุด", f"{int(row.peak_hour):02d}:00")
    m4.metric("อันดับ", f"{int((cam.value > row.value).sum()) + 1} / {len(cam)}")

    left, right = st.columns([3, 2])
    with left:
        ts = cf.set_index("timestamp")[[metric]].rename(columns={metric: "ต่อเฟรม"})
        ts["เฉลี่ยเคลื่อนที่ 1 ชม."] = ts["ต่อเฟรม"].rolling("1h").mean()
        fig = px.line(ts.reset_index(), x="timestamp", y=["ต่อเฟรม", "เฉลี่ยเคลื่อนที่ 1 ชม."],
                      color_discrete_sequence=["#b6d5f8", "#1757ac"])
        fig.update_layout(height=330, margin=dict(l=0, r=0, t=10, b=0), xaxis_title=None,
                          yaxis_title=metric_label, legend=dict(orientation="h", y=1.1, title=None),
                          hovermode="x unified")
        st.plotly_chart(fig, width="stretch")

        prof = cf.groupby("hour")[[f"n_{c}" for c in CLASSES]].mean().reset_index()
        fig = go.Figure()
        for c in CLASSES:
            fig.add_bar(x=prof.hour, y=prof[f"n_{c}"], name=c, marker_color=CLASS_COLORS[c],
                        marker_line_color="white", marker_line_width=1)
        fig.update_layout(barmode="stack", height=300, margin=dict(l=0, r=0, t=10, b=0),
                          xaxis=dict(title="ชั่วโมง", dtick=1), yaxis_title="เฉลี่ยรถ / เฟรม",
                          legend=dict(orientation="h", y=1.12))
        st.plotly_chart(fig, width="stretch")

    with right:
        st.markdown("**ผล AI detection บนภาพจริง**")
        stamps = cf.timestamp.tolist()
        default = cf.loc[cf[metric].idxmax(), "timestamp"]
        tsel = st.select_slider("เลือกเวลา", stamps, value=default, format_func=lambda t: t.strftime("%a %d %b %H:%M"))
        fr = cf[cf.timestamp == tsel].iloc[0]
        boxes = load_boxes()
        b = boxes[(boxes.camera_id == cid) & (boxes.timestamp == tsel)]
        img = draw_frame(fr.rel_path, b)
        if img is not None:
            st.image(img, channels="BGR", width="stretch",
                     caption=f"car {fr.n_car} · motorcycle {fr.n_motorcycle} · bus {fr.n_bus} · "
                             f"truck {fr.n_truck} · รวม {fr.n_total}")
        heat_path = C.FRAME_HEAT_DIR / f"{cid}.jpg"
        if heat_path.exists():
            st.markdown("**Heatmap ตำแหน่งรถในมุมกล้อง (ทั้งสัปดาห์)**")
            st.image(imread_unicode(heat_path), channels="BGR", width="stretch")

# =========================================================================== data tab
with tab_data:
    st.subheader("สรุปรายกล้อง (ตามตัวกรอง)")
    show = cam.drop(columns=["label"]).rename(columns={"value": metric_label}).sort_values(metric_label, ascending=False)
    st.dataframe(show.round(2), width="stretch", hide_index=True)
    c1, c2 = st.columns(2)
    c1.download_button("⬇️ ดาวน์โหลดสรุปรายกล้อง (CSV)", show.to_csv(index=False).encode("utf-8-sig"),
                       "camera_summary_filtered.csv", "text/csv")
    hourly = f.groupby(["camera_id", "slot_hour"])[["n_total", "pcu"] + [f"n_{c}" for c in CLASSES]].mean().round(2)
    c2.download_button("⬇️ ดาวน์โหลดอนุกรมเวลารายชั่วโมง (CSV)", hourly.to_csv().encode("utf-8-sig"),
                       "camera_hourly_filtered.csv", "text/csv")
    st.caption("หมายเหตุ: หลัง ~19:00 ภาพมืดทำให้ AI ตรวจจับได้น้อยลง · มุมกล้องแต่ละตัวต่างกัน การเทียบข้ามกล้องเป็นเชิงสัมพัทธ์ · "
               "ภาพขาว/ไม่มีสัญญาณถูกตัดออกแล้ว")

# =========================================================================== external data tab
@st.cache_data
def load_external():
    import json
    out = {}
    p = C.EXT_DIR / "panel_camera_hour.csv"
    out["panel"] = pd.read_csv(p, parse_dates=["slot_hour", "date"]) if p.exists() else None
    p = C.EXT_DIR / "camera_features.csv"
    out["cam"] = pd.read_csv(p) if p.exists() else None
    out["traffy"] = pd.read_csv(C.TRAFFY_CSV, parse_dates=["timestamp"]) if C.TRAFFY_CSV.exists() else None
    p = C.EXT_ANALYSIS_DIR / "insights.json"
    out["ins"] = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
    for name in ("rain_effect", "osm_rf_importance", "osm_ols", "traffic_by_road_class"):
        p = C.EXT_ANALYSIS_DIR / f"{name}.csv"
        out[name] = pd.read_csv(p) if p.exists() else None
    return out


with tab_ext:
    ext = load_external()
    if ext["panel"] is None:
        st.info("ยังไม่มีข้อมูลภายนอก — รัน `python -m scrapers` แล้ว `python integrate_external.py`")
    else:
        ins = ext["ins"]
        pnl = ext["panel"]
        pnl = pnl[pnl.date.isin(pd.to_datetime(dates)) & pnl.hour.between(*hours)]
        if day_type == "วันธรรมดา":
            pnl = pnl[~pnl.is_weekend]
        elif day_type == "เสาร์-อาทิตย์":
            pnl = pnl[pnl.is_weekend]
        st.caption("แหล่งข้อมูล: Open-Meteo Historical Weather (ERA5) · Open-Meteo Air Quality (CAMS) · "
                   "Traffy Fondue API · OpenStreetMap Overpass API")
        sec = st.radio("หัวข้อ", ["🌧️ ฝน", "🏭 คุณภาพอากาศ", "📣 Traffy Fondue", "🛣️ ถนน & POI (OSM)"],
                       horizontal=True, label_visibility="collapsed")

        if sec == "🌧️ ฝน":
            r = ins.get("rain", {})
            a, b, c = st.columns(3)
            a.metric("สัดส่วนชั่วโมงที่ฝนตก", f"{r.get('share_rain_hours', 0):.0%}")
            b.metric("รถเปลี่ยนไปเมื่อฝนตก", f"{r.get('total_pct_change_when_raining', 0):+.1f}%",
                     f"p = {r.get('total_t_pvalue', 1):.2f}", delta_color="off")
            c.metric("มอเตอร์ไซค์เปลี่ยนไปเมื่อฝนตก", f"{r.get('motorcycle_pct_change_when_raining', 0):+.1f}%",
                     f"p = {r.get('motorcycle_t_pvalue', 1):.2f}", delta_color="off")
            st.caption("เทียบกับค่าเฉลี่ยของกล้องเดียวกัน ชั่วโมงเดียวกัน ประเภทวันเดียวกัน (fixed-effect baseline)")
            city = pnl.groupby("slot_hour").agg(traffic=(metric, "mean"), rain=("precipitation", "mean")).reset_index()
            from plotly.subplots import make_subplots
            fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.65, 0.35], vertical_spacing=0.05)
            fig.add_scatter(x=city.slot_hour, y=city.traffic, mode="lines+markers", marker_size=3,
                            line=dict(color="#257de0", width=2), name=metric_label, row=1, col=1)
            fig.add_bar(x=city.slot_hour, y=city.rain, marker_color="#00b894", name="ฝน (mm/ชม.)", row=2, col=1)
            fig.update_yaxes(title_text="/ เฟรม", row=1, col=1)
            fig.update_yaxes(title_text="mm", row=2, col=1)
            fig.update_layout(height=460, margin=dict(l=0, r=0, t=10, b=0), hovermode="x unified",
                              legend=dict(orientation="h", y=1.08))
            st.plotly_chart(fig, width="stretch")
            re_ = ext["rain_effect"]
            if re_ is not None:
                long = re_.melt(id_vars=["rain_intensity", "camera_hours"],
                                value_vars=["n_total_pct_change"] + [f"n_{c}_pct_change" for c in CLASSES],
                                var_name="ประเภท", value_name="% เปลี่ยนแปลง")
                long["ประเภท"] = long["ประเภท"].str.replace("_pct_change", "").str.replace("n_", "")
                fig = px.bar(long[long.rain_intensity != "none"], x="rain_intensity", y="% เปลี่ยนแปลง",
                             color="ประเภท", barmode="group",
                             color_discrete_map={"total": "#191919", **CLASS_COLORS},
                             hover_data=["camera_hours"])
                fig.update_layout(height=360, margin=dict(l=0, r=0, t=10, b=0), xaxis_title="ระดับฝน")
                st.plotly_chart(fig, width="stretch")

        elif sec == "🏭 คุณภาพอากาศ":
            a = ins.get("air", {})
            c1, c2, c3 = st.columns(3)
            c1.metric("ρ(PCU, NO₂) เวลาเดียวกัน", f"{a.get('no2', {}).get('spearman', 0):.2f}")
            c2.metric("ρ(PCU, NO₂) หลัง 3 ชม.", f"{a.get('no2', {}).get('by_lag_hours', {}).get('3', 0):.2f}")
            c3.metric("ρ หลังตัดวงจรรายวัน", f"{a.get('no2_deviation_spearman', 0):.2f}")
            pol = st.selectbox("มลพิษ", {"nitrogen_dioxide": "NO₂", "pm2_5": "PM2.5", "carbon_monoxide": "CO"}.keys(),
                               format_func={"nitrogen_dioxide": "NO₂", "pm2_5": "PM2.5", "carbon_monoxide": "CO"}.get)
            hh = pnl.groupby("hour").agg(traffic=(metric, "mean"), pol=(pol, "mean"))
            z = ((hh - hh.mean()) / hh.std()).reset_index().melt(id_vars="hour", var_name="series", value_name="z")
            z["series"] = z.series.map({"traffic": metric_label, "pol": pol})
            fig = px.line(z, x="hour", y="z", color="series", markers=True,
                          color_discrete_sequence=["#257de0", "#f47230"])
            fig.update_layout(height=360, margin=dict(l=0, r=0, t=10, b=0), yaxis_title="z-score (ปรับสเกลให้เทียบกันได้)",
                              xaxis=dict(dtick=1, title="ชั่วโมง"), legend=dict(orientation="h", y=1.1, title=None))
            st.plotly_chart(fig, width="stretch")
            st.caption("ค่ามลพิษมาจากแบบจำลอง CAMS (ความละเอียดหยาบ ~10–40 กม.) ไม่ใช่สถานีวัดจริง · "
                       "NO₂ มักสูงตอนกลางคืนเพราะชั้นบรรยากาศผสมต่ำ จึงมีความสัมพันธ์แบบหน่วงเวลา")

        elif sec == "📣 Traffy Fondue":
            t = ext["traffy"]
            t = t[t.timestamp.dt.normalize().isin(pd.to_datetime(dates))]
            cats = [c[4:] for c in t.columns if c.startswith("cat_")]
            pick = st.multiselect("ประเภทเรื่องร้องเรียน", cats, default=["traffic", "road", "flood"])
            near_only = st.toggle(f"เฉพาะที่อยู่ในรัศมี {C.NEAR_RADIUS_M} ม. จากกล้อง", value=False)
            tt = t[t[[f"cat_{c}" for c in pick]].any(axis=1)] if pick else t.iloc[0:0]
            if near_only:
                tt = tt[tt.near_camera]
            tt = tt.assign(tip="<b>" + tt.categories + "</b><br>" + tt.timestamp.dt.strftime("%d %b %H:%M") + " · "
                           + tt.state + "<br>" + tt.description.str.slice(0, 120))
            camx = cam.assign(tip="<b>" + cam.label + "</b><br>" + metric_label + ": " + cam.value.round(1).astype(str))
            layers = [
                pdk.Layer("HeatmapLayer", tt, get_position=["longitude", "latitude"], radius_pixels=40,
                          color_range=[[255, 237, 213], [253, 190, 133], [253, 141, 60], [230, 85, 13], [166, 54, 3]],
                          opacity=0.6),
                pdk.Layer("ScatterplotLayer", tt, get_position=["longitude", "latitude"], get_radius=40,
                          get_fill_color=[244, 114, 48, 160], pickable=True),
                pdk.Layer("ScatterplotLayer", camx, get_position=["longitude", "latitude"],
                          get_radius="60 + value * 20", get_fill_color=[14, 61, 126, 200],
                          get_line_color=[255, 255, 255], stroked=True, line_width_min_pixels=1, pickable=True),
            ]
            st.pydeck_chart(deck(layers, cam, 560), width="stretch")
            st.caption(f"🟠 เรื่องร้องเรียน ({len(tt):,} เรื่อง) · 🔵 กล้อง CCTV (ขนาด = ปริมาณรถ)")
            cf_ = ext["cam"]
            if cf_ is not None and "traffy_traffic" in cf_:
                c1, c2 = st.columns(2)
                fig = px.scatter(cf_, x="mean_total", y="traffy_traffic", color="gi_star_class", hover_name="location_en",
                                 color_discrete_map={"Not significant": "#9c9c9c", "Hot spot 99%": "#c42b2c",
                                                     "Hot spot 95%": "#e45a5a", "Hot spot 90%": "#f08a8a",
                                                     "Cold spot 99%": "#1757ac", "Cold spot 95%": "#338ced",
                                                     "Cold spot 90%": "#6aabf1"})
                fig.update_traces(marker=dict(size=10, line=dict(color="white", width=1)))
                fig.update_layout(height=380, margin=dict(l=0, r=0, t=30, b=0), title="ปริมาณรถ vs เรื่องร้องเรียนจราจรรอบกล้อง",
                                  xaxis_title="เฉลี่ยรถ / เฟรม", yaxis_title=f"เรื่องจราจรใน {C.NEAR_RADIUS_M} ม.",
                                  legend_title=None)
                c1.plotly_chart(fig, width="stretch")
                daily = t.groupby(t.timestamp.dt.date)[[f"cat_{c}" for c in pick]].sum()
                daily.columns = [c[4:] for c in daily.columns]
                fig = px.bar(daily, barmode="stack", color_discrete_sequence=["#257de0", "#f47230", "#00b894",
                                                                              "#f2a600", "#ee7fac", "#008a17",
                                                                              "#6a4ce2", "#ec4647"])
                fig.update_layout(height=380, margin=dict(l=0, r=0, t=30, b=0), title="เรื่องร้องเรียนรายวัน",
                                  xaxis_title=None, yaxis_title="เรื่อง", legend_title=None)
                c2.plotly_chart(fig, width="stretch")

        else:
            cf_ = ext["cam"]
            if cf_ is None or "road_rank" not in cf_:
                st.info("ยังไม่มีข้อมูล OSM — รัน `python -m scrapers --only osm`")
            else:
                o = ins.get("osm", {})
                c1, c2, c3 = st.columns(3)
                c1.metric("OLS R²", f"{o.get('ols_r2', 0):.2f}")
                c2.metric("Random forest CV R²", f"{o.get('rf_cv_r2_mean', 0):.2f}")
                c3.metric("กล้องที่มีข้อมูลถนน", f"{o.get('ols_n', 0)}")
                c1, c2 = st.columns(2)
                imp = ext["osm_rf_importance"]
                if imp is not None:
                    fig = px.bar(imp.iloc[::-1], x="importance", y="feature", orientation="h", error_x="std",
                                 color_discrete_sequence=["#2370cd"])
                    fig.update_layout(height=400, margin=dict(l=0, r=0, t=30, b=0), title="ปัจจัยที่อธิบายปริมาณรถ (RF importance)",
                                      yaxis_title=None)
                    c1.plotly_chart(fig, width="stretch")
                rc = ext["traffic_by_road_class"]
                if rc is not None:
                    fig = px.bar(rc, x="road_class", y="mean", text="size", color_discrete_sequence=["#2370cd"])
                    fig.update_traces(texttemplate="n=%{text}", textposition="outside")
                    fig.update_layout(height=400, margin=dict(l=0, r=0, t=30, b=0), title="ปริมาณรถเฉลี่ยตามประเภทถนน (OSM)",
                                      xaxis_title=None, yaxis_title="เฉลี่ยรถ / เฟรม")
                    c2.plotly_chart(fig, width="stretch")
                st.dataframe(cf_[["camera_id", "location_en", "mean_total", "road_name", "road_class", "lanes",
                                  *[c for c in cf_.columns if c.startswith("n_") and c.endswith("m")],
                                  "dist_rail_station_m"]].round(1), hide_index=True, width="stretch")

# =========================================================================== public transport tab
@st.cache_data
def load_pt():
    import json
    p = C.DET_DIR / "public_transport_counts.csv"
    if not p.exists():
        return None, {}
    pt = pd.read_csv(p, parse_dates=["timestamp"])
    sp = C.OUT_DIR / "public_transport" / "summary.json"
    return pt, (json.loads(sp.read_text(encoding="utf-8")) if sp.exists() else {})


with tab_pt:
    pt, pts = load_pt()
    if pt is None:
        st.info("ยังไม่มีผล — รัน `python public_transport.py`")
    else:
        info = df.drop_duplicates("camera_id").set_index("camera_id")[["label", "location", "latitude", "longitude"]]
        pt = pt[pt.timestamp.dt.normalize().isin(pd.to_datetime(dates)) & pt.timestamp.dt.hour.between(*hours)]
        if day_type == "วันธรรมดา":
            pt = pt[pt.timestamp.dt.dayofweek < 5]
        elif day_type == "เสาร์-อาทิตย์":
            pt = pt[pt.timestamp.dt.dayofweek >= 5]
        pt = pt.assign(hour=pt.timestamp.dt.hour)
        dayf = pt[pt.brightness >= 70]
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("แท็กซี่ / เฟรม (กลางวัน)", f"{dayf.n_taxi.mean():.2f}")
        k2.metric("สัดส่วนแท็กซี่ในรถยนต์", f"{dayf.n_taxi.sum() / max(dayf.n_car_classified.sum(), 1):.1%}")
        k3.metric("รถเมล์ / เฟรม", f"{pt.n_bus.mean():.2f}")
        k4.metric("แท็กซี่ที่ตรวจพบ (ครั้ง)", f"{int(dayf.n_taxi.sum()):,}")
        st.caption("แท็กซี่ = กล่อง 'car' จาก YOLO → คัดสีแท็กซี่ (ชมพู/เขียวเหลือง/เหลือง/ส้ม) ด้วย HSV → ยืนยันด้วย CLIP zero-shot · "
                   "นับเฉพาะภาพกลางวันและรถที่ใหญ่พอ · รถเมล์ = class 'bus' ของ YOLO (รวมรถบัส/มินิบัส)")

        which = st.radio("แสดงบนแผนที่", ["แท็กซี่", "รถเมล์", "รถสาธารณะรวม"], horizontal=True)
        col = {"แท็กซี่": "n_taxi", "รถเมล์": "n_bus", "รถสาธารณะรวม": "n_public"}[which]
        src = dayf if col == "n_taxi" else pt
        cm = src.groupby("camera_id")[col].mean().rename("value").to_frame().join(info).reset_index()
        cm["tip"] = "<b>" + cm.label + "</b><br>" + which + ": " + cm.value.round(2).astype(str) + " / เฟรม"
        vmax = max(cm.value.quantile(0.98), 1e-6)
        cm["w"] = (cm.value / vmax).clip(0, 1)
        cm["r"] = 60 + 400 * cm.w
        rgb = {"n_taxi": [242, 166, 0], "n_bus": [0, 184, 148], "n_public": [35, 112, 205]}[col]
        layers = [pdk.Layer("HeatmapLayer", cm, get_position=["longitude", "latitude"], get_weight="w",
                            radius_pixels=60, color_range=HEAT_RANGE),
                  pdk.Layer("ScatterplotLayer", cm, get_position=["longitude", "latitude"], get_radius="r",
                            get_fill_color=rgb + [190], get_line_color=[255, 255, 255], stroked=True,
                            line_width_min_pixels=1, pickable=True)]
        st.pydeck_chart(deck(layers, cm, 520), width="stretch")

        c1, c2 = st.columns(2)
        hh = pt.groupby("hour").n_bus.mean().to_frame("รถเมล์").join(dayf.groupby("hour").n_taxi.mean().rename("แท็กซี่"))
        fig = px.line(hh.reset_index(), x="hour", y=["แท็กซี่", "รถเมล์"], markers=True,
                      color_discrete_map={"แท็กซี่": "#f2a600", "รถเมล์": "#00b894"})
        fig.update_layout(height=360, margin=dict(l=0, r=0, t=30, b=0), title="รถสาธารณะตามชั่วโมง",
                          xaxis=dict(dtick=1, title="ชั่วโมง"), yaxis_title="เฉลี่ย / เฟรม",
                          legend=dict(orientation="h", y=1.1, title=None), hovermode="x unified")
        c1.plotly_chart(fig, width="stretch")
        colors = {c: int(dayf[f"n_taxi_{c}"].sum()) for c in ["pink", "green-yellow", "yellow", "orange", "green"]
                  if f"n_taxi_{c}" in dayf}
        cs = pd.Series(colors).sort_values().reset_index()
        cs.columns = ["สี", "จำนวน"]
        fig = px.bar(cs, x="จำนวน", y="สี", orientation="h", color="สี",
                     color_discrete_map={"pink": "#ee7fac", "green-yellow": "#7cb518", "yellow": "#f2c200",
                                         "orange": "#f47230", "green": "#008a17"})
        fig.update_layout(height=360, margin=dict(l=0, r=0, t=30, b=0), title="สีแท็กซี่ที่ตรวจพบ", showlegend=False)
        c2.plotly_chart(fig, width="stretch")

        top = (dayf.groupby("camera_id").agg(taxi=("n_taxi", "mean"), t=("n_taxi", "sum"), c=("n_car_classified", "sum"))
               .join(pt.groupby("camera_id").n_bus.mean().rename("bus")).join(info[["label"]]))
        top["taxi_share"] = top.t / top.c.replace(0, np.nan)
        st.dataframe(top.sort_values("taxi", ascending=False)[["label", "taxi", "taxi_share", "bus"]]
                     .rename(columns={"label": "กล้อง", "taxi": "แท็กซี่/เฟรม", "taxi_share": "สัดส่วนแท็กซี่",
                                      "bus": "รถเมล์/เฟรม"}).round(3), width="stretch")
        qa = C.FIG_DIR / "taxi_samples.jpg"
        if qa.exists():
            with st.expander("🔍 ตรวจคุณภาพ: ตัวอย่างที่ AI บอกว่าเป็นแท็กซี่ (บน) / สีเข้าข่ายแต่ถูกปฏิเสธ (ล่าง)"):
                st.image(imread_unicode(qa), channels="BGR", width="stretch")


# =========================================================================== scene tab
@st.cache_data
def load_scene():
    import json
    d = C.OUT_DIR / "scene"
    if not (d / "frames.csv").exists():
        return None, None, {}
    fr = pd.read_csv(d / "frames.csv", parse_dates=["timestamp"])
    ob = pd.read_csv(d / "objects.csv.gz", parse_dates=["timestamp"])
    return fr, ob, json.loads((d / "summary.json").read_text(encoding="utf-8"))


with tab_scene:
    sfr, sob, ssum = load_scene()
    if sfr is None:
        st.info("ยังไม่มีผล — รัน `python scene_analysis.py`")
    else:
        import json as _json
        scfg = {int(k): v for k, v in _json.loads((C.ROOT / "scene_config.json").read_text(encoding="utf-8")).items()
                if not k.startswith("_")}
        sc = st.selectbox("กล้อง", list(scfg), format_func=lambda c: f"{c} · {scfg[c]['name']}")
        s = ssum[str(sc)]
        f = sfr[(sfr.camera_id == sc) & sfr.view_ok & sfr.timestamp.dt.hour.between(*hours)
                & sfr.timestamp.dt.normalize().isin(pd.to_datetime(dates))]
        f = f.assign(hour=f.timestamp.dt.hour)
        st.caption(f"ใช้ {len(f):,} ภาพ (ตัด {s['frames_view_moved']} ภาพที่มุมกล้องเปลี่ยน) · "
                   "ตรวจจับด้วย YOLO11x @1280 + อ่านสีไฟจราจรจากภาพ · ภาพห่างกัน ~10 นาที → ค่าเป็นสัดส่วนของ snapshot · "
                   "รถบนทางม้าลายตอนไฟแดง = จอดทับ หรือ ฝ่าไฟแดง (ภาพนิ่งแยกไม่ได้ แต่ผิดกฎทั้งคู่)")

        if "blocking" in s:
            st.subheader("🚦 รถจอดทับทางม้าลายขณะไฟแดง")
            red = f[f.veh_light == "red"]
            grn = f[f.veh_light == "green"]
            k = int(red.violation.sum())
            b1, b2, b3, b4 = st.columns(4)
            b1.metric("snapshot ที่ไฟแดง (ฝั่งรถ)", f"{len(red):,}")
            b2.metric("มีรถทับทางม้าลาย", f"{k:,}", f"{k / max(len(red), 1):.0%} ของไฟแดง", delta_color="off")
            b3.metric("รถบนทางม้าลายเฉลี่ย: ไฟแดง", f"{red.veh_on_ctrl.mean():.2f}")
            b4.metric("รถบนทางม้าลายเฉลี่ย: ไฟเขียว", f"{grn.veh_on_ctrl.mean():.2f}")
            sigtxt = ("สัญญาณคนข้าม (คนเขียว = รถต้องหยุด)" if s["blocking"]["signal_type"] == "pedestrian"
                      else "สัญญาณไฟรถ")
            st.caption(f"อ่านจาก: {sigtxt} · ทางม้าลายที่ตรวจ: '{s['blocking']['controlled_crosswalk']}'")
            c1, c2 = st.columns([3, 2])
            g = red.groupby("hour").agg(rate=("violation", "mean"), n=("violation", "size")).reset_index()
            fig = px.bar(g, x="hour", y="rate", text="n", color_discrete_sequence=["#c42b2c"])
            fig.update_traces(texttemplate="n=%{text}", textposition="outside")
            fig.update_layout(height=340, margin=dict(l=0, r=0, t=30, b=0), title="สัดส่วน snapshot ไฟแดงที่มีรถทับทางม้าลาย",
                              yaxis=dict(tickformat=".0%", title=None), xaxis=dict(dtick=1, title="ชั่วโมง"))
            c1.plotly_chart(fig, width="stretch")
            vo = sob[(sob.camera_id == sc) & (sob.kind == "vehicle_on_crosswalk") &
                     (sob.zone == s["blocking"]["controlled_crosswalk"]) & sob.timestamp.isin(red[red.violation].timestamp)]
            vt = vo.cls.value_counts().reset_index()
            vt.columns = ["ประเภท", "คัน"]
            fig = px.pie(vt, names="ประเภท", values="คัน", hole=0.5, color="ประเภท",
                         color_discrete_map={**CLASS_COLORS})
            fig.update_layout(height=340, margin=dict(l=0, r=0, t=30, b=0), title="ประเภทรถที่ทับทางม้าลาย")
            c2.plotly_chart(fig, width="stretch")

        if "pedestrians" in s:
            st.subheader("🚶 คนเดิน / ข้ามถนนบนผิวจราจร")
            ps = s["pedestrians"]
            p1, p2, p3, p4 = st.columns(4)
            p1.metric("คนบนผิวจราจร (ครั้ง)", f"{int(f.ped_on_road.sum()):,}")
            p2.metric("ข้ามนอกทางม้าลาย", f"{int(f.ped_jaywalk.sum()):,}",
                      f"{f.ped_jaywalk.sum() / max(f.ped_on_road.sum(), 1):.0%}", delta_color="off")
            p3.metric("เฉียดรถ (≤25px)", f"{int(f.ped_conflict.sum()):,}")
            p4.metric("snapshot ที่มีคนบนถนน", f"{(f.ped_on_road > 0).mean():.0%}")
            if "crossing_on_red_man" in ps:
                st.caption(f"ข้ามทางม้าลายที่ควบคุมตอนคนแดง {ps['crossing_on_red_man']} ครั้ง · ตอนคนเขียว {ps['crossing_on_green_man']} ครั้ง")
            g = f.groupby("hour")[["ped_crosswalk", "ped_jaywalk", "ped_conflict"]].sum().reset_index()
            fig = go.Figure()
            fig.add_bar(x=g.hour, y=g.ped_crosswalk, name="บนทางม้าลาย", marker_color="#00b894")
            fig.add_bar(x=g.hour, y=g.ped_jaywalk, name="นอกทางม้าลาย", marker_color="#f47230")
            fig.add_scatter(x=g.hour, y=g.ped_conflict, name="เฉียดรถ", mode="lines+markers", line=dict(color="#191919"))
            fig.update_layout(barmode="stack", height=340, margin=dict(l=0, r=0, t=10, b=0), hovermode="x unified",
                              xaxis=dict(dtick=1, title="ชั่วโมง"), yaxis_title="ครั้ง (รวมทั้งสัปดาห์)",
                              legend=dict(orientation="h", y=1.1))
            st.plotly_chart(fig, width="stretch")

        st.subheader("📸 ดูภาพหลักฐาน")
        modes = (["ทับทางม้าลายตอนไฟแดง"] if "blocking" in s else []) +                 (["คนเฉียดรถ", "คนบนถนน"] if "pedestrians" in s else []) + ["ทุกภาพ"]
        mode = st.radio("แสดง", modes, horizontal=True, key=f"scene_mode_{sc}")
        if mode == "ทับทางม้าลายตอนไฟแดง" and "violation" in f:
            pick = f[f.violation == True]  # noqa: E712
        elif mode == "คนเฉียดรถ":
            pick = f[f.ped_conflict > 0]
        elif mode == "คนบนถนน":
            pick = f[f.ped_on_road > 0]
        else:
            pick = f
        if pick.empty:
            st.info("ไม่มีภาพตามเงื่อนไข")
        else:
            pick = pick.sort_values("timestamp")
            ts = st.select_slider(f"เลือกภาพ ({len(pick)} ภาพ)", pick.timestamp.tolist(),
                                  format_func=lambda t: t.strftime("%a %d %b %H:%M"))
            from scene_evidence import draw_evidence
            fr_ = pick[pick.timestamp == ts].iloc[0]
            o = sob[(sob.camera_id == sc) & (sob.timestamp == ts)]
            light = f" | ไฟรถ: {fr_.veh_light}" if "veh_light" in fr_ and pd.notna(fr_.veh_light) else ""
            img = draw_evidence(fr_, o, scfg[sc], f"cam {sc} {ts:%a %d %b %H:%M}{light}")
            if img is not None:
                st.image(img, channels="BGR", width="stretch",
                         caption="แดง = ทางม้าลายที่ตรวจ · ฟ้า = ขอบเขตถนน · กรอบแดง = รถบนทางม้าลาย · เขียว = คนบนทางม้าลาย · "
                                 "ส้ม = คนนอกทางม้าลาย · ม่วง = เฉียดรถ · เขียวสี่เหลี่ยม = ตำแหน่งไฟที่อ่าน")
            else:
                st.info("ไม่พบไฟล์ภาพต้นฉบับของหลักฐานนี้ในเครื่อง")


# Road/POI view uses the same selected frames as the other dashboard tabs.
with tab_osm:
    render_road_network(vehicle_averages=road_vehicle_averages, embedded=True)
