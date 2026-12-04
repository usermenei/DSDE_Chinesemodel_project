"""Interactive spatial analysis of the road network and POIs near CCTV cameras."""

import json
import html

import folium
from folium.plugins import HeatMap
import streamlit.components.v1 as components
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

from poi_clustering import cluster_features, load_poi_distances, radius_features


ROOT = Path(__file__).resolve().parent
OSM = ROOT / "external" / "osm_camera_pilot"
FILES = {
    "features": OSM / "camera_osm_features.csv",
    "links": OSM / "camera_poi_links.csv",
    "roads": OSM / "road_sections_250m.geojson",
    "summary": OSM / "run_summary.json",
    "cameras": ROOT / "cctv_info.csv",
    "traffic": ROOT / "external" / "panel_camera_hour.csv",
}
POI = {
    "bus_stop": ("ป้ายรถเมล์", [0, 116, 126]),
    "rail_station": ("สถานีรถไฟ / รถไฟฟ้า", [135, 55, 155]),
    "school": ("โรงเรียน / วิทยาลัย", [31, 107, 191]),
    "university": ("มหาวิทยาลัย", [77, 110, 70]),
    "hospital": ("โรงพยาบาล", [197, 39, 77]),
    "market": ("ตลาด", [185, 93, 15]),
    "mall": ("ห้าง", [174, 59, 118]),
    "office": ("สำนักงาน", [102, 91, 87]),
    "traffic_signal": ("ไฟจราจร", [106, 107, 36]),
}
ROAD_COLORS = {
    "motorway": [210, 79, 40],
    "trunk": [187, 115, 33],
    "primary": [35, 92, 169],
    "secondary": [48, 128, 153],
    "tertiary": [104, 141, 158],
}
CLUSTER_COLORS = ["#2563eb", "#dc2626", "#16a34a", "#9333ea", "#ea580c",
                  "#0891b2", "#db2777", "#65a30d", "#4f46e5", "#a16207"]


@st.cache_data(show_spinner=False)
def cached_poi_distances(cameras, revision):
    return load_poi_distances(ROOT / "external" / "raw" / "osm" / "pois_bbox.json", cameras)


@st.cache_data(show_spinner=False)
def load_osm(paths, revisions):
    features_path, links_path, roads_path, summary_path, cameras_path, traffic_path = paths
    camera_dtype = {"camera_id": str}
    features = pd.read_csv(features_path, dtype=camera_dtype)
    cameras = pd.read_csv(cameras_path, dtype=camera_dtype, usecols=["camera_id", "location", "location_en"])
    cameras = features.merge(cameras, on="camera_id", validate="one_to_one")
    links = pd.read_csv(links_path, dtype=camera_dtype)
    road_shapes = json.loads(roads_path.read_text(encoding="utf-8"))["features"]
    roads = pd.DataFrame([
        {
            **shape["properties"],
            "camera_id": str(shape["properties"]["camera_id"]),
            "path": path,
            "color": ROAD_COLORS.get(shape["properties"]["road_class"].removesuffix("_link"),
                                     [125, 141, 153]),
            "tip": f"{shape['properties']['road_name'] or 'ถนนไม่มีชื่อใน OSM'}\n"
                   f"{shape['properties']['road_class']}",
        }
        for shape in road_shapes
        for path in shape["geometry"]["coordinates"]
    ], columns=["camera_id", "osm_way_id", "path", "color", "tip"])
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    traffic = (pd.read_csv(traffic_path, dtype=camera_dtype, usecols=["camera_id", "date", "hour", "n_total", "frames"],
                           parse_dates=["date"])
               if traffic_path.exists() else pd.DataFrame())
    return cameras, links, roads, summary, traffic


def filtered_vehicle_averages(traffic, selected_dates, hours):
    chosen = traffic[traffic["date"].dt.date.between(*selected_dates) & traffic["hour"].between(*hours)]
    chosen = chosen.assign(vehicle_frames=chosen["n_total"] * chosen["frames"])
    sums = chosen.groupby("camera_id")[["vehicle_frames", "frames"]].sum()
    return (sums["vehicle_frames"] / sums["frames"].where(sums["frames"] > 0)).rename("vehicles_per_frame")


def rank_cameras(cameras, field, top_n):
    return cameras.sort_values([field, "camera_id"], ascending=[False, True],
                               na_position="last", kind="stable").head(top_n).copy()


def render_map(cameras, roads, links, layers_on, *, point_cameras=None,
               show_heatmap=False, show_cameras=True, heat_radius=30, heat_blur=20,
               heat_opacity=0.2, heat_max_zoom=18, heat_label="", poi_opacity=0.8):
    """Render in Leaflet so the map also works in previews without WebGL."""
    center = [float(cameras.latitude.mean()), float(cameras.longitude.mean())]
    chart = folium.Map(location=center, zoom_start=11,
                       tiles="OpenStreetMap", prefer_canvas=True, control_scale=True)
    folium.map.CustomPane("camera-points", z_index=650).add_to(chart)
    road_on, poi_on = "\u0e16\u0e19\u0e19" in layers_on, "POI" in layers_on
    if road_on and not roads.empty:
        shapes = [{"type": "Feature", "geometry": {"type": "LineString", "coordinates": row.path},
                   "properties": {"color": "#" + "".join(f"{v:02x}" for v in row.color),
                                  "description": html.escape(row.tip)}}
                  for row in roads.itertuples()]
        folium.GeoJson({"type": "FeatureCollection", "features": shapes}, name="Roads",
                       style_function=lambda feature: {"color": feature["properties"]["color"],
                                                        "weight": 3, "opacity": 0.9},
                       tooltip=folium.GeoJsonTooltip(fields=["description"], labels=False)).add_to(chart)
    if poi_on and not links.empty and poi_opacity > 0:
        points = folium.FeatureGroup(name="POI").add_to(chart)
        for row in links.drop_duplicates("osm_id").itertuples():
            label, rgb = POI[row.category]
            color = "#" + "".join(f"{v:02x}" for v in rgb)
            tip = html.escape(f"{label}: {row.name if pd.notna(row.name) else ''}")
            folium.Marker([row.latitude, row.longitude], tooltip=tip, opacity=poi_opacity,
                          icon=folium.DivIcon(html=(
                              f'<div class="poi-square" style="width:11px;height:11px;'
                              f'background:{color};border:1px solid white;'
                              'box-shadow:0 0 2px #333"></div>'),
                              icon_size=(12, 12), icon_anchor=(6, 6))).add_to(points)
    if show_heatmap and "heat_value" in cameras:
        weighted = cameras.dropna(subset=["heat_value"])
        weighted = weighted[weighted["heat_value"] > 0]
        if not weighted.empty:
            weights = weighted["heat_value"] / weighted["heat_value"].max()
            HeatMap([[float(row.latitude), float(row.longitude), float(weight)]
                     for row, weight in zip(weighted.itertuples(), weights)],
                    name=heat_label, radius=heat_radius, blur=heat_blur,
                    min_opacity=heat_opacity, max_zoom=heat_max_zoom,
                    gradient={0.0: "#ffff00", 0.5: "#ff9900", 1.0: "#ff0000"}).add_to(chart)
    centers = folium.FeatureGroup(name="CCTV cameras").add_to(chart)
    point_cameras = cameras if point_cameras is None else point_cameras
    for row in point_cameras.itertuples() if show_cameras else []:
        value = getattr(row, "vehicles_per_frame", float("nan"))
        radius = 5 if pd.isna(value) else min(30, max(0, value)) / 3 + 5
        label = row.location if pd.notna(row.location) else row.location_en
        tip = html.escape(f"Camera #{row.camera_id}: {label}")
        if pd.notna(value):
            tip += f"<br>Vehicles/frame: {value:.1f}"
        cluster = getattr(row, "cluster", None)
        color = "#12253c" if cluster is None else CLUSTER_COLORS[(int(cluster) - 1) % len(CLUSTER_COLORS)]
        if cluster is not None:
            tip += f"<br>Cluster: {int(cluster)}"
        for category, (label, _) in POI.items():
            count = getattr(row, f"poi_count_{category}", None)
            if count is not None:
                tip += f"<br>{html.escape(label)}: {int(count)}"
        folium.CircleMarker([row.latitude, row.longitude], radius=radius, color="white", weight=2,
                            fill=True, fill_color=color, fill_opacity=1, tooltip=tip,
                            pane="camera-points").add_to(centers)
    if show_cameras:
        total = cameras["cluster"].nunique() if "cluster" in cameras else 0
        visible = point_cameras["cluster"].nunique() if "cluster" in point_cameras else 0
        rows = []
        if "cluster" in cameras:
            for cluster in sorted(cameras["cluster"].unique()):
                count = int((point_cameras["cluster"] == cluster).sum())
                rows.append(f'<div style="color:{CLUSTER_COLORS[int(cluster) - 1]}">'
                            f'● Cluster {int(cluster)}: {count} cameras</div>')
        chart.get_root().html.add_child(folium.Element(
            '<div class="cluster-map-legend" style="position:absolute;bottom:25px;right:10px;'
            'z-index:1000;background:white;color:#12253c;padding:10px;border-radius:6px;'
            'font-size:12px;max-height:230px;overflow:auto">'
            f'<b>Clusters: {total} total / {visible} shown</b><br>'
            f'Cameras: {len(point_cameras)} / {len(cameras)}'
            + ''.join(rows) + '</div>'))
    if show_heatmap:
        chart.get_root().html.add_child(folium.Element(
            '<div style="position:absolute;top:10px;right:10px;z-index:1000;'
            'background:white;color:#12253c;padding:8px;border-radius:6px;font-size:12px">'
            f'{html.escape(heat_label)}<div style="height:8px;margin-top:5px;'
            'background:linear-gradient(to right,#ffff00,#ff9900,#ff0000)"></div>'
            'Low → High</div>'))
    components.html(chart.get_root().render(), height=540, scrolling=False)


def main(vehicle_averages=None, embedded=False):
    if not embedded:
        st.set_page_config(page_title="Road Network & POI", layout="wide")
    st.title("Road Network & POI")
    st.caption("กล้องและ Cluster จากฟีเจอร์รอบกล้อง · Heatmap จากฟีเจอร์ที่เลือก")
    missing = [path.name for key, path in FILES.items() if key != "traffic" and not path.is_file()]
    if missing:
        st.error("ไม่พบไฟล์ " + ", ".join(missing))
        return
    paths = list(FILES.values())
    cameras, links, roads, summary, traffic = load_osm(
        paths, [path.stat().st_mtime_ns if path.is_file() else None for path in paths])
    if cameras.empty:
        st.info("ไม่มีพิกัดกล้องในชุดข้อมูล")
        return

    st.sidebar.divider()
    st.sidebar.header("Road Network & POI")
    layout = st.sidebar.radio("รูปแบบแผนที่", ["แยก", "รวม"], horizontal=True, key="poi_layout")
    if embedded:
        traffic = pd.DataFrame()
    if vehicle_averages is not None:
        averages = vehicle_averages.copy()
        averages.index = averages.index.astype(str)
        cameras["vehicles_per_frame"] = cameras["camera_id"].map(averages)
    elif not traffic.empty:
        start, end = traffic["date"].min().date(), traffic["date"].max().date()
        min_hour, max_hour = int(traffic["hour"].min()), int(traffic["hour"].max())
        with st.sidebar.expander("ช่วงเวลาที่ใช้คำนวณจำนวนรถ"):
            dates = st.date_input("ช่วงวันที่", (start, end), min_value=start, max_value=end, key="poi_dates")
            hours = (st.slider("ช่วงชั่วโมง", min_hour, max_hour, (min_hour, max_hour),
                               format="%02d:00", key="poi_hours")
                     if min_hour < max_hour else (min_hour, max_hour))
            if len(dates) != 2:
                dates = (dates[0], dates[0]) if dates else (start, end)
        cameras["vehicles_per_frame"] = cameras["camera_id"].map(
            filtered_vehicle_averages(traffic, dates, hours))

    with st.sidebar.expander("เลเยอร์และ POI", expanded=True):
        layers = [label for key, label in (("roads", "ถนน"), ("pois", "POI"))
                  if st.checkbox(label, value=True, key=f"poi_layer_{key}")]
        poi_opacity = st.slider("ความทึบสี่เหลี่ยม POI", 0.0, 1.0, 0.8, step=0.05, key="poi_opacity")
    available = [category for category in POI if category in set(links["category"])]
    with st.sidebar.expander("ประเภท POI", expanded=True):
        categories = [category for category in available
                      if st.checkbox(POI[category][0], value=True, key=f"poi_category_{category}")]
    eps = st.sidebar.slider("EPS — รัศมีนับ POI สำหรับ Cluster (เมตร)", 50, 1000, 500,
                            step=50, key="poi_eps")
    st.sidebar.caption("ถนนใช้รัศมี 250 ม. · EPS ของ Cluster แยกจากรัศมีนับ POI ของ Heatmap")
    raw_path = ROOT / "external" / "raw" / "osm" / "pois_bbox.json"
    if not raw_path.exists():
        st.error(f"ไม่พบข้อมูล POI ต้นฉบับ: {raw_path}")
        return
    pois, distances = cached_poi_distances(
        cameras[["camera_id", "latitude", "longitude"]], raw_path.stat().st_mtime_ns)
    counts, radius_links = radius_features(cameras, pois, distances, eps, categories)
    cameras = cameras.merge(counts, on="camera_id", validate="one_to_one")
    cameras["selected_pois"] = counts.sum(axis=1).reindex(cameras["camera_id"]).to_numpy()

    feature_labels = {f"poi_count_{category}": f"จำนวน{POI[category][0]}ใน EPS" for category in categories}
    feature_labels.update({"mapped_road_length_250m": "ความยาวถนนใน 250 ม.",
                           "road_ways_250m": "จำนวน OSM ways ใน 250 ม.",
                           "candidate_intersections_250m": "ทางแยกที่ประเมินใน 250 ม."})
    if "vehicles_per_frame" in cameras:
        feature_labels["vehicles_per_frame"] = "จำนวนรถเฉลี่ย/เฟรม"
    with st.sidebar.expander("ฟีเจอร์สำหรับ Cluster", expanded=True):
        cluster_fields = [field for field, label in feature_labels.items()
                          if st.checkbox(label, value=field in counts.columns, key=f"poi_feature_{field}")]
        requested_k = st.slider("จำนวน Cluster (K-means)", 2, 10, 3, key="poi_cluster_k")
    if cluster_fields:
        try:
            labels, usable, actual_k = cluster_features(cameras.set_index("camera_id")[cluster_fields], requested_k)
            cameras["cluster"] = cameras["camera_id"].map(labels)
            if actual_k < requested_k:
                st.info(f"มีรูปแบบฟีเจอร์แตกต่างกัน {actual_k} แบบ จึงจัดได้ {actual_k} กลุ่ม")
            missing_fields = [feature_labels[field] for field in cluster_fields if field not in usable]
            if missing_fields:
                st.info("ข้ามฟีเจอร์ที่ไม่มีข้อมูล: " + ", ".join(missing_fields))
        except ValueError:
            st.info("ฟีเจอร์ที่เลือกไม่มีข้อมูลเพียงพอสำหรับจัดกลุ่ม")
    else:
        st.info("เลือกฟีเจอร์อย่างน้อยหนึ่งรายการเพื่อจัดกลุ่มกล้อง")

    with st.sidebar.expander("จุดกล้อง — Top N", expanded=True):
        rank_labels = {**feature_labels, "selected_pois": "จำนวน POI ที่เลือกทั้งหมดใน EPS"}
        default_rank = "vehicles_per_frame" if "vehicles_per_frame" in rank_labels else "selected_pois"
        rank_field = st.selectbox("จัดอันดับจุดกล้องตาม", list(rank_labels),
                                  index=list(rank_labels).index(default_rank), format_func=rank_labels.get,
                                  key="poi_rank_field")
        top_n = st.slider("แสดงจุดกล้อง Top N", 1, len(cameras), len(cameras), key="poi_top_n")
        st.caption("เรียงจากค่ามากไปน้อย · Top N กรองเฉพาะจุดกล้องและถนน/POI รอบจุดนั้น "
                   "Cluster และ Heatmap คำนวณจากกล้องทั้งหมด")
    point_cameras = rank_cameras(cameras, rank_field, top_n)
    point_roads = roads[roads["camera_id"].isin(point_cameras["camera_id"])]
    point_links = radius_links[radius_links["camera_id"].isin(point_cameras["camera_id"])]

    heat_labels = {"vehicles_per_frame": "จำนวนรถเฉลี่ย/เฟรม",
                   "selected_pois": "จำนวน POI ที่เลือกทั้งหมด"}
    heat_labels.update({f"poi_count_{category}": f"จำนวน{POI[category][0]}" for category in available})
    with st.sidebar.expander("ฟีเจอร์และพารามิเตอร์ Heatmap", expanded=True):
        heat_field = st.selectbox("ฟีเจอร์ Heatmap", list(heat_labels), format_func=heat_labels.get,
                                  key="poi_heat_field")
        heat_eps = None
        if heat_field != "vehicles_per_frame":
            heat_eps = st.slider("รัศมีนับ POI สำหรับ Heatmap (เมตร)", 50, 1000, 500,
                                 step=50, key="poi_heat_eps")
        heat_options = {
            "heat_radius": st.slider("ขนาดการกระจายสี Heatmap (px)", 5, 100, 30, key="poi_heat_radius"),
            "heat_blur": st.slider("ความฟุ้ง Heatmap (px)", 0, 80, 20, key="poi_heat_blur"),
            "heat_opacity": st.slider("ความทึบขั้นต่ำ Heatmap", 0.0, 1.0, 0.2,
                                       step=0.05, key="poi_heat_opacity"),
            "heat_max_zoom": st.slider("ระดับซูมที่ Heatmap เข้มเต็มที่", 10, 20, 18,
                                        key="poi_heat_max_zoom"),
        }
        st.caption("รัศมีนับ POI ใช้หน่วยเมตร · ขนาดการกระจายสีใช้พิกเซล "
                   "รถเฉลี่ย/เฟรมใช้ข้อมูลตามตัวกรองเวลาโดยไม่ต้องนับรัศมี")
    if heat_field == "vehicles_per_frame":
        cameras["heat_value"] = cameras.get("vehicles_per_frame", pd.Series(float("nan"), index=cameras.index))
    else:
        heat_categories = categories if heat_field == "selected_pois" else [heat_field.removeprefix("poi_count_")]
        heat_counts, _ = radius_features(cameras, pois, distances, heat_eps, heat_categories)
        heat_values = heat_counts.sum(axis=1)
        cameras["heat_value"] = cameras["camera_id"].map(heat_values)
    heat_title = heat_labels[heat_field] + (f" ใน {heat_eps:,} ม." if heat_eps is not None else "")
    total_clusters = int(cameras["cluster"].nunique()) if "cluster" in cameras else 0
    visible_clusters = int(point_cameras["cluster"].nunique()) if "cluster" in point_cameras else 0
    first, second, third, fourth = st.columns(4)
    first.metric("จุดกล้องที่แสดง", f"{len(point_cameras)} / {len(cameras)}")
    second.metric("Cluster ทั้งหมด", total_clusters)
    third.metric("Cluster ใน Top N", visible_clusters)
    fourth.metric("POI รอบ Top N", f"{point_links['osm_id'].nunique():,}")
    if not (cameras["heat_value"].fillna(0) > 0).any():
        st.info("ฟีเจอร์ Heatmap ไม่มีค่ามากกว่า 0 ในตัวกรองที่เลือก")
    if layout == "แยก":
        left, right = st.columns(2)
        with left:
            st.subheader("จุดกล้องและ Cluster")
            render_map(cameras, point_roads, point_links, layers, point_cameras=point_cameras,
                       show_heatmap=False, poi_opacity=poi_opacity)
        with right:
            st.subheader(f"Heatmap: {heat_title}")
            render_map(cameras, roads, radius_links, [], show_heatmap=True, show_cameras=False,
                       heat_label=heat_title, **heat_options)
    else:
        st.subheader("จุดกล้อง + Heatmap")
        render_map(cameras, point_roads, point_links, layers, point_cameras=point_cameras,
                   show_heatmap=True, heat_label=heat_title, poi_opacity=poi_opacity, **heat_options)
    st.caption("วงกลม = กล้อง สีตาม Cluster · ขนาดจุดตามรถเฉลี่ย/เฟรม · สี่เหลี่ยม = POI สีตามประเภท · "
               "Heatmap เหลือง → ส้ม → แดง ถ่วงน้ำหนักตามฟีเจอร์ที่เลือกจากกล้องทั้งหมด "
               "ความเข้มปรับเทียบใหม่เมื่อเปลี่ยนฟีเจอร์หรือตัวกรอง")
    if categories:
        st.markdown(" · ".join(
            f'<span style="color:rgb({",".join(map(str, POI[category][1]))})">■</span> {POI[category][0]}'
            for category in categories), unsafe_allow_html=True)

    export_fields = ["camera_id", "location", "latitude", "longitude", *counts.columns]
    export_fields += [field for field in cluster_fields if field not in export_fields]
    if "cluster" in cameras:
        export_fields += ["cluster"]
        st.subheader("ลักษณะเฉลี่ยของแต่ละ Cluster")
        profile = cameras.groupby("cluster")[cluster_fields].mean()
        profile.insert(0, "จำนวนกล้อง", cameras.groupby("cluster").size())
        st.dataframe(profile.rename(columns=feature_labels).round(2), width="stretch")
    st.caption("K-means ใช้ฟีเจอร์ที่เลือกหลังปรับสเกล StandardScaler; "
               "ค่าที่ขาดของฟีเจอร์เสริมใช้มัธยฐาน พิกัดไม่ใช่ฟีเจอร์จัดกลุ่ม")
    export = cameras[export_fields].copy()
    export.insert(1, "eps_m", eps)
    export["shown_in_top_n"] = export["camera_id"].isin(point_cameras["camera_id"])
    export["heat_feature"] = heat_field
    export["heat_radius_m"] = heat_eps
    export["heat_value"] = cameras["heat_value"]
    st.dataframe(export.rename(columns=feature_labels), hide_index=True, width="stretch")
    st.download_button("ดาวน์โหลดฟีเจอร์และ Cluster (CSV)", export.to_csv(index=False).encode("utf-8-sig"),
                       f"camera_clusters_eps_{eps}m.csv", "text/csv")
    if "vehicles_per_frame" in cameras:
        comparison = cameras.dropna(subset=["vehicles_per_frame"]).copy()
        if not comparison.empty:
            comparison["road_km"] = comparison["mapped_road_length_250m"] / 1000
            relation = st.sidebar.radio("เปรียบเทียบจำนวนรถต่อภาพกับ", ["จำนวน POI", "ความยาวถนน"],
                                         key="poi_comparison")
            field = "selected_pois" if relation == "จำนวน POI" else "road_km"
            fig = px.scatter(comparison, x=field, y="vehicles_per_frame", hover_name="location",
                             hover_data=["camera_id"],
                             labels={"selected_pois": "POI ที่เลือก (จุด)", "road_km": "ความยาวถนน (กม.)",
                                     "vehicles_per_frame": "จำนวนรถเฉลี่ยต่อภาพ"})
            st.plotly_chart(fig, width="stretch")
    st.subheader("POI ตามประเภท (รอบจุดกล้อง Top N)")
    if point_links.empty:
        st.info("ไม่พบ POI สำหรับตัวกรองที่เลือก")
    else:
        table = point_links.assign(category_label=point_links["category"].map(lambda c: POI[c][0]))
        st.dataframe(table.groupby("category_label")["osm_id"].nunique().rename("จำนวนจุด").reset_index()
                     .rename(columns={"category_label": "ประเภท"}), hide_index=True, width="stretch")
        st.download_button("ดาวน์โหลดรายการ POI ที่เลือก (CSV)",
                           point_links.to_csv(index=False).encode("utf-8-sig"),
                           "camera_poi_selected.csv", "text/csv")
    if summary.get("source") == "repository_cache":
        st.caption("ข้อมูล OSM เดิมมีถนนหลักและไม่มี node IDs ยืนยันทางแยก; "
                   "จำนวน POI อาจไม่ครบ และ POI แบบพื้นที่ใช้จุดกึ่งกลางกรอบ")
    st.caption("© [OpenStreetMap contributors](https://www.openstreetmap.org/copyright)")


if __name__ == "__main__":
    main()

