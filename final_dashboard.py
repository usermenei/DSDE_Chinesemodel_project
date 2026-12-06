"""Final: an evidence-led synthesis of the existing CCTV and external data."""
from __future__ import annotations

import html
import json
from pathlib import Path
from types import SimpleNamespace

import folium
from branca.element import MacroElement, Template
from folium.plugins import HeatMap
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components

import config as C
from final_analysis import (
    HOURS, POI_NAMES, VEHICLES, cluster_place_names, boolean, filter_panel,
    fit_clusters, grid_hour, group_profile, load_data, poi_features, rain_pairs,
    select_tickets, weighted_summary,
)

ROOT = Path(C.ROOT)
PAGES = ["1 · Overview", "2 · Clustering", "3 · Traffic", "4 · Problem Reports",
         "5 · Rain & Traffic", "6 · Weekday & Weekend", "7 · Group Comparison", "8 · Environment", "9 · Findings"]
METRICS = {"รถทั้งหมด / เฟรม": "n_total", "PCU / เฟรม": "pcu",
           "รถยนต์ / เฟรม": "n_car", "มอเตอร์ไซค์ / เฟรม": "n_motorcycle",
           "รถบัส / เฟรม": "n_bus", "รถบรรทุก / เฟรม": "n_truck"}
CLASS_NAMES = dict(zip(VEHICLES, ["รถยนต์", "มอเตอร์ไซค์", "รถบัส", "รถบรรทุก"]))
CLASS_COLORS = dict(zip(CLASS_NAMES.values(), ["#2563eb", "#ea8800", "#15803d", "#9333ea"]))
COLORS = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#8B6508",
          "#56B4E9", "#6F4E7C", "#946C5B", "#334155", "#C96B89"]
CATS = {"cat_traffic": "จราจร", "cat_road": "ถนน", "cat_flood": "น้ำท่วม", "cat_sidewalk": "ทางเท้า"}
CAT_COLORS = dict(zip(CATS, ["#d55e00", "#0072b2", "#7c3aed", "#009e73"]))


def revisions():
    files = ["cctv_info.csv", "external/panel_camera_hour.csv", "external/weather_hourly.csv",
             "external/air_quality_hourly.csv", "external/traffy_complaints.csv",
             "external/raw/osm/pois_bbox.json", "external/osm_camera_pilot/road_sections_250m.geojson"]
    return tuple((name, (ROOT / name).stat().st_mtime_ns if (ROOT / name).exists() else None) for name in files)


@st.cache_data(show_spinner="กำลังเชื่อมข้อมูล Final …")
def cached_data(root, revision):
    return load_data(root, C.STUDY_START, C.STUDY_END)


@st.cache_data(show_spinner="กำลังจัดกลุ่มตามสถานที่รอบกล้อง …")
def cached_models(root, revision, radius, k_poi):
    data = cached_data(root, revision)
    counts, links, edge = poi_features(root, data["cameras"], radius)
    poi, pdiag, pk = fit_clusters(counts, k_poi)
    return {"poi": poi, "counts": counts, "links": links, "poi_diag": pdiag,
            "poi_k": pk, "names": cluster_place_names(counts, poi), "edge": edge}


def chart(fig):
    if fig.layout.xaxis.title.text in ("group", "กลุ่ม"):
        groups = list(dict.fromkeys(str(x) for trace in fig.data if trace.x is not None for x in trace.x))
        if groups and all(" · " in group for group in groups):
            ticks = []
            for group in groups:
                code, name = group.split(" · ", 1)
                ticks.append(code + "<br>" + (name[:24] + "…" if len(name) > 24 else name))
            fig.update_xaxes(tickmode="array", tickvals=groups, ticktext=ticks, automargin=True)
    fig.update_layout(template="plotly_white", margin=dict(t=45, b=25, l=20, r=20),
                      legend_title_text="", font=dict(size=13), hovermode="closest")
    st.plotly_chart(fig, width="stretch")


def table(df, name, context, height=None):
    display = df.copy()
    names = {"camera_id": "รหัสกล้อง", "location": "สถานที่", "group": "กลุ่ม",
             "cameras": "จำนวนกล้อง", "frames": "จำนวนเฟรม", "camera_hours": "กล้อง–ชั่วโมง",
             "coverage_pct": "ความครอบคลุม (%)", "peak_hour": "ชั่วโมงสูงสุด",
             "n_total": "รถทั้งหมด/เฟรม", "pcu": "PCU/เฟรม", "slot_hour": "วัน–ชั่วโมง",
             "dry_baseline": "ช่วงแห้งที่เทียบได้", "difference": "ผลต่างฝน−แห้ง",
             "precipitation": "ฝน (มม./ชม.)", "complaints": "เคสไม่ซ้ำ",
             "ticket_id": "รหัสเคส", "timestamp": "เวลาแจ้ง", "nearest_camera_id": "กล้องใกล้สุด",
             "dist_to_camera_m": "ระยะจากกล้อง (ม.)", "categories": "ประเภท", "state": "สถานะ",
             "description": "รายละเอียด", "pm2_5": "PM2.5 (µg/m³)", "nitrogen_dioxide": "NO₂ (µg/m³)",
             "period": "ช่วงเวลา", "value": "ค่าเฉลี่ยต่อเฟรม", "days": "จำนวนวัน",
             "dry": "ไม่ตก · ช่วงที่เทียบได้", "wet": "ฝนตก", "weekday": "วันธรรมดา", "weekend": "เสาร์–อาทิตย์",
             "percent_difference": "ผลต่าง (%)", "pairs": "คู่ชั่วโมงฝน–แห้ง", "enough": "ตัวอย่างเพียงพอ",
             "matched_hours": "คู่กล้อง–ชั่วโมง", "grid_id": "รหัสกริด", "latitude": "ละติจูด", "longitude": "ลองจิจูด",
             "district": "เขต", "example_address": "ตัวอย่างที่อยู่ในกริด"}
    if name.startswith("weekday"):
        names["difference"] = "ผลต่างเสาร์–อาทิตย์ − วันธรรมดา"
    for col, label in CLASS_NAMES.items():
        names[col] = label + "/เฟรม"
        names[col + "_share"] = "สัดส่วน" + label + " (%)"
        if col + "_share" in display:
            display[col + "_share"] *= 100
    display = display.rename(columns=names)
    numeric_cols = display.select_dtypes(include=[np.number]).columns
    display[numeric_cols] = display[numeric_cols].round(2)
    st.dataframe(display, width="stretch", hide_index=True, **({"height": height} if height else {}))
    export = df.copy()
    for key, val in context.items():
        export["filter_" + key] = str(val)
    st.download_button("ดาวน์โหลดตาราง CSV", export.to_csv(index=False).encode("utf-8-sig"),
                       file_name=f"final_{name}.csv", mime="text/csv", key="dl_" + name)


def describe(title, question, reading):
    st.header(title)
    st.write(question)
    st.caption("วิธีอ่าน · " + reading)


def group_name(value, names):
    return f"P{int(value):02d} · {names.get(int(value), 'พื้นที่ผสม')}" if pd.notna(value) else "ไม่เข้ากลุ่ม"


def group_color(label):
    return COLORS[(int(label.split(' · ', 1)[0][1:]) - 1) % len(COLORS)] if label != "ไม่เข้ากลุ่ม" else "#9ca3af"


def sync_cluster_filters(prefix, signature, choices):
    """A new fit changes cluster identities, so discard obsolete group/camera filters."""
    signature_key = "final_group_signature_" + prefix
    group_key = "final_groups_" + prefix
    previous = st.session_state.get(signature_key)
    changed = previous is not None and previous != signature
    if previous != signature or group_key not in st.session_state:
        st.session_state[group_key] = list(choices)
        st.session_state["final_camera_ids_" + prefix] = []
        st.session_state[signature_key] = signature
    return changed


def color_map(frame):
    return {g: group_color(g) for g in sorted(frame.group.unique())}


def camera_table(panel, cameras, expected):
    s = weighted_summary(panel, ["camera_id"])
    peak = weighted_summary(panel, ["camera_id", "hour"])
    if not peak.empty:
        peak = peak.loc[peak.groupby("camera_id").n_total.idxmax(), ["camera_id", "hour"]].rename(columns={"hour": "peak_hour"})
        s = s.merge(peak, on="camera_id", validate="one_to_one")
    s["coverage_pct"] = 100 * s.camera_hours / max(1, expected)
    return cameras.merge(s, on="camera_id", how="inner", validate="one_to_one")


def traffic_playback(m, camera_layer, heat_layer, frames):
    """Browser-side playback: no server reruns, one shared heat scale, 500 ms per hour."""
    control = MacroElement()
    control._template = Template(r"""
    {% macro script(this, kwargs) %}
    (function () {
      const map = {{ this.map_name }}, cameras = {{ this.camera_name }}, heat = {{ this.heat_name }};
      const frames = {{ this.frames | tojson }};
      let index = 0, timer = null;
      const control = {};
      control.mount = function () {
        const container = map.getContainer();
        container.style.height = 'calc(100% - 88px)';
        const box = L.DomUtil.create('div', 'traffic-hour-playback');
        box.style.cssText = 'height:88px;box-sizing:border-box;background:#111827;color:#f8fafc;padding:10px 16px;font:14px sans-serif';
        box.setAttribute('role', 'group'); box.setAttribute('aria-label', 'แถบเล่นเวลารายชั่วโมง');
        box.innerHTML = '<input aria-label="ชั่วโมงบนแผนที่" type="range" min="0" max="' + (frames.length-1) + '" value="0" step="1" style="display:block;width:100%;margin:0 0 10px;accent-color:#ef4444;cursor:pointer">' +
          '<div style="display:flex;align-items:center;gap:14px">' +
          '<button type="button" aria-label="เล่นอนิเมชันรายชั่วโมง" style="background:transparent;border:0;color:white;font-size:16px;cursor:pointer;min-width:76px;padding:4px">▶ เล่น</button>' +
          '<strong aria-live="off" style="font-variant-numeric:tabular-nums"></strong>' +
          '<span style="color:#cbd5e1">/ ' + frames[frames.length-1].label + '</span>' +
          '<small style="margin-left:auto;color:#cbd5e1">↻ วนซ้ำ · 1 ชั่วโมง / 0.5 วินาที</small></div>';
        L.DomEvent.disableClickPropagation(box); L.DomEvent.disableScrollPropagation(box);
        this.button = box.querySelector('button'); this.label = box.querySelector('strong'); this.slider = box.querySelector('input');
        this.button.onclick = () => {
          if (timer !== null) { clearInterval(timer); timer = null; this.button.textContent = '▶ เล่น'; this.button.setAttribute('aria-label','เล่นอนิเมชันรายชั่วโมง'); }
          else { timer = setInterval(() => render((index+1) % frames.length), 500); this.button.textContent = '❚❚ หยุด'; this.button.setAttribute('aria-label','หยุดอนิเมชันรายชั่วโมง'); }
        };
        this.slider.oninput = () => render(Number(this.slider.value));
        if (frames.length < 2) this.button.disabled = true;
        container.insertAdjacentElement('afterend', box);
        map.invalidateSize(false);
      };
      function render(next) {
        index = next; const frame = frames[index];
        heat.setLatLngs(frame.heat); cameras.clearLayers();
        frame.cameras.forEach(p => {
          L.circleMarker(p.position,{radius:11,fill:false,color:'#ffffff',weight:3,opacity:.95,interactive:false,pane:'final_cameras'}).addTo(cameras);
          L.circleMarker(p.position,{radius:9.5,fill:true,fillOpacity:1,color:'#172033',weight:2,fillColor:p.color,pane:'final_cameras'})
            .bindTooltip(p.tooltip).bindPopup(p.tooltip).addTo(cameras);
        });
        control.label.textContent = frame.label;
        control.slider.value = index;
      }
      control.mount(); render(0);
      window.addEventListener('pagehide', () => { if (timer !== null) clearInterval(timer); });
    })();
    {% endmacro %}
    """)
    control.map_name, control.camera_name, control.heat_name = m.get_name(), camera_layer.get_name(), heat_layer.get_name()
    control.frames = frames
    control.add_to(m)


def draw_map(cameras, panel, model, metric, vmax, options, context, tickets=None, group_mode=False):
    coords = cameras.dropna(subset=["latitude", "longitude"])
    if coords.empty:
        st.info("ไม่พบพิกัดสำหรับแผนที่")
        return
    # Top N never enters analytical tables, group fitting, or KPI calculations.
    diverging = options.get("map_diverging", False)
    points = (coords.assign(_map_rank=coords[metric].abs()).sort_values("_map_rank", ascending=False)
              if diverging else coords.sort_values(metric, ascending=False)).head(options["top_n"])
    m = folium.Map(location=[float(coords.latitude.mean()), float(coords.longitude.mean())],
                   zoom_start=11, tiles="OpenStreetMap", control_scale=True)
    if len(coords) > 1:
        m.fit_bounds([[float(coords.latitude.min()), float(coords.longitude.min())],
                      [float(coords.latitude.max()), float(coords.longitude.max())]])
    emphasize = options.get("emphasize_cameras", False)
    camera_pane = "final_cameras" if emphasize else "overlayPane"
    if emphasize:
        folium.map.CustomPane(camera_pane, z_index=450, pointer_events=True).add_to(m)
    cg = folium.FeatureGroup(name="กล้อง · สีตามกลุ่ม" if group_mode else "กล้อง · สีตามค่า", show=True)
    for row in points.itertuples():
        value = float(getattr(row, metric))
        fraction = np.clip(value / max(vmax, 1e-9), 0, 1)
        shade = f"#{int(239-220*fraction):02x}{int(246-170*fraction):02x}{int(255-80*fraction):02x}"
        if diverging:
            neutral = np.array([248, 250, 252])
            endpoint = np.array([220, 38, 38]) if value >= 0 else np.array([37, 99, 235])
            rgb = (neutral + (endpoint - neutral) * min(abs(value) / max(vmax, 1e-9), 1)).astype(int)
            shade = "#" + "".join(f"{v:02x}" for v in rgb)
        label = getattr(row, "group", "ไม่เข้ากลุ่ม")
        tip = (f"<b>กล้อง {html.escape(str(row.camera_id))}</b> · {html.escape(str(row.location))}"
               f"<br>กลุ่ม {label}<br>{html.escape(options['metric_label'])}: {value:.2f}"
               f"<br>เฟรม {row.frames:,.0f} · ครอบคลุม {row.coverage_pct:.1f}%"
               f"<br>ชั่วโมงสูงสุดของรถทั้งหมด {int(row.peak_hour):02d}:00")
        for field, detail_label in options.get("detail_fields", []):
            detail = getattr(row, field, None)
            if detail is not None and pd.notna(detail):
                rendered = f"{detail:.2f}" if isinstance(detail, (float, np.floating)) else str(detail)
                tip += "<br>" + html.escape(detail_label) + ": " + html.escape(rendered)
        if emphasize:
            folium.CircleMarker([row.latitude, row.longitude], radius=11, fill=False,
                                color="#ffffff", weight=3, opacity=.95, interactive=False,
                                pane=camera_pane).add_to(cg)
        folium.CircleMarker([row.latitude, row.longitude], radius=9.5 if emphasize else 7,
                            fill=True, fill_opacity=1 if emphasize else .9,
                            color="#172033" if emphasize else "#ffffff", weight=2 if emphasize else 1,
                            pane=camera_pane, fill_color=group_color(label) if group_mode and not diverging else shade,
                            tooltip=folium.Tooltip(tip), popup=folium.Popup(tip, max_width=350)).add_to(cg)
    cg.add_to(m)
    if not diverging:
        heat = folium.FeatureGroup(name="Heatmap รถ · ทุกกล้องในตัวกรอง", show=options.get("show_heat", False))
        heat_layer = HeatMap([[r.latitude, r.longitude, float(np.clip(float(getattr(r, metric)) / max(vmax, 1e-9), 0, 1))]
                 for r in coords.itertuples()], radius=options["heat_radius"], blur=20,
                min_opacity=options["opacity"], **({"gradient": options["heat_gradient"]} if options.get("heat_gradient") else {})).add_to(heat)
        heat.add_to(m)
        if options.get("hourly_frames"):
            traffic_playback(m, cg, heat_layer, options["hourly_frames"])
    if options["show_poi"] and not model["links"].empty:
        # Small POI squares sit below camera circles even when locations overlap.
        folium.map.CustomPane("final_pois", z_index=390, pointer_events=True).add_to(m)
        pois = model["links"]
        pois = pois[pois.camera_id.isin(points.camera_id)].drop_duplicates("osm_id")
        for category in options["poi_categories"]:
            layer = folium.FeatureGroup(name="POI · " + POI_NAMES[category], show=True)
            for row in pois[pois.category.eq(category)].itertuples():
                tip = html.escape(POI_NAMES[category] + " · " + str(row.name))
                folium.RegularPolygonMarker([row.latitude, row.longitude], number_of_sides=4,
                                            radius=3.2 if emphasize else 4, pane="final_pois",
                                            rotation=45, color=COLORS[list(POI_NAMES).index(category)],
                                            weight=.8 if emphasize else 3, opacity=.8 if emphasize else 1,
                                            fill=True, fill_opacity=.65 if emphasize else .75, tooltip=tip).add_to(layer)
            layer.add_to(m)
    if options["show_roads"]:
        path = ROOT / "external/osm_camera_pilot/road_sections_250m.geojson"
        if path.exists():
            geo = json.loads(path.read_text(encoding="utf-8"))
            geo["features"] = [f for f in geo["features"] if str(f["properties"].get("camera_id")) in set(points.camera_id)]
            folium.GeoJson(geo, name="ถนนที่เก็บในระยะ 250 ม.",
                           style_function=lambda _: {"color": "#64748b", "weight": 2, "opacity": .65}).add_to(m)
    env = options["environment"]
    if env != "ไม่แสดง":
        val, kind, color = (("precipitation", "weather", "#0284c7") if env == "ฝน" else
                            ("nitrogen_dioxide", "air", "#b45309") if env == "NO₂" else ("pm2_5", "air", "#7e22ce"))
        scale = options["rain_max"] if env == "ฝน" else options.get("no2_max", 1) if env == "NO₂" else options["pm_max"]
        gh = grid_hour(panel, val, kind)
        if not gh.empty:
            # Mean over the selected hours; daily rain sums belong to full-day data.
            g = gh.groupby([kind + "_lat", kind + "_lon"])[val].agg(["mean", "count"]).reset_index()
            layer = folium.FeatureGroup(name=f"{env} · จุดกริดโมเดล (เฉลี่ยช่วงที่เลือก)")
            for _, row in g.iterrows():
                folium.CircleMarker([row[kind + "_lat"], row[kind + "_lon"]], radius=16, color=color,
                                    fill=True, fill_opacity=.15 + .65 * row["mean"] / scale,
                                    tooltip=f"กริดโมเดล {env}: {row['mean']:.2f} " + ("มม./ชม." if env == "ฝน" else "µg/m³") +
                                            f" · {int(row['count'])} ชั่วโมง").add_to(layer)
            layer.add_to(m)
            m.fit_bounds([[min(coords.latitude.min(), g[kind + "_lat"].min()), min(coords.longitude.min(), g[kind + "_lon"].min())],
                          [max(coords.latitude.max(), g[kind + "_lat"].max()), max(coords.longitude.max(), g[kind + "_lon"].max())]])
        else:
            st.caption(f"ไม่มีข้อมูลกริด {env} ตามตัวกรอง จึงแสดงเฉพาะกล้อง")
    if options["show_tickets"] and tickets is not None and not tickets.empty:
        t = tickets.copy()
        t["primary"] = "other"
        for cat in reversed(list(CATS)):
            t.loc[boolean(t[cat]), "primary"] = cat
        for cat, name in CATS.items():
            layer = folium.FeatureGroup(name="ร้องเรียน · " + name, show=True)
            for row in t[t.primary.eq(cat)].dropna(subset=["latitude", "longitude"]).itertuples():
                folium.CircleMarker([row.latitude, row.longitude], radius=4, color=CAT_COLORS[cat], fill=True,
                                    tooltip=html.escape(f"{row.ticket_id} · {name} · {row.timestamp}"),
                                    popup=html.escape(str(row.description))).add_to(layer)
            layer.add_to(m)
    if diverging:
        legend = f"น้ำเงิน = ลด · ขาว = ใกล้ศูนย์ · แดง = เพิ่ม<br>{html.escape(options['metric_label'])}<br>−{vmax:.2f} → 0 → +{vmax:.2f}"
        legend += '<div style="height:9px;margin:4px 0;background:linear-gradient(to right,#2563eb,#f8fafc,#dc2626)"></div>'
    elif group_mode:
        legend = "<br>".join(f'<span style="color:{group_color(g)}">●</span> {g} · {(coords.group == g).sum()} กล้อง'
                             for g in sorted(coords.group.unique()))
    else:
        legend = f"สีอ่อน → เข้ม: 0 → {vmax:.2f}<br>{html.escape(options['metric_label'])}<br>เกินเพดานใช้สีเข้มสุด"
        legend += '<div style="height:9px;margin:4px 0;background:linear-gradient(to right,#eff6ff,#134caf)"></div>'
    if env != "ไม่แสดง":
        legend += f"<br>{env}: อ่อน → เข้ม 0 → {scale:.2f} " + ("มม./ชม." if env == "ฝน" else "µg/m³")
    if options["show_poi"]:
        legend += "<br><b>สี่เหลี่ยม · POI</b><br>" + "<br>".join(
            f'<span style="color:{COLORS[list(POI_NAMES).index(c)]}">■</span> {POI_NAMES[c]}' for c in options["poi_categories"])
    if options.get("show_heat"):
        legend += f"<br><b>Heatmap รถ</b>: 0 → {vmax:.2f}<br>{html.escape(options['metric_label'])}"
        legend += ('<div style="height:9px;background:linear-gradient(to right,#dbeafe,#93c5fd,#3b82f6,#1d4ed8,#172554)"></div>'
                   if options.get("heat_gradient") else '<div style="height:9px;background:linear-gradient(to right,blue,cyan,lime,yellow,red)"></div>')
    legend_bottom = 113 if options.get("hourly_frames") else 25
    box = (f'<div style="position:fixed;bottom:{legend_bottom}px;left:12px;z-index:9999;background:white;'
           'padding:10px;border:1px solid #ddd;border-radius:8px;font:12px sans-serif;max-height:240px;overflow-y:auto">' + legend + '</div>')
    m.get_root().html.add_child(folium.Element(box))
    folium.LayerControl(collapsed=False).add_to(m)
    if hasattr(st, "iframe"):
        st.iframe(m.get_root().render(), height=650, alt="แผนที่กล้อง CCTV และบริบทที่เลือก")
    else:
        components.html(m.get_root().render(), height=650)
    st.caption(f"แสดงจุด {len(points)}/{len(coords)} กล้อง · " +
               ("สีแสดงผลต่างรายกล้อง; Top N เลือกผลต่างขนาดมากที่สุด · " if diverging else "Heatmap และการวิเคราะห์ใช้ทุกกล้องในตัวกรอง · ") +
               "ชั้นฝน/PM2.5 เป็นจุดกริดโมเดล ไม่ใช่ค่าตรวจวัดที่กล้อง · © OpenStreetMap contributors")


def overview(panel, cams, data, model, metric, expected, vmax, options, context, tickets):
    describe("Overview · เห็นภาพรวมก่อนลงรายละเอียด", "ที่ไหนและเวลาใดพบรถมาก และมีบริบทอะไรอยู่รอบกล้อง?",
             "สีจุดแสดงค่าต่อเฟรม เปิดชั้นข้อมูลที่มุมขวาของแผนที่ แล้วเลือกวัน/ชั่วโมงเพื่อสำรวจ")
    cols = st.columns(4)
    cols[0].metric("กล้องที่มีข้อมูล", f"{panel.camera_id.nunique():,}")
    cols[1].metric("เฟรม", f"{panel.frames.sum():,.0f}")
    denominator = len(context["eligible_ids"]) * expected
    cols[2].metric("คู่กล้อง–ชั่วโมง", f"{len(panel)/max(1,denominator):.1%}", help="คู่ที่พบ / กล้องในตัวกรอง × วันและชั่วโมงที่เลือก")
    cols[3].metric(options["metric_label"], f"{np.average(panel[metric], weights=panel.frames):.2f}")
    draw_map(cams, panel, model, metric, vmax, options, context, tickets)
    left, right = st.columns([2, 1])
    with left:
        h = weighted_summary(panel, ["hour"])
        chart(px.line(h, x="hour", y=metric, markers=True, title="รูปแบบรายชั่วโมง · ถ่วงจำนวนเฟรม",
                      labels={"hour": "ชั่วโมง", metric: options["metric_label"]}))
    with right:
        mix = (panel[VEHICLES].multiply(panel.frames, axis=0)).sum()
        chart(px.pie(names=[CLASS_NAMES[c] for c in VEHICLES], values=mix, hole=.55,
                     color=[CLASS_NAMES[c] for c in VEHICLES], color_discrete_map=CLASS_COLORS, title="สัดส่วนการตรวจพบรถ"))
    st.caption("รถคันเดิมอาจปรากฏหลายเฟรม ตัวเลขนี้ไม่ใช่จำนวนรถไม่ซ้ำคันหรืออัตราการไหล")
    with st.expander("ตารางรายกล้องและความครอบคลุม"):
        table(cams.drop(columns=[c for c in ("ip_address",) if c in cams]), "overview", context)
    with st.expander("แหล่งข้อมูล วิธีเชื่อม และข้อจำกัด", expanded=False):
        sources = pd.DataFrame([
            ["CCTV / YOLO", "กล้อง–ชั่วโมง", len(data["panel"]), "camera_id + slot_hour", "จำนวนที่มองเห็นต่อเฟรม ไม่ใช่รถติดหรือ flow"],
            ["OpenStreetMap", "สถานที่ / ถนน", len(model["links"].drop_duplicates("osm_id")) if not model["links"].empty else 0,
             "ระยะ Haversine / ถนน 250 ม.", "OSM เก็บ ธ.ค. 2026 ต่างจากภาพ ส.ค. 2026; ความครบถ้วนไม่เท่ากัน"],
            ["Open-Meteo weather", "กริด–ชั่วโมง", len(data["weather"]), "กล้องที่ผูกกริด + เวลา", "ฝนเลื่อน -1 ชั่วโมง; ค่าฝนสุดช่วงอาจขาด"],
            ["Open-Meteo air / CAMS", "กริด–ชั่วโมง", len(data["air"]), "กล้องที่ผูกกริด + เวลา", "หลายกล้องใช้กริดเดียวกัน ไม่ใช่สถานีวัดรายกล้อง"],
            ["Traffy Fondue", "ticket", len(data["tickets"]), "กล้องใกล้สุด ≤500 ม. + เวลาแจ้ง", "เวลาแจ้งอาจต่างจากเวลาเกิดเหตุ; หลายประเภทต่อเคส"],
        ], columns=["แหล่ง", "หน่วย", "แถว/สถานที่", "วิธีเชื่อม", "ข้อจำกัด"])
        st.dataframe(sources, hide_index=True, width="stretch")
        st.markdown("[OpenStreetMap](https://www.openstreetmap.org/copyright) · "
                    "[Open-Meteo Weather](https://open-meteo.com/en/docs/historical-weather-api) · "
                    "[Open-Meteo Air](https://open-meteo.com/en/docs/air-quality-api) · "
                    "[Traffy Fondue](https://www.traffy.in.th/)")


def clustering(panel, cams, all_cams, model, metric, vmax, options, context, tickets):
    describe("Clustering · กลุ่มตามสถานที่รอบกล้อง", "กล้องใดอยู่ใกล้สำนักงาน โรงเรียน หรือสถานที่แบบเดียวกัน?",
             "สีแยกกลุ่มตาม POI 7 ประเภท ชื่อกลุ่มบอกสถานที่ที่เด่นเมื่อเทียบกับกล้องทั้งหมด")
    st.info("ใช้เฉพาะสถานีรถไฟ/รถไฟฟ้า โรงเรียน/วิทยาลัย มหาวิทยาลัย โรงพยาบาล ตลาด ห้าง และสำนักงาน "
            "ภายในรัศมีที่เลือก ไม่ใช้ป้ายรถเมล์ ไฟจราจร หรือข้อมูลรถในการแบ่งกลุ่ม")
    st.caption(model["edge"])
    diag = model["poi_diag"]
    actual = model["poi_k"]
    counters = st.columns(3)
    counters[0].metric("จำนวนกลุ่มที่จัดได้จริง (K)", actual)
    counters[1].metric("กลุ่มที่มีข้อมูลตามตัวกรอง", cams.loc[cams.group.ne("ไม่เข้ากลุ่ม"), "group"].nunique())
    counters[2].metric("กล้องในรายงาน", len(cams))
    draw_map(cams, panel, model, metric, vmax, dict(options, emphasize_cameras=True), context, tickets, group_mode=True)
    st.caption("วงกลมใหญ่ขอบขาว–เข้ม = กล้อง แยกสีตามกลุ่ม · สี่เหลี่ยมเล็ก = POI แยกสีตามประเภท "
               "ชี้สี่เหลี่ยมเพื่อดูชื่อสถานที่ และเปิด/ปิดแต่ละประเภทได้จากรายการเลเยอร์บนแผนที่")
    a, b = st.columns(2)
    with a:
        chart(px.line(diag, x="K", y="inertia", markers=True, title=f"Elbow · ใช้จริง K={actual}")) if not diag.empty else st.info("ไม่มีฟีเจอร์ให้จัดกลุ่ม")
    with b:
        chart(px.line(diag, x="K", y="silhouette", markers=True, title="Silhouette · สูงหมายถึงกลุ่มแยกชัดขึ้น")) if not diag.empty else None
    if not model["counts"].empty:
        features = model["counts"].copy()
        features["group"] = all_cams.set_index("camera_id").group.reindex(features.index)
        features = features.loc[features.index.isin(cams.camera_id)]
        profile = features.groupby("group").mean().rename(columns={"poi_count_" + c: name for c, name in POI_NAMES.items()})
        if not profile.empty:
            z = model["counts"].astype(float)
            z = (z - z.mean()) / z.std(ddof=0).replace(0, 1)
            z["group"] = all_cams.set_index("camera_id").group.reindex(z.index)
            z = z.loc[z.index.isin(cams.camera_id)].groupby("group").mean()
            chart(px.imshow(z.rename(columns={"poi_count_" + c: name for c, name in POI_NAMES.items()}),
                            color_continuous_scale="RdBu_r", color_continuous_midpoint=0,
                            title="POI สูง/ต่ำกว่าภาพรวม · ค่ามาตรฐาน", aspect="auto"))
            profile.insert(0, "จำนวนกล้อง", features.groupby("group").size())
            table(profile.reset_index(), "poi_profiles", context)
            st.caption("ตารางเป็นจำนวน POI เฉลี่ยจริงต่อกล้อง; กราฟด้านบนใช้ค่ามาตรฐาน จึงตอบคนละมุม")
    st.caption("ชื่อ ‘ใกล้…’ หมายถึงมี POI ประเภทนั้นหนาแน่นกว่าภาพรวมในรัศมีที่เลือก "
               "ไม่ใช่การรับรองระยะใกล้ที่สุด กลุ่มผสมอาจมีชื่อสองประเภท และชื่ออาจซ้ำกันเมื่อเพิ่ม K")
    st.caption("ชื่อเลือกจากค่าเฉลี่ยมาตรฐานที่สูงกว่า 0.25; เพิ่มประเภทที่สองเมื่อเด่นอย่างน้อยครึ่งหนึ่งของประเภทแรก "
               "หากไม่มีประเภทเด่น ใช้ชื่อพื้นที่ผสม/สถานที่โดยรวมเบาบาง · StandardScaler → K-means · seed=42, n_init=20")


def enriched_profile(panel, cams, model, metric, tickets):
    """Readable comparison table, with a denominator stated for each context."""
    profile = group_profile(panel, metric).set_index("group")
    profile["coverage_pct"] = cams.groupby("group").coverage_pct.mean()
    hourly = weighted_summary(panel, ["group", "camera_id", "hour"]).groupby(["group", "hour"])[metric].mean().reset_index()
    peaks = hourly.loc[hourly.groupby("group")[metric].idxmax()].set_index("group")
    profile["peak_hour"] = peaks.hour
    if not model["counts"].empty:
        pois = cams[["camera_id", "group"]].merge(model["counts"], left_on="camera_id", right_index=True, how="left")
        poi_cols = list(model["counts"].columns)
        p = pois.groupby("group")[poi_cols].mean().rename(columns={"poi_count_" + c: "POI เฉลี่ย/กล้อง · " + label for c, label in POI_NAMES.items()})
        profile = profile.join(p)
    for group, subset in panel.groupby("group"):
        for val, kind, title in [("precipitation", "weather", "ฝนเฉลี่ยกริด (มม./ชม.)"), ("pm2_5", "air", "PM2.5 เฉลี่ยกริด (µg/m³)")]:
            gh = grid_hour(subset, val, kind)
            profile.loc[group, title] = gh[val].mean() if not gh.empty else np.nan
    profile["เคสใกล้กล้องไม่ซ้ำ"] = 0
    if not tickets.empty:
        counts = tickets.merge(cams[["camera_id", "group"]], left_on="nearest_camera_id", right_on="camera_id", validate="many_to_one").groupby("group").ticket_id.nunique()
        profile["เคสใกล้กล้องไม่ซ้ำ"] = counts.reindex(profile.index, fill_value=0)
    return profile.reset_index()


def compare(panel, cams, model, metric, options, context, tickets):
    describe("Group Comparison · เปรียบเทียบพฤติกรรม", "กลุ่มใดพบรถมากช่วงเช้า/เย็น และมีรถประเภทใดเด่น?",
             "เฉลี่ยรายกล้องก่อนรวมกลุ่ม ทุกกล้องมีน้ำหนักเท่ากัน; ดู Box plot เพื่อไม่ให้ค่าเฉลี่ยซ่อนความต่าง")
    map_mode = st.radio("สีแผนที่เปรียบเทียบกลุ่ม", ["กลุ่มสถานที่", "ค่ารถ"], horizontal=True, key="final_compare_map_mode")
    draw_map(cams, panel, model, metric, float(cams[metric].max()) or 1, options, context, tickets,
             group_mode=map_mode == "กลุ่มสถานที่")
    per_hour = weighted_summary(panel, ["group", "camera_id", "hour"])
    h = per_hour.groupby(["group", "hour"], as_index=False)[metric].mean()
    chart(px.line(h, x="hour", y=metric, color="group", markers=True, color_discrete_map=color_map(panel),
                  labels={metric: options["metric_label"], "hour": "ชั่วโมง"}, title="รูปแบบรถรายกลุ่ม"))
    matrix = h.pivot(index="group", columns="hour", values=metric)
    chart(px.imshow(matrix, aspect="auto", color_continuous_scale="Blues", title="กลุ่ม × ชั่วโมง · ค่าต่อเฟรม"))
    profile = group_profile(panel, metric)
    mix = profile.melt(id_vars="group", value_vars=[c + "_share" for c in VEHICLES], var_name="ประเภท", value_name="สัดส่วน")
    mix["ประเภท"] = mix["ประเภท"].map({c + "_share": n for c, n in CLASS_NAMES.items()})
    chart(px.bar(mix, x="group", y="สัดส่วน", color="ประเภท", color_discrete_map=CLASS_COLORS,
                 title="สัดส่วนประเภทรถ · เฉลี่ยรายกล้อง"))
    per_camera = weighted_summary(panel, ["group", "camera_id"])
    chart(px.box(per_camera, x="group", y=metric, color="group", points="all", hover_data=["camera_id"],
                 color_discrete_map=color_map(panel), labels={metric: options["metric_label"]}, title="การกระจายค่ารายกล้อง"))
    table(enriched_profile(panel, cams, model, metric, tickets), "group_comparison", context)
    st.caption("บริบทฝน/PM2.5 เฉลี่ยกริด–ชั่วโมงที่ไม่ซ้ำในแต่ละกลุ่ม; เคสนับครั้งเดียวที่กล้องใกล้สุด; POI เป็นจำนวนเฉลี่ยต่อกล้อง")


def environment_comparison(panel, metric, options, threshold, context):
    st.subheader("ฝนตกเทียบช่วงแห้ง")
    st.caption(f"ฝน ≥{threshold:g} มม./ชม. เทียบค่าเฉลี่ยถ่วงเฟรมของช่วงแห้งที่กล้อง ชั่วโมง และประเภทวันเดียวกัน")
    pairs = rain_pairs(panel, metric, threshold)
    enough = len(pairs) >= 20 and pairs.camera_id.nunique() >= 5 if not pairs.empty else False
    if enough:
        diffs = pairs.groupby("camera_id").difference.mean()
        st.metric("ผลต่างเฉลี่ยรายกล้อง · ฝน − แห้ง", f"{diffs.mean():+.2f}", help="ความต่างเชิงสำรวจ ไม่ใช่ผลเชิงสาเหตุ")
        chart(px.box(pairs, x="group", y="difference", color="group", points="all", color_discrete_map=color_map(panel),
                     hover_data=["camera_id", "slot_hour"], title="ผลต่างจากช่วงแห้งที่เทียบได้"))
    else:
        st.info(f"หลักฐานยังไม่พอ: มีคู่เทียบ {len(pairs)} ชั่วโมง จาก {pairs.camera_id.nunique() if not pairs.empty else 0} กล้อง ต้องมี ≥20 ชั่วโมง และ ≥5 กล้อง")
    with st.expander("หลักฐานคู่เทียบฝน–แห้ง"):
        table(pairs[[c for c in ["camera_id", "group", "slot_hour", "precipitation", metric, "dry_baseline", "difference"] if c in pairs]], "rain_pairs", context)
    air_comparison(panel, metric, options, context)


def air_comparison(panel, metric, options, context, cams=None, model=None, vmax=None):
    st.subheader("รถกับคุณภาพอากาศ")
    pollutant = st.selectbox("มลพิษ", ["PM2.5", "NO₂"], key="final_pollutant")
    value = "pm2_5" if pollutant == "PM2.5" else "nitrogen_dioxide"
    if cams is not None and model is not None:
        draw_map(cams, panel, model, metric, vmax or float(cams[metric].max()) or 1,
                 dict(options, environment=pollutant, emphasize_cameras=True), context, group_mode=True)
        st.caption("วงกลมใหญ่โปร่งเป็นกริดโมเดลมลพิษ ส่วนจุดขอบเข้มเป็นกล้อง สีของกล้องบอกกลุ่มสถานที่ "
                   "ข้อมูลกริดเดียวกันไม่ใช่การวัดแยกรายกล้อง")
    gh = grid_hour(panel, value, "air")
    if gh.empty:
        st.info("ไม่มีข้อมูลกริดคุณภาพอากาศในช่วงนี้")
        return
    air_hour = gh.groupby("slot_hour", as_index=False)[value].mean()
    traffic = weighted_summary(panel, ["camera_id", "slot_hour"]).groupby("slot_hour", as_index=False)[metric].mean()
    joined = traffic.merge(air_hour, on="slot_hour", validate="one_to_one")
    st.caption(f"เฉลี่ยกริดไม่ซ้ำ {gh[['air_lat','air_lon']].drop_duplicates().shape[0]} กริด · รถเฉลี่ยรายกล้อง · มลพิษหน่วย µg/m³")
    if len(joined) >= 3 and joined[metric].nunique() > 1 and joined[value].nunique() > 1:
        rho = joined[[metric, value]].corr(method="spearman").iloc[0, 1]
        st.write(f"ความสัมพันธ์ Spearman ρ = **{rho:.2f}** จาก {len(joined)} ชั่วโมง (เชิงสำรวจ; ชั่วโมงต่อเนื่องกันไม่เป็นอิสระ)")
        chart(px.scatter(joined, x=metric, y=value, hover_data=["slot_hour"],
                         labels={metric: options["metric_label"], value: pollutant + " (µg/m³)"}, title="รถและมลพิษในชั่วโมงเดียวกัน"))
    else:
        st.info("ข้อมูลน้อยหรือค่าไม่เปลี่ยน จึงยังคำนวณความสัมพันธ์ไม่ได้")
    z = joined.set_index("slot_hour")[[metric, value]]
    z = (z - z.mean()) / z.std(ddof=0).replace(0, np.nan)
    chart(px.line(z, title="รูปแบบตามเวลา · ปรับมาตรฐานเพื่อเทียบแนวโน้ม", labels={"value": "ค่ามาตรฐาน (z-score)"}))
    with st.expander("ตารางรถ–อากาศรายชั่วโมง"):
        table(joined, "air_hourly", context)


def context_explorer(panel, cams, model, metric, vmax, options, context, tickets, threshold):
    describe("Context Explorer · เชื่อมข้อมูลเพื่อหาคำอธิบาย", "สภาพอากาศ มลพิษ และเรื่องร้องเรียนสัมพันธ์กับรูปแบบรถอย่างไร?",
             "ดูจำนวนตัวอย่างและตารางหลักฐานควบคู่กัน ความสัมพันธ์ที่เห็นยังไม่พิสูจน์เหตุและผล")
    environment_comparison(panel, metric, options, threshold, context)
    st.subheader("เรื่องร้องเรียนรอบกล้อง")
    if tickets.empty:
        st.info("ไม่พบเคสร้องเรียนภายใน 500 ม. ตามตัวกรอง")
        return
    cols = st.columns(5)
    cols[0].metric("เคสไม่ซ้ำทั้งหมด", f"{len(tickets):,}")
    for col, (cat, name) in zip(cols[1:], CATS.items()):
        col.metric(name, f"{boolean(tickets[cat]).sum():,}")
    st.caption("ยอดประเภทอาจรวมเกินยอดเคส เพราะหนึ่งเคสมีหลายประเภท; แผนที่เลือกประเภทหลักตามลำดับ จราจร → ถนน → น้ำท่วม → ทางเท้า")
    opts = dict(options, show_tickets=True)
    draw_map(cams, panel, model, metric, vmax, opts, context, tickets, group_mode=True)
    counts = tickets.groupby("nearest_camera_id").size().rename("complaints").reset_index().rename(columns={"nearest_camera_id": "camera_id"})
    scatter = cams.merge(counts, on="camera_id", how="left")
    scatter["complaints"] = scatter.complaints.fillna(0)
    chart(px.scatter(scatter, x=metric, y="complaints", color="group", hover_data=["camera_id", "location"],
                     color_discrete_map=color_map(panel), title="รถเฉลี่ยกับจำนวนเคสใกล้กล้อง", labels={metric: options["metric_label"]}))
    table(tickets[[c for c in ["ticket_id", "timestamp", "nearest_camera_id", "dist_to_camera_m", "categories", "state", "description"] if c in tickets]], "complaints", context)


@st.cache_data(show_spinner=False)
def sample_frames(root, revision):
    path = Path(root) / "output/detections/image_counts.csv"
    if not path.exists():
        return pd.DataFrame()
    frames = pd.read_csv(path, usecols=["camera_id", "timestamp", "rel_path", "valid"], dtype={"camera_id": str})
    frames = frames[boolean(frames.valid)].copy()
    frames["timestamp"] = pd.to_datetime(frames.timestamp, errors="coerce")
    return frames


def findings(panel, cams, model, metric, vmax, options, context, tickets, threshold):
    describe("Findings & Camera Detail · จากข้อค้นพบสู่หลักฐาน", "ข้อค้นพบใดเด่น และควรเปิดดูกล้องไหนต่อ?",
             "ทุกข้อสร้างจากตัวเลขในตัวกรองปัจจุบัน เลือกข้อค้นพบเพื่อเปิดตารางรองรับ")
    draw_map(cams, panel, model, metric, vmax, dict(options, show_heat=True, emphasize_cameras=True), context, tickets, group_mode=True)
    st.caption("แผนที่รวมกล้องและระดับรถที่ใช้สรุปข้อค้นพบ เลือกกลุ่มหรือกล้องด้านซ้ายเพื่อเจาะพื้นที่ แล้วดูหลักฐานด้านล่าง")
    evidence = {}
    profile = group_profile(panel, metric)
    leader = profile.loc[profile[metric].idxmax()]
    title = f"{leader['group']} มี {options['metric_label']} สูงสุดที่ {leader[metric]:.2f}"
    evidence[title] = profile
    h = weighted_summary(panel, ["hour"])
    peak = h.loc[h[metric].idxmax()]
    evidence[f"ชั่วโมง {int(peak.hour):02d}:00 พบ {options['metric_label']} สูงสุด {peak[metric]:.2f}"] = h
    moto = profile.dropna(subset=["n_motorcycle_share"])
    if not moto.empty:
        row = moto.loc[moto.n_motorcycle_share.idxmax()]
        evidence[f"{row['group']} มีสัดส่วนมอเตอร์ไซค์สูงสุด {row.n_motorcycle_share:.1%}"] = moto
    wet = rain_pairs(panel, metric, threshold)
    if len(wet) >= 20 and wet.camera_id.nunique() >= 5:
        delta = wet.groupby("camera_id").difference.mean().mean()
        evidence[f"ช่วงฝนมีผลต่าง {options['metric_label']} {delta:+.2f} จากคู่เทียบ {len(wet)} ชั่วโมง / {wet.camera_id.nunique()} กล้อง"] = wet[["camera_id", "slot_hour", "dry_baseline", metric, "difference"]]
    if not tickets.empty:
        counts = tickets.groupby("nearest_camera_id").size().sort_values(ascending=False)
        evidence[f"กล้อง {counts.index[0]} มีเคสใกล้กล้องสูงสุด {counts.iloc[0]:,} เคส"] = counts.rename("complaints").reset_index()
    for i, title in enumerate(evidence, 1):
        st.markdown(f"**{i}. {title}**")
    st.caption(f"ฐานข้อมูลที่เลือก: {panel.camera_id.nunique()} กล้อง · {len(panel):,} กล้อง–ชั่วโมง · {panel.frames.sum():,.0f} เฟรม · ข้อสูงสุดอาจมีค่าเสมอกัน ดูตารางประกอบ")
    chosen = st.selectbox("ดูหลักฐานของข้อค้นพบ", list(evidence), key="final_evidence")
    table(evidence[chosen], "finding_evidence", context)
    st.subheader("เลือกกล้องที่ต้องการตรวจต่อ")
    rank = st.selectbox("เรียงตารางกล้องตาม", [metric, "coverage_pct", "n_motorcycle_share"], key="final_rank")
    ranked = cams.sort_values(rank, ascending=False)
    table(ranked[[c for c in ["camera_id", "location", "group", metric, "frames", "coverage_pct", "peak_hour", *[v + "_share" for v in VEHICLES]] if c in ranked]], "ranked_cameras", context)
    labels = cams.set_index("camera_id").location.to_dict()
    selected = st.selectbox("กล้อง", list(ranked.camera_id), format_func=lambda x: f"{x} · {labels.get(x, '')}", key="final_detail_camera")
    p = panel[panel.camera_id.eq(selected)]
    by_hour = weighted_summary(p, ["slot_hour"])
    chart(px.line(by_hour, x="slot_hour", y=metric, markers=True, labels={metric: options["metric_label"]}, title=f"กล้อง {selected} · รายชั่วโมงจริง"))
    image_path = ROOT / "output/detections/image_counts.csv"
    frames = sample_frames(str(ROOT), image_path.stat().st_mtime_ns if image_path.exists() else None)
    if not frames.empty:
        frames = frames[frames.camera_id.eq(selected) & frames.timestamp.dt.floor("h").isin(p.slot_hour)].sort_values("timestamp")
        available = []
        for row in frames.itertuples():
            path = C.IMAGE_DIR / row.rel_path
            # CSV references are untrusted relative paths: do not render outside IMAGE_DIR.
            if path.resolve().is_relative_to(C.IMAGE_DIR.resolve()) and path.is_file():
                available.append((path, row.timestamp))
            if len(available) >= 3:
                break
        if available:
            for col, (path, timestamp) in zip(st.columns(len(available)), available):
                col.image(str(path), caption=str(timestamp), width="stretch")
        else:
            st.info("มีผลตรวจจับ แต่ไม่พบไฟล์ภาพต้นฉบับในเครื่อง")
    else:
        st.info("ไม่มีดัชนีภาพตัวอย่าง")


def main():
    st.set_page_config(page_title="Final · Bangkok CCTV", page_icon="🧭", layout="wide")
    st.title("Final · เข้าใจพื้นที่และพฤติกรรมรถ")
    st.caption("ภาพรวม → จัดกลุ่ม → เปรียบเทียบ → เชื่อมบริบท → เปิดหลักฐาน | ข้อมูลช่วงศึกษา ไม่ใช่ข้อมูลสด")
    revision = revisions()
    try:
        data = cached_data(str(ROOT), revision)
    except (OSError, ValueError, KeyError) as exc:
        st.error(f"เตรียมข้อมูล Final ไม่สำเร็จ: {exc}")
        st.info("ต้องมี cctv_info.csv และ external/panel_camera_hour.csv ที่โครงสร้างตรงกับ pipeline")
        return
    if data["panel"].empty:
        st.info("ไม่มีข้อมูลรถในช่วงศึกษาที่กำหนด")
        return
    if st.session_state.get("final_page") not in (None, *PAGES):
        st.session_state["final_page"] = PAGES[0]
    page_tabs = st.tabs(PAGES, key="final_page", on_change="rerun")
    active_tab = next((tab for tab in page_tabs if tab.open), page_tabs[0])
    page = st.session_state["final_page"]
    # Retain user choices when their page-specific widgets are temporarily hidden.
    visible_keys = {"final_radius": page == PAGES[1], "final_kp": page == PAGES[1],
                    "final_hours": page != PAGES[3], "final_daytype": page != PAGES[5],
                    "final_metric": page not in (PAGES[1], PAGES[3]), "final_topn": page != PAGES[3],
                    "final_heat_radius": page not in (PAGES[3], PAGES[4], PAGES[5]),
                    "final_opacity": page not in (PAGES[3], PAGES[4], PAGES[5]),
                    "final_show_poi_clustering": page == PAGES[1], "final_show_poi": page not in (PAGES[1], PAGES[3]),
                    "final_poi_cats": page != PAGES[3] and st.session_state.get("final_show_poi_clustering" if page == PAGES[1] else "final_show_poi", page == PAGES[1]),
                    "final_roads": page != PAGES[3], "final_tickets": page in (PAGES[0], PAGES[2], PAGES[8]),
                    "final_environment": page == PAGES[0], "final_rain_threshold": page in (PAGES[4], PAGES[8])}
    for key, visible in visible_keys.items():
        if not visible and key in st.session_state:
            st.session_state[key] = st.session_state[key]
    # Traffic controls may disappear temporarily with invalid period boundaries.
    for key in ("final_traffic_map_mode", "final_traffic_map_period"):
        if key in st.session_state and (page != PAGES[2] or len(set(st.session_state.get("final_traffic_periods", (10, 15)))) < 2):
            st.session_state[key] = st.session_state[key]
    st.sidebar.header("ตัวเลือก · " + page.split(" · ", 1)[1])
    radius = st.session_state.get("final_radius", 500)
    k_p = st.session_state.get("final_kp", "อัตโนมัติ (Elbow)")
    if page == PAGES[1]:
        with st.sidebar.expander("ตั้งค่าการจัดกลุ่มตามสถานที่", expanded=True):
            radius = st.slider("รัศมี POI (เมตร)", 500, 2000, 500, 100, key="final_radius")
            k_p = st.selectbox("K ของ POI", ["อัตโนมัติ (Elbow)"] + list(range(2, 11)), key="final_kp")
            st.caption("ใช้ POI 7 ประเภท ไม่รวมป้ายรถเมล์และไฟจราจร")
            st.caption("เปลี่ยนค่าแล้วจัดกลุ่มใหม่ เลขและสีอาจเปลี่ยน; K จริงจำกัดด้วยจำนวนรูปแบบฟีเจอร์")
    try:
        model = cached_models(str(ROOT), revision, radius, None if isinstance(k_p, str) else k_p)
    except (OSError, ValueError, KeyError) as exc:
        st.error(f"เตรียมกลุ่มไม่สำเร็จ: {exc}")
        return
    cams = data["cameras"].copy()
    cams["group"] = cams.camera_id.map(model["poi"]).apply(lambda v: group_name(v, model["names"]))
    start, end = pd.Timestamp(C.STUDY_START).date(), pd.Timestamp(C.STUDY_END).date()
    dates = st.sidebar.date_input("ช่วงวันที่รายงาน", (start, end), min_value=start, max_value=end, key="final_dates")
    if not isinstance(dates, (tuple, list)):
        dates = (dates, dates)
    if len(dates) != 2:
        st.info("เลือกวันสิ้นสุดให้ครบก่อน")
        return
    hours = st.sidebar.slider("ช่วงชั่วโมงรายงาน", 6, 20, (6, 20), key="final_hours") if page != PAGES[3] else (6, 20)
    day_type = st.sidebar.selectbox("ประเภทวัน", ["ทั้งหมด", "วันธรรมดา", "เสาร์–อาทิตย์"], key="final_daytype") if page != PAGES[5] else "ทั้งหมด"
    metric_label = st.sidebar.selectbox("ตัวชี้วัด", list(METRICS), key="final_metric") if page not in (PAGES[1], PAGES[3]) else list(METRICS)[0]
    metric = METRICS[metric_label]
    group_choices = sorted(cams.group.unique())
    # Cluster numbers acquire a new meaning after each fit. Reset both the old
    # group subset and explicit camera subset before creating their widgets.
    labels = model["poi"]
    signature = (radius, k_p, tuple(POI_NAMES),
                 tuple((str(camera), int(label)) for camera, label in labels.items()))
    changed = sync_cluster_filters("P", signature, group_choices)
    if changed:
        st.sidebar.info("จัดกลุ่มใหม่แล้ว: เลือกทุกกลุ่มใหม่ และล้างตัวกรองเจาะจงกล้องให้แล้ว")
    st.sidebar.caption(f"จัดกลุ่มตามสถานที่ · K ที่ใช้จริง = {model['poi_k']}")
    groups = st.sidebar.multiselect("กลุ่มที่รายงาน", group_choices, key="final_groups_P")
    eligible_cams = cams[cams.group.isin(groups)]
    camera_choices = list(eligible_cams.camera_id)
    ids = st.sidebar.multiselect("เจาะจงกล้อง · เว้นว่าง = ทุกกล้องในกลุ่ม", camera_choices, key="final_camera_ids_P")
    eligible_ids = ids or camera_choices
    report_day_type = "ทั้งหมด" if page == PAGES[5] else day_type
    panel = filter_panel(data["panel"], dates, hours, report_day_type, eligible_ids)
    panel = panel.merge(cams[["camera_id", "group"]], on="camera_id", validate="many_to_one")
    if panel.empty and page != PAGES[3]:
        st.info("ไม่มีข้อมูลตามตัวกรอง ลองเพิ่มกลุ่ม วัน หรือช่วงเวลา")
        return
    days = pd.date_range(dates[0], dates[1])
    if report_day_type == "วันธรรมดา":
        days = days[days.dayofweek < 5]
    elif report_day_type == "เสาร์–อาทิตย์":
        days = days[days.dayofweek >= 5]
    expected = len(days) * (hours[1] - hours[0] + 1)
    cam_stats = camera_table(panel, eligible_cams, expected)
    tickets = select_tickets(data["tickets"], dates, hours, day_type, eligible_ids)
    context = {"dates": str(dates), "hours": str(hours), "day_type": report_day_type, "metric": metric,
               "expected_days": len(days), "hour_start": hours[0], "hour_end": hours[1],
               "groups": ",".join(groups), "eligible_ids": ",".join(eligible_ids), "poi_radius_m": radius,
               "K_POI": model["poi_k"], "cluster_features": ",".join(POI_NAMES)}
    # Context is exportable; denominator uses the list, not the serialized ID string.
    context["eligible_ids"] = eligible_ids
    options = {"metric_label": metric_label, "emphasize_cameras": True,
               "rain_max": float(data["panel"].precipitation.max()) if "precipitation" in data["panel"] else 1.,
               "pm_max": float(data["panel"].pm2_5.max()) if "pm2_5" in data["panel"] else 1.,
               "no2_max": float(data["panel"].nitrogen_dioxide.max()) if "nitrogen_dioxide" in data["panel"] else 1.}
    options["rain_max"] = options["rain_max"] if np.isfinite(options["rain_max"]) and options["rain_max"] > 0 else 1.
    options["pm_max"] = options["pm_max"] if np.isfinite(options["pm_max"]) and options["pm_max"] > 0 else 1.
    options["no2_max"] = options["no2_max"] if np.isfinite(options["no2_max"]) and options["no2_max"] > 0 else 1.
    options.update(top_n=max(1, len(cam_stats)), heat_radius=40, opacity=.4, show_poi=False,
                   poi_categories=list(POI_NAMES), show_roads=False, show_tickets=False, environment="ไม่แสดง")
    if "final_topn" in st.session_state and not 1 <= st.session_state["final_topn"] <= max(1, len(cam_stats)):
        st.session_state["final_topn"] = max(1, min(st.session_state["final_topn"], max(1, len(cam_stats))))
    if page != PAGES[3]:
        with st.sidebar.expander("แผนที่ · เปลี่ยนเฉพาะการแสดงผล"):
            options["top_n"] = st.slider("Top N จุดกล้อง", 1, len(cam_stats), None if "final_topn" in st.session_state else len(cam_stats), key="final_topn") if len(cam_stats) > 1 else 1
            if page not in (PAGES[4], PAGES[5]):
                options["heat_radius"] = st.slider("รัศมี Heatmap (px)", 10, 100, 40, key="final_heat_radius")
                options["opacity"] = st.slider("ความทึบ Heatmap", .05, 1., .4, .05, key="final_opacity")
            options["show_poi"] = st.checkbox("แสดง POI", value=page == PAGES[1],
                                              key="final_show_poi_clustering" if page == PAGES[1] else "final_show_poi")
            if options["show_poi"]:
                options["poi_categories"] = st.multiselect("ประเภท POI บนแผนที่", list(POI_NAMES), default=list(POI_NAMES), format_func=POI_NAMES.get, key="final_poi_cats")
            options["show_roads"] = st.checkbox("แสดงถนน", False, key="final_roads")
            if page in (PAGES[0], PAGES[2], PAGES[8]):
                options["show_tickets"] = st.checkbox("แสดงเรื่องร้องเรียน", False, key="final_tickets")
            if page == PAGES[0]:
                options["environment"] = st.radio("พื้นหลังสิ่งแวดล้อม", ["ไม่แสดง", "ฝน", "PM2.5"], key="final_environment")
    threshold = st.session_state.get("final_rain_threshold", .5)
    if page in (PAGES[4], PAGES[8]):
        with st.sidebar.expander("การเทียบฝน"):
            threshold = st.slider("เกณฑ์ฝนตก (มม./ชม.)", .1, 10., .5, .1, key="final_rain_threshold")
    context["rain_threshold_mm"] = threshold
    st.sidebar.caption(f"{panel.camera_id.nunique()} กล้อง · {len(panel):,} กล้อง–ชั่วโมง · {panel.frames.sum():,.0f} เฟรม")
    st.caption(f"รายงาน {dates[0]} ถึง {dates[1]} · {hours[0]:02d}–{hours[1]:02d} น. · {report_day_type} · กลุ่มตามสถานที่")
    reference = weighted_summary(data["panel"], ["camera_id"])
    vmax = float(reference[metric].max()) or 1.0
    from final_views import traffic_page, report_page, rain_page, weekend_page
    ui = SimpleNamespace(chart=chart, table=table, describe=describe, draw_map=draw_map,
                         camera_table=camera_table, color_map=color_map, group_color=group_color, class_names=CLASS_NAMES)
    with active_tab:
        if page == PAGES[0]:
            overview(panel, cam_stats, data, model, metric, expected, vmax, options, context, tickets)
        elif page == PAGES[1]:
            clustering(panel, cam_stats, cams, model, metric, vmax, options, context, tickets)
        elif page == PAGES[2]:
            traffic_page(panel, cam_stats, model, metric, options, context, tickets, expected, ui)
        elif page == PAGES[3]:
            report_page(data, eligible_cams[eligible_cams.camera_id.isin(eligible_ids)], dates, day_type, eligible_ids, context, ui)
        elif page == PAGES[4]:
            rain_page(panel, cam_stats, model, metric, options, context, threshold, ui)
        elif page == PAGES[5]:
            weekend_page(panel, cam_stats, model, metric, options, context, ui)
        elif page == PAGES[6]:
            compare(panel, cam_stats, model, metric, options, context, tickets)
        elif page == PAGES[7]:
            air_comparison(panel, metric, options, context, cam_stats, model, vmax)
        else:
            findings(panel, cam_stats, model, metric, vmax, options, context, tickets, threshold)


if __name__ == "__main__":
    main()
