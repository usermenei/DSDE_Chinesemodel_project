"""Focused Final pages. Rendering helpers are injected by final_dashboard."""
import html

import folium
from folium.plugins import HeatMap
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
import streamlit.components.v1 as components

from final_analysis import (PERIOD_NAMES, REPORT_CATEGORIES, VEHICLES, assign_periods,
                            boolean, complaint_grid, period_summary, rain_group_summary,
                            report_selection, weekend_comparison, weighted_summary)


def periods_control(key):
    bounds = st.slider("ชั่วโมงสิ้นสุดของช่วงเช้าและช่วงเที่ยง", 6, 19, (10, 15), key=key)
    if bounds[0] >= bounds[1]:
        st.warning("ช่วงเช้าต้องสิ้นสุดก่อนช่วงเที่ยง กรุณาแยกค่าตัวเลื่อนทั้งสองออกจากกัน")
        return None
    st.caption(f"เช้า 06–{bounds[0]:02d} น. · เที่ยง {bounds[0]+1:02d}–{bounds[1]:02d} น. · เย็น {bounds[1]+1:02d}–20 น. "
               "ข้อมูลที่ใช้ยังอยู่ภายในช่วงชั่วโมงรายงานที่เลือกด้านซ้าย")
    return bounds


def effect_plot(summary, x, title, ui, value="difference"):
    summary = summary.dropna(subset=[value])
    if summary.empty:
        st.info("ยังคำนวณผลต่างในหน่วยนี้ไม่ได้ เช่น ค่าอ้างอิงเป็นศูนย์")
        return
    fig = px.bar(summary, x=x, y=value, color=value, color_continuous_scale="RdBu_r",
                 color_continuous_midpoint=0, title=title,
                 labels={value: "ผลต่าง (%)" if value == "percent_difference" else "ผลต่าง (หน่วยต่อเฟรม)", x: "กลุ่ม"})
    fig.add_hline(y=0, line_color="#64748b")
    ui.chart(fig)


def traffic_map(panel, cams, model, metric, options, context, tickets, bounds, ui):
    st.subheader("Heatmap บนแผนที่ · น้ำเงินอ่อน → น้ำเงินเข้ม")
    mode = st.radio("รูปแบบเวลาบนแผนที่", ["รายชั่วโมง · เล่นวน", "เช้า / เที่ยง / เย็น"], horizontal=True, key="final_traffic_map_mode")
    opts = dict(options, show_heat=True, heat_gradient={0.0: "#dbeafe", .25: "#93c5fd", .5: "#3b82f6", .75: "#1d4ed8", 1.0: "#172554"})
    base_cams = cams.drop(columns=[c for c in ["frames", "camera_hours", "coverage_pct", "peak_hour", "n_total", "pcu", *VEHICLES, *[v + "_share" for v in VEHICLES]] if c in cams])
    if mode == "รายชั่วโมง · เล่นวน":
        hours = list(range(context["hour_start"], context["hour_end"] + 1))
        hourly = weighted_summary(panel, ["camera_id", "hour"])
        maximum = hourly[metric].max()
        scale = float(maximum) if pd.notna(maximum) and maximum > 0 else 1.
        frames, first_stats = [], None
        for hour in hours:
            part = panel[panel.hour.eq(hour)]
            stats = ui.camera_table(part, base_cams, context["expected_days"]).dropna(subset=["latitude", "longitude"])
            if first_stats is None and not stats.empty:
                first_stats = stats
            points = stats.sort_values(metric, ascending=False).head(options["top_n"])
            markers = []
            for r in points.itertuples():
                tip = (f"<b>กล้อง {html.escape(str(r.camera_id))}</b> · {html.escape(str(r.location))}"
                       f"<br>{hour:02d}:00 · {html.escape(str(r.group))}"
                       f"<br>{html.escape(options['metric_label'])}: {getattr(r, metric):.2f}"
                       f"<br>เฟรม {r.frames:,.0f} · ครอบคลุม {r.coverage_pct:.1f}%")
                markers.append({"position": [r.latitude, r.longitude], "color": ui.group_color(r.group), "tooltip": tip})
            frames.append({"label": f"{hour:02d}:00" + (" · ไม่มีข้อมูล" if stats.empty else ""),
                           "heat": [[r.latitude, r.longitude, float(np.clip(getattr(r, metric) / scale, 0, 1))] for r in stats.itertuples()],
                           "cameras": markers})
        if first_stats is None:
            st.info("ไม่มีข้อมูลรายชั่วโมงในตัวกรองนี้")
            return
        # Keep all selected cameras eligible for the static POI/road overlays and map bounds.
        ui.draw_map(cams, panel, model, metric, scale, dict(opts, hourly_frames=frames), context, tickets, group_mode=True)
        st.caption("กด ▶ เล่น บนแผนที่เพื่อไล่ครั้งละ 1 ชั่วโมง ทุก 0.5 วินาทีและวนกลับเมื่อจบ กดหยุดหรือเลื่อนชั่วโมงเองได้ "
                   "รวมวันที่ที่เลือกเป็นค่าเฉลี่ยถ่วงเฟรมของแต่ละกล้องในชั่วโมงนั้น; ชั่วโมงที่ไม่มีข้อมูลแสดงว่าง ไม่แทนด้วยศูนย์ "
                   "เพดานสีน้ำเงินคงที่ทุกเฟรม จุดกล้องและค่าที่ชี้ดูเปลี่ยนตามชั่วโมง")
        return
    selected = st.radio("ช่วงเวลาบนแผนที่", PERIOD_NAMES, horizontal=True, key="final_traffic_map_period")
    p = assign_periods(panel, bounds)
    p = p[p.period.eq(selected)]
    if p.empty:
        st.info("ช่วงเวลานี้ไม่มีข้อมูลภายในตัวกรองชั่วโมงที่เลือก")
        return
    period_start = {"เช้า": 6, "เที่ยง": bounds[0] + 1, "เย็น": bounds[1] + 1}[selected]
    period_end = {"เช้า": bounds[0], "เที่ยง": bounds[1], "เย็น": 20}[selected]
    effective_hours = max(0, min(period_end, context["hour_end"]) - max(period_start, context["hour_start"]) + 1)
    expected = context["expected_days"] * effective_hours
    stats = ui.camera_table(p, base_cams, expected)
    scale = weighted_summary(assign_periods(panel, bounds), ["camera_id", "period"])[metric].max()
    ui.draw_map(stats, p, model, metric, float(scale) or 1, opts, context, tickets, group_mode=True)
    st.caption("เพดานสี Heatmap คงที่ระหว่างเช้า–เที่ยง–เย็นในตัวกรองเดียวกัน จุดวงกลมยังใช้สีของ Cluster")


def comparison_map(panel, cams, model, values, left, right, labels, metric, options, context, key, ui):
    st.subheader("แผนที่เปรียบเทียบรายกล้อง")
    if values.empty:
        ui.draw_map(cams, panel, model, metric, float(cams[metric].max()) or 1,
                    dict(options, emphasize_cameras=True), context, group_mode=True)
        st.caption("ยังไม่มีคู่เทียบ แสดงตำแหน่งกล้องและกลุ่มที่มีข้อมูลเท่านั้น")
        return
    mode = st.radio("สีจุดบนแผนที่", ["ผลต่าง", labels[right], labels[left]], horizontal=True, key=key)
    column = "difference" if mode == "ผลต่าง" else right if mode == labels[right] else left
    points = cams.merge(values, on=["camera_id", "group"], how="inner", validate="one_to_one").dropna(subset=[column])
    if points.empty:
        st.info("ไม่มีค่าที่ใช้เปรียบเทียบได้ในตัวกรองนี้")
        return
    scale = float(values.difference.abs().max()) if column == "difference" else float(values[[left, right]].max().max())
    label = (labels[right] + " − " + labels[left]) if column == "difference" else mode
    opts = dict(options, emphasize_cameras=True, show_heat=False, map_diverging=column == "difference",
                metric_label=label + " · " + options["metric_label"],
                detail_fields=[(left, labels[left] + " (ต่อเฟรม)"), (right, labels[right] + " (ต่อเฟรม)"), ("pairs", "จำนวนคู่ชั่วโมง")])
    ui.draw_map(points, panel, model, column, scale or 1, opts, context)
    st.caption("ผลต่างใช้สเกลสมมาตร: น้ำเงิน = ลด แดง = เพิ่ม; สลับดูสองสภาวะใช้เพดานสีเดียวกัน "
               "ชี้จุดดูค่าคู่เทียบและกลุ่ม เป็นการสำรวจรายกล้อง ไม่ใช่หลักฐานเชิงสาเหตุ")


def traffic_page(panel, cams, model, metric, options, context, tickets, expected, ui):
    ui.describe("Traffic · เช้า เที่ยง เย็นของแต่ละกลุ่ม", "กลุ่มพื้นที่แบบใดพบรถมากในแต่ละช่วง และต่างกันเท่าไร?",
                "ถ่วงจำนวนเฟรมภายในกล้องก่อน แล้วเฉลี่ยกล้องเท่ากันทุกกลุ่ม; สีเข้มใน Heatmap หมายถึงพบรถมาก")
    bounds = periods_control("final_traffic_periods")
    if bounds is None:
        return
    ctx = dict(context, period_boundaries=bounds)
    summary = period_summary(panel, metric, bounds)
    if summary.empty:
        st.info("ไม่มีข้อมูลรถในช่วงที่เลือก")
        return
    lead = summary.loc[summary.value.idxmax()]
    st.info(f"ค่าเฉลี่ยสูงสุดในตัวกรองนี้: {lead['group']} ช่วง{lead.period} = {lead.value:.2f} "
            f"ต่อเฟรม จาก {int(lead.cameras)} กล้อง / {int(lead.camera_hours):,} กล้อง–ชั่วโมง")
    traffic_map(panel, cams, model, metric, options, ctx, tickets, bounds, ui)
    ui.chart(px.bar(summary, x="group", y="value", color="period", barmode="group",
                    category_orders={"period": PERIOD_NAMES}, color_discrete_map={"เช้า": "#0072b2", "เที่ยง": "#e69f00", "เย็น": "#7e22ce"},
                    labels={"value": options["metric_label"], "group": "กลุ่ม", "period": "ช่วงเวลา"},
                    title="เปรียบเทียบรถเฉลี่ย · เช้า / เที่ยง / เย็น"))
    hourly = weighted_summary(panel, ["group", "camera_id", "hour"]).groupby(["group", "hour"], as_index=False)[metric].mean()
    ui.chart(px.line(hourly, x="hour", y=metric, color="group", markers=True,
                    color_discrete_map=ui.color_map(panel), labels={"hour": "ชั่วโมง", metric: options["metric_label"]}, title="รูปแบบรายชั่วโมงของแต่ละกลุ่ม"))
    matrix = hourly.pivot(index="group", columns="hour", values=metric)
    ui.chart(px.imshow(matrix, aspect="auto", color_continuous_scale="Blues", title="Heatmap · กลุ่ม × ชั่วโมง", labels={"color": options["metric_label"]}))
    st.caption("ช่องว่างหมายถึงไม่มีข้อมูลในตัวกรอง ไม่ใช่จำนวนรถเป็นศูนย์")
    ui.table(summary, "traffic_periods", ctx)


def report_page(data, cams, dates, day_type, camera_ids, context, ui):
    ui.describe("Problem Reports · ปัญหากระจุกตัวที่ไหน", "จุดไหนมีการแจ้งปัญหามาก และเป็นปัญหาประเภทใด?",
                "Heatmap ถ่วงด้วยเคสไม่ซ้ำในกริด พื้นที่สีเข้มหมายถึงมีรายงานมาก ไม่ใช่ความรุนแรงของปัญหา")
    all_tickets = data["tickets"]
    if all_tickets.empty:
        st.info("ไม่มีข้อมูลเรื่องร้องเรียน")
        return
    a, b = st.columns(2)
    scope = a.radio("ขอบเขตรายงานปัญหา", ["ทั้งพื้นที่ศึกษา", "ใกล้กล้องที่เลือก ≤500 เมตร"], key="final_report_scope")
    show_all = b.checkbox("แสดงปัญหาทุกประเภท", True, key="final_report_all")
    categories = None if show_all else st.multiselect("ประเภทปัญหา · เลือกได้หลายประเภท", list(REPORT_CATEGORIES),
                                                       default=["cat_traffic"], format_func=REPORT_CATEGORIES.get, key="final_report_categories")
    report_hours = st.slider("ชั่วโมงที่แจ้งปัญหา", 0, 23, (0, 23), key="final_report_hours")
    cell_size = st.select_slider("ขนาดกริดสรุปพื้นที่ (เมตร)", [100, 250, 500], value=250, key="final_report_grid")
    show_cases = st.checkbox("แสดงจุดรายเคสและรายละเอียดบนแผนที่", False, key="final_report_show_cases")
    tickets = report_selection(all_tickets, dates, day_type, report_hours, categories,
                               camera_ids if scope != "ทั้งพื้นที่ศึกษา" else None)
    ctx = dict(context, report_scope=scope, report_hours=report_hours, report_categories=categories or ("all" if show_all else "none"), grid_m=cell_size)
    st.caption("ใช้วันที่/ประเภทวันจากด้านซ้าย แต่ใช้ชั่วโมงแจ้งปัญหาด้านบนแทนชั่วโมง CCTV; "
               "โหมดทั้งพื้นที่ไม่ถูกตัดด้วยกลุ่มหรือระยะจากกล้อง ประเภทปัญหาเดิมจำแนกจากคำในรายละเอียด ไม่ใช่ประเภทที่เจ้าหน้าที่ตรวจรับรอง")
    if tickets.empty:
        st.info("ไม่พบรายงานตามตัวกรองนี้")
        return
    valid = tickets.dropna(subset=["latitude", "longitude"])
    valid = valid[valid.latitude.between(-90, 90) & valid.longitude.between(-180, 180)]
    grid = complaint_grid(tickets, cell_size)
    cols = st.columns(3)
    cols[0].metric("เคสไม่ซ้ำ", f"{tickets.ticket_id.nunique():,}")
    cols[1].metric("เคสที่มีพิกัดใช้ได้", f"{valid.ticket_id.nunique():,}")
    cols[2].metric("กริดที่มีรายงาน", f"{len(grid):,}")
    if not grid.empty:
        top = grid.iloc[0]
        place = (str(top["district"]) + " · ") if top.get("district") else ""
        st.info(f"กริดที่พบรายงานมากที่สุดในตัวกรองนี้: {place}{top.latitude:.5f}, {top.longitude:.5f} "
                f"มี {int(top.complaints)} เคสไม่ซ้ำ ในกริดประมาณ {cell_size} × {cell_size} เมตร")
        m = folium.Map(location=[float(valid.latitude.mean()), float(valid.longitude.mean())], zoom_start=11, tiles="OpenStreetMap")
        m.fit_bounds([[valid.latitude.min(), valid.longitude.min()], [valid.latitude.max(), valid.longitude.max()]])
        heat = folium.FeatureGroup(name="Heatmap · จำนวนเคสไม่ซ้ำ", show=True)
        heat_points = grid[["latitude", "longitude", "complaints"]].astype(float).copy()
        heat_points["complaints"] /= float(grid.complaints.max()) or 1
        HeatMap(heat_points.values.tolist(), radius=25, blur=18, min_opacity=.15).add_to(heat)
        heat.add_to(m)
        cells = folium.FeatureGroup(name=f"จุดกลางกริด {cell_size} ม. · เปิดดูจำนวนเคส", show=False)
        for r in grid.itertuples():
            folium.CircleMarker([r.latitude, r.longitude], radius=min(12, 3 + np.sqrt(r.complaints)),
                                color="#b45309", fill=True, fill_opacity=.45,
                                tooltip=html.escape(f"{getattr(r, 'district', '')} · กริด {r.grid_id} · {r.complaints} เคสไม่ซ้ำ")).add_to(cells)
        cells.add_to(m)
        if show_cases:
            valid = valid.copy()
            valid["category_labels"] = ""
            for col, name in REPORT_CATEGORIES.items():
                if col in valid:
                    valid.loc[boolean(valid[col]), "category_labels"] += name + ", "
            cases = folium.FeatureGroup(name="จุดรายงานแต่ละเคส · ชี้เพื่อดูรายละเอียด", show=True)
            for r in valid.itertuples():
                text = html.escape(f"{r.ticket_id} · {r.timestamp} · {r.category_labels.rstrip(', ')}")
                folium.CircleMarker([r.latitude, r.longitude], radius=3, color="#9a3412", fill=True,
                                    tooltip=text, popup=folium.Popup(html.escape(str(r.description)), max_width=350)).add_to(cases)
            cases.add_to(m)
        cameras = folium.FeatureGroup(name="กล้อง · สีตามกลุ่มที่เลือก", show=False)
        for r in cams.dropna(subset=["latitude", "longitude"]).itertuples():
            folium.CircleMarker([r.latitude, r.longitude], radius=7, color="#fff", weight=1, fill=True,
                                fill_opacity=.9, fill_color=ui.group_color(r.group),
                                tooltip=html.escape(f"{r.camera_id} · {r.group} · {r.location}")).add_to(cameras)
        cameras.add_to(m)
        legend = '<div style="position:fixed;bottom:20px;left:12px;z-index:9999;background:white;color:#222;padding:10px;border-radius:6px">รายงานน้อย → มาก<br><div style="height:10px;background:linear-gradient(to right,blue,cyan,lime,yellow,red)"></div>วงกลมเล็ก = กลางกริด · ชี้ดูจำนวนเคส</div>'
        m.get_root().html.add_child(folium.Element(legend))
        folium.LayerControl(collapsed=False).add_to(m)
        if hasattr(st, "iframe"):
            st.iframe(m.get_root().render(), height=650, alt="แผนที่ความหนาแน่นเรื่องร้องเรียน")
        else:
            components.html(m.get_root().render(), height=650)
    counts = pd.DataFrame([{"ประเภท": name, "เคส": int(boolean(tickets[col]).sum())} for col, name in REPORT_CATEGORIES.items() if col in tickets])
    ui.chart(px.bar(counts, x="ประเภท", y="เคส", title="จำนวนเคสแยกประเภท · หนึ่งเคสอาจมีหลายประเภท"))
    ui.table(grid[[c for c in ["grid_id", "district", "example_address", "latitude", "longitude", "complaints"] if c in grid]].head(30), "report_hotspots", ctx)
    st.caption("กริดใช้การประมาณระยะทางในกรุงเทพฯ; นับ ticket ไม่ซ้ำ ไม่ใช่จุดเกิดเหตุที่ยืนยันแล้ว เวลาแสดงคือเวลาแจ้ง")
    with st.expander("รายละเอียดเคสทั้งหมดตามตัวกรอง"):
        ui.table(tickets[[c for c in ["ticket_id", "timestamp", "categories", "district", "nearest_camera_id", "dist_to_camera_m", "state", "description"] if c in tickets]], "report_cases", ctx)


def rain_page(panel, cams, model, metric, options, context, threshold, ui):
    ui.describe("Rain & Traffic · ฝนตกกับไม่ตก", "แต่ละกลุ่มพบรถต่างกันอย่างไรเมื่อฝนตก และรถประเภทใดต่างมาก?",
                "เทียบช่วงเปียกกับช่วงแห้งของกล้อง ชั่วโมง และประเภทวันเดียวกัน แล้วเฉลี่ยแต่ละกล้องเท่ากัน")
    st.caption(f"เกณฑ์ฝนตก ≥{threshold:g} มม./ชม. ปรับได้ที่ ‘การเทียบฝน’ ด้านซ้าย; ไม่พบฝนไม่เท่ากับข้อมูลฝนหาย")
    summary, pairs = rain_group_summary(panel, metric, threshold)
    if summary.empty:
        comparison_map(panel, cams, model, pd.DataFrame(), "dry", "wet", {}, metric, options, context, "final_rain_map_mode", ui)
        st.info("ไม่มีคู่เทียบฝน–แห้งที่กล้อง ชั่วโมง และประเภทวันตรงกันในช่วงที่เลือก")
        return
    valid = summary[summary.enough]
    if not valid.empty:
        lead = valid.loc[valid.difference.abs().idxmax()]
        st.info(f"ผลต่างมากที่สุดในกลุ่มที่มีตัวอย่างพอ: {lead['group']} ฝน − แห้ง = {lead.difference:+.2f} ต่อเฟรม "
                f"จาก {int(lead.cameras)} กล้อง / {int(lead.pairs)} คู่ชั่วโมง เป็นความสัมพันธ์เชิงสำรวจ")
    camera_values = []
    for (group, camera), p in pairs.groupby(["group", "camera_id"]):
        dry = float(np.average(p.dry_baseline, weights=p.frames))
        wet = float(np.average(p[metric], weights=p.frames))
        camera_values.append({"group": group, "camera_id": camera, "dry": dry, "wet": wet,
                              "difference": wet - dry, "pairs": len(p)})
    comparison_map(panel, cams, model, pd.DataFrame(camera_values), "dry", "wet", {"dry": "ไม่ตก", "wet": "ฝนตก"},
                   metric, options, context, "final_rain_map_mode", ui)
    long = summary.melt(id_vars=["group", "enough"], value_vars=["dry", "wet"], var_name="สภาพ", value_name="value")
    long["สภาพ"] = long["สภาพ"].map({"dry": "ไม่ตก · ช่วงที่เทียบได้", "wet": "ฝนตก"})
    ui.chart(px.bar(long, x="group", y="value", color="สภาพ", barmode="group", hover_data=["enough"],
                    labels={"value": options["metric_label"]}, title="ฝนตก–ไม่ตก · คู่กล้อง/ชั่วโมงเดียวกัน"))
    if not valid.empty:
        unit = st.radio("หน่วยผลต่างฝน", ["ต่อเฟรม", "เปอร์เซ็นต์"], horizontal=True, key="final_rain_effect_unit")
        effect_plot(valid, "group", "ผลต่างฝน − แห้ง · เฉพาะกลุ่มที่มี ≥20 คู่ชั่วโมง และ ≥5 กล้อง", ui,
                    "percent_difference" if unit == "เปอร์เซ็นต์" else "difference")
    insufficient = summary.loc[~summary.enough, "group"].tolist()
    if insufficient:
        st.warning("ตัวอย่างยังไม่พอสำหรับสรุปผลต่าง: " + ", ".join(insufficient) + " · ตารางยังแสดงค่าเชิงพรรณนาได้")
    differences = []
    for vehicle in VEHICLES:
        s, _ = rain_group_summary(panel, vehicle, threshold)
        if not s.empty:
            s.loc[~s.enough, "difference"] = np.nan
            s["ประเภท"] = ui.class_names[vehicle]
            differences.append(s)
    if differences:
        matrix = pd.concat(differences).pivot(index="group", columns="ประเภท", values="difference")
        if matrix.notna().any().any():
            limit = float(np.nanmax(np.abs(matrix.to_numpy()))) or 1
            ui.chart(px.imshow(matrix, aspect="auto", color_continuous_scale="RdBu_r", zmin=-limit, zmax=limit,
                                color_continuous_midpoint=0, title="ผลต่างฝน − แห้ง · กลุ่ม × ประเภทรถ (ต่อเฟรม)"))
    ui.table(summary, "rain_group_summary", context)
    with st.expander("หลักฐานคู่เทียบรายกล้อง–ชั่วโมง"):
        ui.table(pairs[["camera_id", "group", "slot_hour", "precipitation", metric, "dry_baseline", "difference"]], "rain_group_pairs", context)


def weekend_page(panel, cams, model, metric, options, context, ui):
    ui.describe("Weekday & Weekend · วันธรรมดากับเสาร์–อาทิตย์", "กลุ่มสำนักงาน โรงเรียน หรือห้างมีรูปแบบรถต่างกันระหว่างวันสองประเภทหรือไม่?",
                "จับคู่กล้องและชั่วโมงเดียวกัน เฉลี่ยต่อเฟรมก่อน ไม่เปรียบเทียบยอดรวมของจำนวนวันที่ไม่เท่ากัน")
    st.caption("วันหยุดในหน้านี้หมายถึงเสาร์–อาทิตย์ ไม่รวมปฏิทินวันหยุดนักขัตฤกษ์ "
               "หน้านี้ใช้ทั้งสองประเภทวันโดยไม่ใช้ตัวกรอง ‘ประเภทวัน’ ด้านซ้าย")
    summary, matched = weekend_comparison(panel, metric)
    weekdays = panel.loc[~panel.is_weekend, "date"].nunique()
    weekends = panel.loc[panel.is_weekend, "date"].nunique()
    cols = st.columns(3)
    cols[0].metric("วันธรรมดาที่มีข้อมูล", weekdays)
    cols[1].metric("วันเสาร์–อาทิตย์ที่มีข้อมูล", weekends)
    cols[2].metric("คู่กล้อง–ชั่วโมงที่เทียบได้", len(matched))
    if summary.empty:
        comparison_map(panel, cams, model, pd.DataFrame(), "weekday", "weekend", {}, metric, options, context, "final_weekend_map_mode", ui)
        st.info("ต้องมีทั้งวันธรรมดาและเสาร์–อาทิตย์ รวมถึงคู่กล้อง/ชั่วโมงที่ตรงกัน กรุณาขยายช่วงวันที่")
        return
    lead = summary.loc[summary.difference.abs().idxmax()]
    st.info(f"ผลต่างมากที่สุดในตัวกรองนี้: {lead['group']} เสาร์–อาทิตย์ − วันธรรมดา = {lead.difference:+.2f} ต่อเฟรม "
            f"จาก {int(lead.cameras)} กล้อง / {int(lead.matched_hours)} คู่กล้อง–ชั่วโมง")
    values = matched.groupby(["group", "camera_id"]).agg(weekday=("weekday", "mean"), weekend=("weekend", "mean"), pairs=("hour", "size")).reset_index()
    values["difference"] = values.weekend - values.weekday
    comparison_map(panel, cams, model, values, "weekday", "weekend", {"weekday": "วันธรรมดา", "weekend": "เสาร์–อาทิตย์"},
                   metric, options, context, "final_weekend_map_mode", ui)
    long = summary.melt(id_vars="group", value_vars=["weekday", "weekend"], var_name="ประเภทวัน", value_name="value")
    long["ประเภทวัน"] = long["ประเภทวัน"].map({"weekday": "วันธรรมดา", "weekend": "เสาร์–อาทิตย์"})
    ui.chart(px.bar(long, x="group", y="value", color="ประเภทวัน", barmode="group", labels={"value": options["metric_label"]}, title="ค่าเฉลี่ยจากคู่กล้อง–ชั่วโมงเดียวกัน"))
    hourly = matched.groupby(["group", "hour"])[["weekday", "weekend"]].mean().reset_index().melt(id_vars=["group", "hour"], var_name="ประเภทวัน", value_name="value")
    hourly["ประเภทวัน"] = hourly["ประเภทวัน"].map({"weekday": "วันธรรมดา", "weekend": "เสาร์–อาทิตย์"})
    ui.chart(px.line(hourly, x="hour", y="value", color="group", line_dash="ประเภทวัน", markers=True,
                    color_discrete_map=ui.color_map(panel), labels={"hour": "ชั่วโมง", "value": options["metric_label"]}, title="รายชั่วโมง · เส้นทึบ/ประแยกประเภทวัน"))
    unit = st.radio("หน่วยผลต่างประเภทวัน", ["ต่อเฟรม", "เปอร์เซ็นต์"], horizontal=True, key="final_weekend_effect_unit")
    effect_plot(summary, "group", "ผลต่างเสาร์–อาทิตย์ − วันธรรมดา", ui,
                "percent_difference" if unit == "เปอร์เซ็นต์" else "difference")
    bounds = periods_control("final_weekend_periods")
    if bounds is not None:
        p = assign_periods(matched, bounds)
        by_cam = p.groupby(["group", "period", "camera_id"]).difference.mean().reset_index()
        matrix = by_cam.groupby(["group", "period"]).difference.mean().unstack().reindex(columns=PERIOD_NAMES)
        limit = float(np.nanmax(np.abs(matrix.to_numpy()))) or 1
        ui.chart(px.imshow(matrix, aspect="auto", color_continuous_scale="RdBu_r", color_continuous_midpoint=0,
                            zmin=-limit, zmax=limit, title="ผลต่างเสาร์–อาทิตย์ − วันธรรมดา · กลุ่ม × ช่วงเวลา"))
    ui.table(summary, "weekday_weekend", context)
    with st.expander("หลักฐานคู่กล้อง–ชั่วโมง"):
        ui.table(matched, "weekday_weekend_pairs", context)
    st.caption("ข้อมูลหนึ่งสัปดาห์ใช้สำรวจความต่าง ไม่ได้ยืนยันว่าเป็นรูปแบบถาวรของพื้นที่")
