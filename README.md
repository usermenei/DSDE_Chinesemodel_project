# CCTV Traffic — AI Vehicle Detection + Spatial Analysis (Bangkok)

ข้อมูล: กล้อง CCTV 100 ตัว ภาพทุก ~10 นาที (06:00–21:00) วันที่ 25–31 ส.ค. 2026 รวม ~61,000 ภาพ
พิกัดกล้องอยู่ใน `cctv_info.csv`, เวลาอ่านจากชื่อไฟล์ `<id>_<สถานที่>_<รายละเอียด>_YYYYMMDD_HHMMSS.jpg`

## ขั้นตอน

| ไฟล์ | หน้าที่ |
|---|---|
| `config.py` | ตั้งค่าทั้งหมด (path, โมเดล YOLO, threshold, ช่วงเวลา peak, น้ำหนัก PCU) |
| `detect_vehicles.py` | **AI Image Detection** ด้วย YOLO11 (COCO: car / motorcycle / bus / truck) บน GPU → นับรถต่อภาพ + เก็บตำแหน่ง bounding box, ตรวจภาพเสีย/ภาพขาว, resume ได้ |
| `spatial_analysis.py` | รวมข้อมูลกับพิกัด → สถิติต่อกล้อง/ชั่วโมง/วัน, Heatmap บนแผนที่ (แยกตามเวลา), KDE, Moran's I, Getis-Ord Gi* hot/cold spot, heatmap ภายในเฟรมกล้อง |
| `scrapers/` | **Web scraping / API** 4 แหล่ง (ดูด้านล่าง) เก็บ raw JSON ไว้ใน `external/raw/` แล้ว clean เป็น CSV |
| `integrate_external.py` | รวมข้อมูลภายนอกกับจำนวนรถ (camera × hour panel) แล้ววิเคราะห์ ฝน / มลพิษ / เรื่องร้องเรียน / ลักษณะถนน |
| `public_transport.py` | **แท็กซี่ & รถเมล์**: กล่อง car → คัดสีแท็กซี่ (HSV) → ยืนยันด้วย CLIP zero-shot; รถเมล์ = class bus |
| `scene_analysis.py` + `scene_config.json` | **ทางม้าลาย & คนข้าม** (กล้อง 599, 363, 18): YOLO11x@1280, อ่านสีไฟจราจรจากภาพ, รถทับทางม้าลายตอนไฟแดง, คนบนผิวจราจร/เฉียดรถ |
| `app.py` | Streamlit dashboard |
| `run_all.py` | รัน pipeline ทั้งหมดในคำสั่งเดียว: detect → spatial → scrape → external |

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt

python run_all.py                  # ทั้ง pipeline (detect ~21 นาทีบน RTX 5060, ขั้นอื่นไม่กี่นาที)
python run_all.py --steps spatial external   # รันเฉพาะบางขั้น
python detect_vehicles.py --limit 300   # ทดสอบเร็ว ๆ
python -m scrapers                 # ดึงข้อมูลภายนอกทั้งหมด (--only weather air traffy osm, --refresh)
python integrate_external.py       # รวม + วิเคราะห์ข้อมูลภายนอก
python -m streamlit run app.py            # Dashboard แบบ interactive → http://localhost:8501
```

### Streamlit dashboard (`app.py`)
ตัวกรอง (ตัวชี้วัด / วันที่ / วันธรรมดา-เสาร์อาทิตย์ / ช่วงชั่วโมง) มีผลกับทุกแท็บ:
- **Heatmap แผนที่** – pydeck heatmap เลื่อนดูทีละชั่วโมง, โหมดแท่ง 3D, animation, Top 15
- **รูปแบบตามเวลา** – สัดส่วนประเภทรถ, วันธรรมดา vs เสาร์อาทิตย์, วัน×ชั่วโมง, กล้อง×ชั่วโมง
- **Hotspot (Gi*)** – Moran's I + Getis-Ord Gi* คำนวณใหม่ตามตัวกรอง (ปรับ k ได้)
- **ดูรายกล้อง** – อนุกรมเวลา, โปรไฟล์รายชั่วโมง, ภาพจริงพร้อมกรอบ AI detection, heatmap ในมุมกล้อง
- **รถสาธารณะ** – แผนที่แท็กซี่/รถเมล์, รายชั่วโมง, สีแท็กซี่, ภาพตรวจคุณภาพ
- **ทางม้าลาย & คนข้าม** – อัตราการทับทางม้าลายตอนไฟแดง (ราย ชม.), ประเภทรถที่ฝ่าฝืน, คนข้ามนอกทางม้าลาย/เฉียดรถ, ดูภาพหลักฐานพร้อมกรอบ
- **ข้อมูลภายนอก** – ฝน vs ปริมาณรถ, วงจรรายวันของ NO₂/PM2.5, แผนที่เรื่องร้องเรียน Traffy, ปัจจัยถนน/POI จาก OSM
- **ข้อมูล** – ตารางสรุป + ดาวน์โหลด CSV

## ข้อมูลภายนอก (Web scraping / API) — `scrapers/`

| แหล่ง | API | ข้อมูล | Join กับ CCTV ด้วย | Cleansing |
|---|---|---|---|---|
| Open-Meteo Historical Weather | `archive-api.open-meteo.com` | ฝน อุณหภูมิ ความชื้น ลม เมฆ รายชั่วโมง (ERA5) | camera_id + ชั่วโมง | ตัดค่านอกช่วงที่เป็นไปได้, interpolate ช่องว่าง ≤2 ชม., ระดับฝน (WMO), ฝนสะสม 3 ชม. |
| Open-Meteo Air Quality | `air-quality-api.open-meteo.com` | PM2.5, PM10, NO₂, CO, O₃, US AQI (CAMS) | camera_id + ชั่วโมง | ตัดค่าผิดปกติ, interpolate, AQI band |
| Traffy Fondue | `publicapi.traffy.in.th/share/teamchadchart/search` | เรื่องร้องเรียน กทม. 7,246 เรื่อง พร้อมพิกัด/เวลา/สถานะ | กล้องที่ใกล้ที่สุด (≤500 ม.) + ชั่วโมง | ลบซ้ำ, แปลงพิกัด string, กรองนอก กทม., UTC→เวลาไทย, **จัดหมวดจากข้อความด้วย keyword ภาษาไทย** (API ไม่มี type), แยกเขต |
| OpenStreetMap Overpass | `overpass-api.de` | ถนนที่กล้องมอง (ประเภท/เลน/one-way/ทางด่วน/ทางแยก), สัญญาณไฟ, ป้ายรถเมล์, สถานีรถไฟฟ้า, โรงเรียน, ห้าง, ออฟฟิศ | ระยะจากกล้อง | ลบ POI ซ้ำ (node+way), เลือกถนนผิวดินที่ใกล้ที่สุด, เติมจำนวนเลนที่หายด้วย median ตามประเภทถนน |

ทุก scraper: retry + backoff, User-Agent ชัดเจน, เก็บ raw response (รันซ้ำได้โดยไม่ยิง API ใหม่)

Output: `external/panel_camera_hour.csv` (10,305 แถว camera × hour รวมทุกแหล่ง),
`external/camera_features.csv`, `output/external_analysis/insights.json`, `output/figures/ext_*.png`

## Output (`output/`)

**แผนที่ (เปิดด้วย browser)** — `output/maps/`
- `map_heatmap_by_hour.html` – Heatmap ปริมาณรถ เลื่อนดูทีละชั่วโมง (ค่าเฉลี่ยของ 1 วัน)
- `map_heatmap_week.html` – Heatmap ทุกชั่วโมงตลอดสัปดาห์ (กด play ได้)
- `map_density_animated.html` – density map แบบ animation (plotly)
- `map_overview.html` – heatmap + จุดกล้อง (คลิกดูสถิติ/โปรไฟล์รายชั่วโมง) + layer hot/cold spot

**กราฟ** — `output/figures/`
camera × hour heatmap, date × hour heatmap, สัดส่วนประเภทรถรายชั่วโมง, วันธรรมดา vs เสาร์อาทิตย์,
Top 20 จุดรถหนาแน่น, KDE ตามช่วงเวลา, Gi* hotspot, heatmap ตำแหน่งรถภายในภาพกล้อง

**ตาราง** — `camera_summary.csv` (ค่าเฉลี่ยต่อกล้อง + Gi*), `camera_hourly_mean.csv`,
`city_date_hour_mean.csv`, `camera_hourly_timeseries.csv`, `spatial_stats.json`,
`detections/image_counts.csv` (ผลนับรถทุกภาพ), `detections/boxes.csv.gz` (ทุก bounding box)

## หมายเหตุวิธีการ
- ค่าหลักคือ **จำนวนรถที่เห็นในเฟรม (vehicles/frame)** = ความหนาแน่น ณ เวลานั้น ไม่ใช่ flow (คัน/ชม.) เพราะภาพห่างกัน 10 นาที
- `pcu` = Passenger Car Unit (car 1, motorcycle 0.5, bus 2, truck 2.5) สะท้อน "ภาระ" บนถนน
- กล้องแต่ละตัวมีมุมมอง/ระยะต่างกัน การเทียบระหว่างกล้องจึงเป็นเชิงสัมพัทธ์; การเทียบช่วงเวลาภายในกล้องเดียวกันแม่นกว่า
- ช่วงค่ำ (หลัง ~19:00) ภาพมืดและไฟหน้ารถจ้า → YOLO detect ได้น้อยลง ควรตีความตัวเลขกลางคืนด้วยความระมัดระวัง (คอลัมน์ `brightness` เก็บไว้ให้ตรวจ)
- ภาพขาว/ไม่มีสัญญาณ (std ต่ำ) ถูกตัดออก (`valid=False`)
- Spatial weights: kNN (k=6) จากระยะ haversine; Moran's I ใช้ permutation test 999 ครั้ง
- ผลของฝนวัดแบบ fixed-effect: เทียบกับค่าเฉลี่ยของ *กล้องเดียวกัน × ชั่วโมงเดียวกัน × ประเภทวันเดียวกัน* เพื่อตัดผลของมุมกล้องและช่วงเวลา
- ข้อมูลฝน (ERA5 ~9 กริด) และมลพิษ (CAMS) เป็นแบบจำลองความละเอียดหยาบ ไม่ใช่การวัดจริงที่จุดกล้อง

### ทางม้าลาย & คนข้าม (`scene_analysis.py`)
- พิกัด polygon ทางม้าลาย / ขอบถนน / ตำแหน่งไฟ อยู่ใน `scene_config.json` (พิกัดบนภาพ 352×288) เพิ่มกล้องอื่นได้
- 363 ใช้ **สัญญาณคนข้าม** (คนเขียว = รถต้องหยุด) ตัดสินด้วยตำแหน่งดวงไฟบน/ล่าง; 18 ใช้ **สัญญาณไฟรถ** ตัดสินด้วยสี HSV (ภาพที่ไฟจ้าเกิน = unknown)
- "รถบนทางม้าลาย" = ≥30% ของส่วนล่างกล่องรถทับ polygon · ภาพนิ่งแยก "จอดทับ" กับ "ฝ่าไฟแดง" ไม่ได้ แต่ผิดกฎทั้งคู่
- คนขี่/ซ้อนมอเตอร์ไซค์ถูกตัดออกด้วยกล่อง 2 ล้อ (conf ≥0.08) + CLIP; วิเคราะห์คนเดินเฉพาะกล้อง 599 เพราะที่ 18/363 แยกคนขี่จากด้านหลังไม่ได้แม่นพอ
- ภาพห่างกัน ~10 นาที → ผลเป็น **สัดส่วนของ snapshot** (มี Wilson 95% CI) ไม่ใช่จำนวนครั้งจริงทั้งหมด
