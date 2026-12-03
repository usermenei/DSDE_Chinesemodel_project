"""Shared settings for the CCTV traffic pipeline."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent

# ---- Input -----------------------------------------------------------------
IMAGE_DIR = ROOT / "cctv_images" / "cctv_images"   # <IMAGE_DIR>/<camera_id>/*.jpg
CCTV_INFO = ROOT / "cctv_info.csv"

# ---- Output ----------------------------------------------------------------
OUT_DIR = ROOT / "output"
DET_DIR = OUT_DIR / "detections"
FIG_DIR = OUT_DIR / "figures"
MAP_DIR = OUT_DIR / "maps"
SAMPLE_DIR = OUT_DIR / "annotated_samples"
FRAME_HEAT_DIR = OUT_DIR / "in_frame_heatmaps"

COUNTS_CSV = DET_DIR / "image_counts.csv"      # one row per image
BOXES_CSV = DET_DIR / "boxes.csv.gz"           # one row per detected vehicle

# ---- Detection -------------------------------------------------------------
YOLO_WEIGHTS = "yolo11m.pt"   # auto-downloaded; use yolo11x.pt for best accuracy, yolo11n.pt for speed
IMG_SIZE = 640                # frames are 352x288, upscaling helps small/far vehicles
CONF_THRES = 0.25
IOU_THRES = 0.5
BATCH_SIZE = 32
NUM_LOADERS = 8               # threads that decode JPEGs

# COCO class id -> name we care about
VEHICLE_CLASSES = {2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}

# Passenger Car Unit weights (approx. Thai DOH / HCM style) to express load, not just headcount
PCU = {"car": 1.0, "motorcycle": 0.5, "bus": 2.0, "truck": 2.5}

# A frame whose pixel std-dev is below this is treated as blank / "no signal"
BLANK_STD_THRES = 8.0

N_ANNOTATED_SAMPLES = 40      # images saved with drawn boxes for visual QA

# ---- External data (web scraping / APIs) -----------------------------------
EXT_DIR = ROOT / "external"                    # cleaned tables
RAW_DIR = EXT_DIR / "raw"                      # untouched API responses (for reproducibility)
STUDY_START, STUDY_END = "2026-08-25", "2026-08-31"
HTTP_USER_AGENT = "DSDE-cctv-traffic-study/1.0 (university project; python-requests)"
WEATHER_CSV = EXT_DIR / "weather_hourly.csv"
AIR_CSV = EXT_DIR / "air_quality_hourly.csv"
TRAFFY_CSV = EXT_DIR / "traffy_complaints.csv"
OSM_CSV = EXT_DIR / "osm_camera_features.csv"
OSM_POI_CSV = EXT_DIR / "osm_pois.csv"
NEAR_RADIUS_M = 500                            # "near a camera" for complaints / POIs
RAIN_THRESHOLD_MM = 0.5                        # hourly precipitation that counts as rain
EXT_ANALYSIS_DIR = OUT_DIR / "external_analysis"

# ---- Analysis --------------------------------------------------------------
TIMEZONE_NOTE = "Asia/Bangkok (timestamps in filenames are local time)"
PEAK_PERIODS = {
    "Morning peak (07-09)": (7, 9),
    "Midday (11-14)": (11, 14),
    "Evening peak (17-19)": (17, 19),
    "Night (19-21)": (19, 21),
}
ANALYSIS_HOURS = (6, 20)      # inclusive hour range kept for analysis
KNN_NEIGHBOURS = 6           # spatial weights for Moran's I / Getis-Ord Gi*
N_PERMUTATIONS = 999
