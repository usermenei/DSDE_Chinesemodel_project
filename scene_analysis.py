"""
Step 6 - Scene-level behaviour analysis on selected intersections (scene_config.json)

  * Crosswalk blocking  : vehicles standing on the zebra crossing while vehicles have a RED light
                           (cams 363, 18). Signal state is read from the traffic-light pixels in each frame.
  * Pedestrians         : people crossing / walking on the carriageway while vehicles are present
                           (cam 599 + others): on-crosswalk vs jaywalking, and "near-conflict"
                           = a vehicle within CONFLICT_PX of the pedestrian.

Uses a stronger detector (YOLO11x @1280, + person/bicycle) on just these cameras because pedestrians
are tiny. Riders (person box sitting on a motorcycle/bicycle box) are not counted as pedestrians.
Frames where the camera view moved (PTZ) are detected by edge correlation with a reference and dropped.

Outputs: output/scene/frames.csv, objects.csv.gz, summary.json, evidence/*.jpg, figures/scene_*.png

  python scene_analysis.py [--cameras 599 363 18] [--redetect]
"""
from __future__ import annotations

import argparse
import json
import math

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm
from ultralytics import YOLO
from ultralytics.utils import LOGGER

import config as C
from detect_vehicles import imread_unicode, imwrite_unicode, list_images

LOGGER.setLevel("ERROR")
OUT = C.OUT_DIR / "scene"
EVID = OUT / "evidence"
CFG_PATH = C.ROOT / "scene_config.json"
SCENE_WEIGHTS = "yolo11x.pt"
SCENE_IMGSZ = 1280
SCENE_CONF = 0.20        # objects counted
DETECT_CONF = 0.08       # stored; low-conf 2-wheelers are used only to suppress riders
RIDER_CLIP_THRES = 0.5   # CLIP p(rider) above this -> not a pedestrian
COCO = {0: "person", 1: "bicycle", 2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}
VEHICLES = {"car", "motorcycle", "bus", "truck", "bicycle"}
CW_OVERLAP = 0.30        # share of a vehicle's lower box area on the crosswalk to count as "on crosswalk"
CONFLICT_PX = 25         # pedestrian ground point within this many px of a vehicle box (native 352x288)
VIEW_NCC_MIN = 0.20      # edge correlation with the reference view; below -> camera moved (rain/dusk frames score ~0.3)
W, H = 352, 288


# =========================================================================== helpers
def load_cfg() -> dict:
    return {int(k): v for k, v in json.loads(CFG_PATH.read_text(encoding="utf-8")).items() if not k.startswith("_")}


def poly_mask(poly) -> np.ndarray:
    m = np.zeros((H, W), np.uint8)
    cv2.fillPoly(m, [np.int32(poly)], 1)
    return m.astype(bool)


def in_mask(mask, x, y) -> bool:
    xi, yi = int(np.clip(x, 0, W - 1)), int(np.clip(y, 0, H - 1))
    return bool(mask[yi, xi])


def edge_map(img) -> np.ndarray:
    g = cv2.cvtColor(cv2.resize(img, (88, 72)), cv2.COLOR_BGR2GRAY).astype(np.float32)
    e = cv2.magnitude(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1))
    return (e - e.mean()) / (e.std() + 1e-6)


def ncc(a, b) -> float:
    return float((a * b).mean())


# --------------------------------------------------------------------------- traffic signal
def signal_state(img, sig) -> tuple[str, int, int]:
    """Returns (state of the light as seen, red_px, green_px)."""
    def hsv(r):
        x1, y1, x2, y2 = r
        h = cv2.cvtColor(img[y1:y2, x1:x2], cv2.COLOR_BGR2HSV)
        return [h[..., i].astype(int) for i in range(3)]

    if sig["type"] == "pedestrian":
        Hh, S, V = hsv(sig["top"])
        red = int((((Hh <= 12) | (Hh >= 160)) & (S >= 40) & (V >= 60)).sum())
        Hh, S, V = hsv(sig["bottom"])
        green = int((((Hh >= 40) & (Hh <= 100) & (S >= 50) & (V >= 100)) | ((V >= 170) & (S < 80))).sum())
    else:
        Hh, S, V = hsv(sig["roi"])
        red = int((((Hh <= 10) | (Hh >= 165)) & (S >= 90) & (V >= 140)).sum())
        green = int(((Hh >= 40) & (Hh <= 95) & (S >= 70) & (V >= 120)).sum())
        if red > 400 or green > 400:            # lens glare floods the ROI -> unreliable
            return "unknown", red, green
    if red >= 4 and red > green:
        return "red", red, green
    if green >= 4 and green >= red:
        return "green", red, green
    return "unknown", red, green


def vehicle_light(sig, seen: str) -> str:
    """Translate the observed light into the vehicles' light for the controlled crosswalk."""
    if seen == "unknown":
        return "unknown"
    if sig["type"] == "pedestrian":            # green man -> vehicles must stop
        return "red" if seen == "green" else "green"
    return seen


# --------------------------------------------------------------------------- object rules
def is_rider(p, vehicles) -> bool:
    px, py = (p[0] + p[2]) / 2, p[3]
    pw, ph = p[2] - p[0], p[3] - p[1]
    for v in vehicles:
        if v["cls"] not in ("motorcycle", "bicycle"):
            continue
        x1, y1, x2, y2 = v["box"]
        vw, vh = x2 - x1, y2 - y1
        # feet near the bike
        if x1 - 0.3 * vw <= px <= x2 + 0.3 * vw and y1 - 0.3 * vh <= py <= y2 + 0.3 * vh:
            return True
        ix = max(0, min(p[2], x2) - max(p[0], x1))
        iy = max(0, min(p[3], y2) - max(p[1], y1))
        if ix * iy > 0.10 * pw * ph or ix * iy > 0.3 * vw * vh:
            return True
    return False


class RiderCLIP:
    """Zero-shot check on a context crop around a 'person': rider/passenger vs pedestrian."""
    RIDER = ["a person riding a motorcycle", "a motorcyclist wearing a helmet", "two people on a motorbike",
             "a person riding a bicycle", "a person sitting in a vehicle"]
    PED = ["a pedestrian walking on the street", "a person standing on the road", "a person crossing the street",
           "a person walking on the sidewalk"]

    def __init__(self):
        from transformers import CLIPModel, CLIPProcessor
        self.dev = "cuda" if torch.cuda.is_available() else "cpu"
        self.m = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(self.dev).eval()
        self.p = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
        with torch.no_grad():
            t = self.p(text=self.RIDER + self.PED, return_tensors="pt", padding=True).to(self.dev)
            f = self.m.get_text_features(**t)
            f = f if torch.is_tensor(f) else f.pooler_output
        self.t = f / f.norm(dim=-1, keepdim=True)

    @torch.no_grad()
    def __call__(self, img, boxes) -> np.ndarray:
        if not boxes:
            return np.array([])
        crops = []
        for x1, y1, x2, y2 in boxes:
            w, h = x2 - x1, y2 - y1
            X1, X2 = int(max(x1 - 0.5 * w, 0)), int(min(x2 + 0.5 * w, W))
            Y1, Y2 = int(max(y1 - 0.15 * h, 0)), int(min(y2 + 0.35 * h, H))
            crops.append(cv2.cvtColor(img[Y1:Y2, X1:X2], cv2.COLOR_BGR2RGB))
        x = self.p(images=crops, return_tensors="pt").to(self.dev)
        f = self.m.get_image_features(**x)
        f = f if torch.is_tensor(f) else f.pooler_output
        f = f / f.norm(dim=-1, keepdim=True)
        return (100 * f @ self.t.T).softmax(-1)[:, :len(self.RIDER)].sum(-1).float().cpu().numpy()


def lower_overlap(box, mask) -> float:
    x1, y1, x2, y2 = [int(round(v)) for v in box]
    x1, x2 = max(x1, 0), min(x2, W)
    y2 = min(y2, H)
    yl = max(int(y2 - 0.35 * (y2 - y1)), 0)
    if x2 <= x1 or y2 <= yl:
        return 0.0
    return float(mask[yl:y2, x1:x2].mean())


def dist_point_box(x, y, box) -> float:
    x1, y1, x2, y2 = box
    dx = max(x1 - x, 0, x - x2)
    dy = max(y1 - y, 0, y - y2)
    return math.hypot(dx, dy)


# =========================================================================== detection
def detect(cams: list[int], redetect: bool) -> pd.DataFrame:
    path = OUT / "objects_raw.csv.gz"
    if path.exists() and not redetect:
        return pd.read_csv(path, parse_dates=["timestamp"])
    imgs = list_images([str(c) for c in cams])
    model = YOLO(SCENE_WEIGHTS)
    dev = 0 if torch.cuda.is_available() else "cpu"
    rows = []
    recs = imgs.to_dict("records")
    for i in tqdm(range(0, len(recs), 8), desc="YOLO11x scene", unit="batch"):
        batch = recs[i:i + 8]
        ims = [imread_unicode(C.IMAGE_DIR / r["rel_path"]) for r in batch]
        ok = [k for k, im in enumerate(ims) if im is not None]
        if not ok:
            continue
        res = model.predict([ims[k] for k in ok], imgsz=SCENE_IMGSZ, conf=DETECT_CONF, iou=0.5, classes=list(COCO),
                            device=dev, half=dev == 0, verbose=False)
        for k, r in zip(ok, res):
            rec = batch[k]
            for (x1, y1, x2, y2), c, p in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.cls.cpu().numpy().astype(int),
                                              r.boxes.conf.cpu().numpy()):
                rows.append((rec["camera_id"], rec["timestamp"], rec["rel_path"], COCO[c], round(float(p), 3),
                             *[round(float(v), 1) for v in (x1, y1, x2, y2)]))
    df = pd.DataFrame(rows, columns=["camera_id", "timestamp", "rel_path", "cls", "conf", "x1", "y1", "x2", "y2"])
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, compression="gzip")
    return df


# =========================================================================== per-frame rules
def analyse_camera(cid: int, cfg: dict, objs: pd.DataFrame, rider_clip) -> tuple[pd.DataFrame, pd.DataFrame]:
    imgs = list_images([str(cid)])
    road = poly_mask(cfg["road"])
    cws = {n: poly_mask(p) for n, p in cfg["crosswalks"].items()}
    sig = cfg.get("signal")
    ctrl = sig["controls"] if sig else None

    # reference views (day / night) for camera-movement detection
    sample = imgs.iloc[np.linspace(0, len(imgs) - 1, 80).astype(int)]
    refs = {"day": [], "night": []}
    for r in sample.itertuples():
        im = imread_unicode(C.IMAGE_DIR / r.rel_path)
        if im is not None:
            refs["day" if cv2.cvtColor(im, cv2.COLOR_BGR2GRAY).mean() >= 80 else "night"].append(edge_map(im))
    refs = {k: np.median(np.stack(v), 0) for k, v in refs.items() if v}

    g_objs = dict(tuple(objs[objs.camera_id == cid].groupby("rel_path")))
    frames, objrows = [], []
    for r in tqdm(imgs.itertuples(), total=len(imgs), desc=f"rules cam {cid}", leave=False):
        img = imread_unicode(C.IMAGE_DIR / r.rel_path)
        if img is None:
            continue
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        bright = float(gray.mean())
        if gray.std() < C.BLANK_STD_THRES:
            continue
        em = edge_map(img)
        view_score = max(ncc(em, ref) for ref in refs.values())
        f = {"camera_id": cid, "timestamp": r.timestamp, "rel_path": r.rel_path, "brightness": round(bright, 1),
             "view_score": round(view_score, 3), "view_ok": view_score >= VIEW_NCC_MIN}
        if sig:
            seen, rp, gp = signal_state(img, sig)
            f.update(signal_seen=seen, veh_light=vehicle_light(sig, seen), sig_red_px=rp, sig_green_px=gp)

        o = g_objs.get(r.rel_path, pd.DataFrame(columns=objs.columns))
        two_wheel_any = [{"cls": v.cls, "box": (v.x1, v.y1, v.x2, v.y2), "conf": v.conf}
                         for v in o.itertuples() if v.cls in ("motorcycle", "bicycle")]
        o = o[o.conf >= SCENE_CONF]
        vehicles = [{"cls": v.cls, "box": (v.x1, v.y1, v.x2, v.y2), "conf": v.conf}
                    for v in o.itertuples() if v.cls in VEHICLES]
        on_road_veh = [v for v in vehicles if in_mask(road, (v["box"][0] + v["box"][2]) / 2, v["box"][3])]
        f["n_vehicles"] = len(vehicles)
        f["n_vehicles_on_road"] = len(on_road_veh)

        # ---- vehicles on crosswalks
        for name, m in cws.items():
            on = [v for v in vehicles if v["cls"] != "bicycle" and lower_overlap(v["box"], m) >= CW_OVERLAP]
            f[f"veh_on_{name}"] = len(on)
            for v in on:
                objrows.append({"camera_id": cid, "timestamp": r.timestamp, "kind": "vehicle_on_crosswalk",
                                "zone": name, "cls": v["cls"], "conf": v["conf"],
                                "x1": v["box"][0], "y1": v["box"][1], "x2": v["box"][2], "y2": v["box"][3]})
        if sig:
            f["veh_on_ctrl"] = f[f"veh_on_{ctrl}"]
            f["violation"] = f["veh_light"] == "red" and f["veh_on_ctrl"] > 0

        # ---- pedestrians
        n_cw = n_jay = n_side = n_conf = n_rider = 0
        persons = [p for p in o.itertuples() if p.cls == "person"] if "pedestrians" in cfg["tasks"] else []
        cand = []
        for p in persons:
            box = (p.x1, p.y1, p.x2, p.y2)
            if is_rider(box, two_wheel_any):
                n_rider += 1
            else:
                cand.append(p)
        # CLIP only for candidates standing on the carriageway (sidewalk people don't matter)
        on_rd = [p for p in cand if in_mask(road, (p.x1 + p.x2) / 2, p.y2)]
        pr = rider_clip(img, [(p.x1, p.y1, p.x2, p.y2) for p in on_rd]) if on_rd else []
        drop = {id(p) for p, v in zip(on_rd, pr) if v >= RIDER_CLIP_THRES}
        n_rider += len(drop)
        clip_p = {id(p): float(v) for p, v in zip(on_rd, pr)}
        for p in cand:
            if id(p) in drop:
                continue
            gx, gy = (p.x1 + p.x2) / 2, p.y2
            zone = next((n for n, m in cws.items() if in_mask(m, gx, gy)), None)
            if zone:
                kind = "ped_crosswalk"
                n_cw += 1
            elif in_mask(road, gx, gy):
                kind, zone = "ped_jaywalk", "road"
                n_jay += 1
            else:
                kind, zone = "ped_sidewalk", "sidewalk"
                n_side += 1
            dmin = min((dist_point_box(gx, gy, v["box"]) for v in on_road_veh), default=np.inf)
            conflict = kind != "ped_sidewalk" and dmin <= CONFLICT_PX
            n_conf += conflict
            objrows.append({"camera_id": cid, "timestamp": r.timestamp, "kind": kind, "zone": zone, "cls": "person",
                            "conf": p.conf, "x1": p.x1, "y1": p.y1, "x2": p.x2, "y2": p.y2,
                            "nearest_vehicle_px": round(dmin, 1) if np.isfinite(dmin) else np.nan,
                            "conflict": conflict, "clip_rider_p": clip_p.get(id(p), np.nan)})
        f.update(ped_crosswalk=n_cw, ped_jaywalk=n_jay, ped_sidewalk=n_side, ped_on_road=n_cw + n_jay,
                 ped_conflict=n_conf, riders_filtered=n_rider)
        frames.append(f)
    return pd.DataFrame(frames), pd.DataFrame(objrows)


# =========================================================================== evidence images
def draw_evidence(fr, objs: pd.DataFrame, cfg: dict, label: str) -> np.ndarray:
    img = imread_unicode(C.IMAGE_DIR / fr.rel_path)
    s = 3
    img = cv2.resize(img, (W * s, H * s))
    ov = img.copy()
    for name, p in cfg["crosswalks"].items():
        cv2.fillPoly(ov, [np.int32(np.array(p) * s)], (0, 0, 255) if name == cfg.get("signal", {}).get("controls")
                     else (0, 140, 255))
    img = cv2.addWeighted(ov, 0.25, img, 0.75, 0)
    cv2.polylines(img, [np.int32(np.array(cfg["road"]) * s)], True, (255, 255, 0), 1)
    sig = cfg.get("signal")
    if sig:
        x1, y1, x2, y2 = sig.get("roi") or [sig["top"][0], sig["top"][1], sig["bottom"][2], sig["bottom"][3]]
        cv2.rectangle(img, (x1 * s, y1 * s), (x2 * s, y2 * s), (0, 255, 0), 2)
    col = {"vehicle_on_crosswalk": (0, 0, 255), "ped_crosswalk": (0, 255, 0), "ped_jaywalk": (0, 165, 255),
           "ped_sidewalk": (180, 180, 180)}
    for o in objs.itertuples():
        c = (255, 0, 255) if getattr(o, "conflict", False) is True else col.get(o.kind, (255, 255, 255))
        cv2.rectangle(img, (int(o.x1 * s), int(o.y1 * s)), (int(o.x2 * s), int(o.y2 * s)), c, 2)
        cv2.putText(img, o.cls if o.kind == "vehicle_on_crosswalk" else o.kind.replace("ped_", ""),
                    (int(o.x1 * s), int(o.y1 * s) - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, c, 1, cv2.LINE_AA)
    cv2.rectangle(img, (0, 0), (W * s, 26), (0, 0, 0), -1)
    cv2.putText(img, label, (6, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    return img


def save_evidence(frames: pd.DataFrame, objs: pd.DataFrame, cfgs: dict, per_cam: int = 12) -> None:
    EVID.mkdir(parents=True, exist_ok=True)
    for f in EVID.glob("*.jpg"):
        f.unlink()
    for cid, cfg in cfgs.items():
        fc = frames[(frames.camera_id == cid) & frames.view_ok]
        oc = objs[objs.camera_id == cid] if len(objs) else objs
        picks = []
        if "violation" in fc:
            v = fc[fc.violation == True].sort_values("veh_on_ctrl", ascending=False)  # noqa: E712
            picks += [("violation", r) for r in v.head(per_cam).itertuples()]
        if "pedestrians" not in cfg["tasks"]:
            c = j = fc.iloc[0:0]
            for kind, r in picks:
                o = oc[oc.timestamp == r.timestamp]
                light = f" | vehicle light: {r.veh_light}" if hasattr(r, "veh_light") else ""
                label = f"cam {cid} {r.timestamp:%a %d %b %H:%M} | {kind}{light} | veh on crosswalk {getattr(r, 'veh_on_ctrl', '-')}"
                imwrite_unicode(EVID / f"{cid}_{kind}_{r.timestamp:%Y%m%d_%H%M%S}.jpg", draw_evidence(r, o, cfg, label))
            continue
        c = fc[fc.ped_conflict > 0].sort_values("ped_conflict", ascending=False)
        picks += [("conflict", r) for r in c.head(per_cam).itertuples()]
        j = fc[(fc.ped_jaywalk > 0) & (fc.ped_conflict == 0)].sort_values("ped_jaywalk", ascending=False)
        picks += [("jaywalk", r) for r in j.head(per_cam // 2).itertuples()]
        for kind, r in picks:
            o = oc[oc.timestamp == r.timestamp]
            light = f" | vehicle light: {r.veh_light}" if hasattr(r, "veh_light") else ""
            label = (f"cam {cid} {r.timestamp:%a %d %b %H:%M} | {kind}{light} | "
                     f"veh on crosswalk {getattr(r, 'veh_on_ctrl', '-')} | ped on road {r.ped_on_road}")
            imwrite_unicode(EVID / f"{cid}_{kind}_{r.timestamp:%Y%m%d_%H%M%S}.jpg", draw_evidence(r, o, cfg, label))


# =========================================================================== summary
def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (c - h, c + h)


def summarise(frames: pd.DataFrame, objs: pd.DataFrame, cfgs: dict) -> dict:
    out = {}
    fr = frames[frames.view_ok & frames.timestamp.dt.hour.between(*C.ANALYSIS_HOURS)].copy()
    fr["hour"] = fr.timestamp.dt.hour
    for cid, cfg in cfgs.items():
        f = fr[fr.camera_id == cid]
        s = {"name": cfg["name"], "frames_total": int((frames.camera_id == cid).sum()),
             "frames_used": int(len(f)), "frames_view_moved": int(((frames.camera_id == cid) & ~frames.view_ok).sum())}
        if cfg.get("signal") and "veh_light" in f and f.veh_light.notna().any():
            red = f[f.veh_light == "red"]
            grn = f[f.veh_light == "green"]
            k, n = int(red.violation.sum()), len(red)
            lo, hi = wilson(k, n)
            vo = objs[(objs.camera_id == cid) & (objs.kind == "vehicle_on_crosswalk") &
                      (objs.zone == cfg["signal"]["controls"])]
            vo = vo[vo.timestamp.isin(red.timestamp)]
            s["blocking"] = {
                "signal_type": cfg["signal"]["type"], "controlled_crosswalk": cfg["signal"]["controls"],
                "frames_vehicle_red": n, "frames_vehicle_green": int(len(grn)),
                "frames_signal_unknown": int((f.veh_light == "unknown").sum()),
                "violation_frames": k, "violation_rate_red": k / n if n else None, "violation_rate_ci95": [lo, hi],
                "mean_vehicles_on_crosswalk_red": float(red.veh_on_ctrl.mean()) if n else None,
                "mean_vehicles_on_crosswalk_green": float(grn.veh_on_ctrl.mean()) if len(grn) else None,
                "violating_vehicle_types": vo.cls.value_counts().to_dict(),
                "violation_rate_by_hour": red.groupby("hour").violation.mean().round(3).to_dict(),
                "violation_rate_weekday": float(red[red.timestamp.dt.dayofweek < 5].violation.mean()),
                "violation_rate_weekend": float(red[red.timestamp.dt.dayofweek >= 5].violation.mean()),
            }
        if "pedestrians" not in cfg["tasks"]:
            out[str(cid)] = s
            continue
        po = objs[(objs.camera_id == cid) & objs.kind.isin(["ped_crosswalk", "ped_jaywalk"])] if len(objs) else objs
        po = po[po.timestamp.isin(f.timestamp)] if len(po) else po
        n_road = len(po)
        s["pedestrians"] = {
            "ped_on_road_detections": int(n_road),
            "on_crosswalk": int((po.kind == "ped_crosswalk").sum()) if n_road else 0,
            "jaywalking": int((po.kind == "ped_jaywalk").sum()) if n_road else 0,
            "share_jaywalking": float((po.kind == "ped_jaywalk").mean()) if n_road else None,
            "near_conflicts": int(po.conflict.sum()) if n_road else 0,
            "share_in_conflict": float(po.conflict.mean()) if n_road else None,
            "frames_with_ped_on_road": int((f.ped_on_road > 0).sum()),
            "share_frames_with_ped_on_road": float((f.ped_on_road > 0).mean()) if len(f) else None,
            "frames_with_conflict": int((f.ped_conflict > 0).sum()),
            "mean_vehicles_when_ped_on_road": float(f[f.ped_on_road > 0].n_vehicles_on_road.mean())
            if (f.ped_on_road > 0).any() else None,
            "ped_on_road_by_hour": f.groupby("hour").ped_on_road.mean().round(3).to_dict(),
            "conflict_by_hour": f.groupby("hour").ped_conflict.sum().astype(int).to_dict(),
        }
        if "signal_seen" in f and cfg.get("signal", {}).get("type") == "pedestrian":
            # do pedestrians cross on the red man?
            ctrl = cfg["signal"]["controls"]
            pc = po[(po.zone == ctrl)]
            light = f.set_index("timestamp").signal_seen
            pc = pc.assign(ped_light=pc.timestamp.map(light))
            s["pedestrians"]["crossing_on_red_man"] = int((pc.ped_light == "red").sum())
            s["pedestrians"]["crossing_on_green_man"] = int((pc.ped_light == "green").sum())
        out[str(cid)] = s
    return out


def figures(frames: pd.DataFrame, summary: dict) -> None:
    from spatial_analysis import TEXT2  # noqa: F401  (plot style)
    fr = frames[frames.view_ok & frames.timestamp.dt.hour.between(*C.ANALYSIS_HOURS)].copy()
    fr["hour"] = fr.timestamp.dt.hour
    blk = [c for c, s in summary.items() if "blocking" in s]
    if blk:
        fig, axes = plt.subplots(1, len(blk), figsize=(6.5 * len(blk), 4.2), squeeze=False)
        for ax, cid in zip(axes[0], blk):
            f = fr[(fr.camera_id == int(cid)) & (fr.veh_light == "red")]
            g = f.groupby("hour").agg(rate=("violation", "mean"), n=("violation", "size"))
            ax.bar(g.index, 100 * g.rate, color="#c42b2c", width=0.7)
            for h, r in g.iterrows():
                ax.text(h, 100 * r.rate + 1, f"n={int(r.n)}", ha="center", fontsize=7, color="#666666")
            b = summary[cid]["blocking"]
            ax.set_title(f"cam {cid} {summary[cid]['name']}\nvehicles on zebra during red: "
                         f"{100 * b['violation_rate_red']:.0f}% of red-light snapshots")
            ax.set_xticks(g.index, [f"{h:02d}" for h in g.index])
            ax.set_xlabel("Hour of day")
            ax.set_ylabel("% red-light snapshots with violation")
            ax.grid(axis="y")
        fig.savefig(C.FIG_DIR / "scene_blocking_by_hour.png")
        plt.close(fig)

    cams = [c for c in summary if "pedestrians" in summary[c]]
    if not cams:
        return
    fig, axes = plt.subplots(1, len(cams), figsize=(9 * len(cams), 4.2), squeeze=False)
    for ax, cid in zip(axes[0], cams):
        f = fr[fr.camera_id == int(cid)]
        g = f.groupby("hour")[["ped_crosswalk", "ped_jaywalk"]].sum()
        ax.bar(g.index, g.ped_crosswalk, color="#00b894", width=0.7, label="on crosswalk")
        ax.bar(g.index, g.ped_jaywalk, bottom=g.ped_crosswalk, color="#f47230", width=0.7, label="outside crosswalk")
        conf = f.groupby("hour").ped_conflict.sum()
        ax.plot(conf.index, conf.values, color="#191919", marker="o", ms=4, lw=1.5, label="near-conflict")
        ax.set_xticks(g.index, [f"{h:02d}" for h in g.index])
        ax.set_title(f"cam {cid} {summary[cid]['name']}: pedestrians on carriageway")
        ax.set_xlabel("Hour of day")
        ax.set_ylabel("Detections (week total)")
        ax.legend(frameon=False, fontsize=8)
        ax.grid(axis="y")
    fig.savefig(C.FIG_DIR / "scene_pedestrians_by_hour.png")
    plt.close(fig)


def main(cameras: list[int] | None = None, redetect: bool = False) -> dict:
    cfgs = load_cfg()
    if cameras:
        cfgs = {k: v for k, v in cfgs.items() if k in cameras}
    OUT.mkdir(parents=True, exist_ok=True)
    C.FIG_DIR.mkdir(parents=True, exist_ok=True)
    objs_raw = detect(list(cfgs), redetect)
    allf, allo = [], []
    rider_clip = RiderCLIP()
    for cid, cfg in cfgs.items():
        f, o = analyse_camera(cid, cfg, objs_raw, rider_clip)
        allf.append(f)
        allo.append(o)
    frames = pd.concat(allf, ignore_index=True)
    objs = pd.concat(allo, ignore_index=True)
    frames.to_csv(OUT / "frames.csv", index=False)
    objs.to_csv(OUT / "objects.csv.gz", index=False, compression="gzip")
    summary = summarise(frames, objs, cfgs)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    save_evidence(frames, objs, cfgs)
    figures(frames, summary)
    print(json.dumps(summary, indent=2, ensure_ascii=False, default=str))
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cameras", nargs="*", type=int)
    ap.add_argument("--redetect", action="store_true")
    a = ap.parse_args()
    main(a.cameras, a.redetect)
