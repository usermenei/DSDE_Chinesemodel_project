"""
Step 5 - Public transport: taxis (from YOLO 'car' boxes) and buses (YOLO 'bus').

Bangkok taxis are painted in vivid colours (pink, green-yellow, yellow, orange) unlike private cars
(mostly white / silver / black / grey). Two-stage classifier per car box:
  1. colour gate  - share of vivid pixels in taxi hues (HSV) inside the box centre
  2. CLIP zero-shot verification (openai/clip-vit-base-patch32) - "taxi" prompts vs "private car" prompts,
     which removes red private cars, orange objects, etc.
Small boxes (< MIN_AREA px) and dark frames are counted as 'unclassifiable'.

Outputs
  output/detections/car_types.csv.gz          per car box: colour score, CLIP prob, is_taxi
  output/detections/public_transport_counts.csv  per image: n_taxi, n_car_classified, n_bus, ...
  output/public_transport/*.csv, figures/pt_*.png, taxi_samples.jpg (visual QA)

  python public_transport.py
"""
from __future__ import annotations

import json
import time
from concurrent.futures import ThreadPoolExecutor

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

import config as C
from detect_vehicles import imread_unicode, imwrite_unicode

OUT = C.OUT_DIR / "public_transport"
TYPES_CSV = C.DET_DIR / "car_types.csv.gz"
PT_COUNTS_CSV = C.DET_DIR / "public_transport_counts.csv"
MIN_AREA = 400            # px on the 352x288 frame
MIN_BRIGHTNESS = 70       # darker frames -> colours unreliable
COLOR_GATE = 0.06
CLIP_THRES = 0.70
STRONG_COLOR, STRONG_CLIP = 0.30, 0.40
CLIP_MODEL = "openai/clip-vit-base-patch32"
TAXI_PROMPTS = ["a photo of a taxi", "a photo of a pink taxi", "a photo of a green and yellow taxi",
                "a photo of a yellow taxi", "a photo of an orange taxi", "a photo of a blue taxi"]
OTHER_PROMPTS = ["a photo of a private car", "a photo of a red car", "a photo of a white car",
                 "a photo of a black car", "a photo of a silver car", "a photo of a pickup truck", "a photo of a van"]
HUES = {"pink": (140, 175), "orange": (8, 19), "yellow": (20, 34), "green": (35, 85)}


def colour_features(crop: np.ndarray) -> tuple[float, str]:
    h, w = crop.shape[:2]
    c = crop[int(h * .15):max(int(h * .85), 1), int(w * .15):max(int(w * .85), 1)]
    hsv = cv2.cvtColor(c, cv2.COLOR_BGR2HSV).reshape(-1, 3).astype(int)
    H, S, V = hsv.T
    vivid = (S >= 90) & (V >= 70)
    fr = {k: float(((H >= lo) & (H <= hi) & vivid).mean()) for k, (lo, hi) in HUES.items()}
    tot = sum(fr.values())
    hue = max(fr, key=fr.get)
    if hue in ("green", "yellow") and fr["green"] > 0.03 and fr["yellow"] > 0.03:
        hue = "green-yellow"
    return tot, hue


class ClipVerifier:
    def __init__(self):
        from transformers import CLIPModel, CLIPProcessor
        self.dev = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = CLIPModel.from_pretrained(CLIP_MODEL).to(self.dev).eval()
        self.proc = CLIPProcessor.from_pretrained(CLIP_MODEL)
        with torch.no_grad():
            t = self.proc(text=TAXI_PROMPTS + OTHER_PROMPTS, return_tensors="pt", padding=True).to(self.dev)
            f = self._feat(self.model.get_text_features(**t))
        self.text = f / f.norm(dim=-1, keepdim=True)

    @staticmethod
    def _feat(o):
        return o if torch.is_tensor(o) else o.pooler_output

    @torch.no_grad()
    def __call__(self, crops: list[np.ndarray]) -> np.ndarray:
        out = []
        for i in range(0, len(crops), 256):
            ims = [cv2.cvtColor(c, cv2.COLOR_BGR2RGB) for c in crops[i:i + 256]]
            x = self.proc(images=ims, return_tensors="pt").to(self.dev)
            f = self._feat(self.model.get_image_features(**x))
            f = f / f.norm(dim=-1, keepdim=True)
            p = (100 * f @ self.text.T).softmax(-1)[:, :len(TAXI_PROMPTS)].sum(-1)
            out.append(p.float().cpu().numpy())
        return np.concatenate(out) if out else np.array([])


# =========================================================================== classification
def classify() -> pd.DataFrame:
    boxes = pd.read_csv(C.BOXES_CSV, parse_dates=["timestamp"])
    counts = pd.read_csv(C.COUNTS_CSV, parse_dates=["timestamp"]).drop_duplicates("rel_path", keep="last")
    counts = counts[counts["valid"].astype(bool)][["camera_id", "timestamp", "rel_path", "brightness"]]
    cars = boxes[boxes.cls == "car"].merge(counts, on=["camera_id", "timestamp"])
    cars["area"] = (cars.x2 - cars.x1) * 352 * (cars.y2 - cars.y1) * 288
    cars["classifiable"] = (cars.area >= MIN_AREA) & (cars.brightness >= MIN_BRIGHTNESS)
    todo = cars[cars.classifiable]
    print(f"Car boxes: {len(cars):,}  classifiable: {len(todo):,}")

    clip = ClipVerifier()
    color_score = pd.Series(np.nan, index=cars.index)
    hue = pd.Series("", index=cars.index, dtype=object)
    clip_p = pd.Series(np.nan, index=cars.index)
    pending_idx, pending_crops = [], []

    def work(item):
        rel, grp = item
        img = imread_unicode(C.IMAGE_DIR / rel)
        res = []
        if img is None:
            return res
        h, w = img.shape[:2]
        for r in grp.itertuples():
            x1, y1, x2, y2 = int(r.x1 * w), int(r.y1 * h), int(r.x2 * w), int(r.y2 * h)
            crop = img[max(y1, 0):y2, max(x1, 0):x2]
            if crop.size == 0:
                continue
            tot, hu = colour_features(crop)
            res.append((r.Index, tot, hu, crop if tot >= COLOR_GATE else None))
        return res

    groups = list(todo.groupby("rel_path"))
    with ThreadPoolExecutor(C.NUM_LOADERS) as pool:
        for res in tqdm(pool.map(work, groups), total=len(groups), unit="img", desc="colour"):
            for idx, tot, hu, crop in res:
                color_score[idx], hue[idx] = tot, hu
                if crop is not None:
                    pending_idx.append(idx)
                    pending_crops.append(crop)
            if len(pending_crops) >= 2048:
                clip_p[pending_idx] = clip(pending_crops)
                pending_idx, pending_crops = [], []
    if pending_crops:
        clip_p[pending_idx] = clip(pending_crops)

    cars["color_score"], cars["hue"], cars["clip_taxi_p"] = color_score, hue, clip_p
    cars["is_taxi"] = cars.classifiable & (
        ((cars.color_score >= COLOR_GATE) & (cars.clip_taxi_p >= CLIP_THRES)) |
        ((cars.color_score >= STRONG_COLOR) & (cars.clip_taxi_p >= STRONG_CLIP)))
    cars["taxi_color"] = np.where(cars.is_taxi, cars.hue, "")
    cols = ["camera_id", "timestamp", "x1", "y1", "x2", "y2", "conf", "area", "classifiable",
            "color_score", "hue", "clip_taxi_p", "is_taxi", "taxi_color"]
    cars[cols].round({c: 4 for c in ["x1", "y1", "x2", "y2", "color_score", "clip_taxi_p"]}).to_csv(
        TYPES_CSV, index=False, compression="gzip")

    # per image counts
    per = cars.groupby(["camera_id", "timestamp"]).agg(
        n_car_all=("is_taxi", "size"), n_car_classified=("classifiable", "sum"), n_taxi=("is_taxi", "sum"))
    for col in ["pink", "green-yellow", "yellow", "orange", "green"]:
        per[f"n_taxi_{col}"] = cars[cars.taxi_color == col].groupby(["camera_id", "timestamp"]).size()
    nb = boxes[boxes.cls == "bus"].groupby(["camera_id", "timestamp"]).size().rename("n_bus")
    pt = counts.set_index(["camera_id", "timestamp"]).join(per).join(nb).reset_index()
    fill = [c for c in pt.columns if c.startswith("n_")]
    pt[fill] = pt[fill].fillna(0).astype(int)
    pt["n_public"] = pt.n_taxi + pt.n_bus
    pt.to_csv(PT_COUNTS_CSV, index=False)
    _qa_montage(cars)
    return pt


def _qa_montage(cars: pd.DataFrame, n: int = 60) -> None:
    """Random taxi / rejected-candidate crops for eyeballing precision."""
    tiles = []
    for flag in (True, False):
        s = cars[(cars.is_taxi == flag) & (cars.color_score >= COLOR_GATE)]
        s = s.sample(min(n, len(s)), random_state=0)
        row = []
        for r in s.itertuples():
            img = imread_unicode(C.IMAGE_DIR / r.rel_path)
            h, w = img.shape[:2]
            crop = img[int(r.y1 * h):int(r.y2 * h), int(r.x1 * w):int(r.x2 * w)]
            t = cv2.resize(crop, (72, 54))
            cv2.putText(t, f"{r.clip_taxi_p:.2f}", (2, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.3, (255, 255, 255), 1)
            row.append(t)
        while len(row) % 12:
            row.append(np.zeros((54, 72, 3), np.uint8))
        tiles.append(np.vstack([np.hstack(row[i:i + 12]) for i in range(0, len(row), 12)]))
        tiles.append(np.full((8, 72 * 12, 3), 255, np.uint8))
    imwrite_unicode(C.FIG_DIR / "taxi_samples.jpg", np.vstack(tiles))


# =========================================================================== analysis
def analyse(pt: pd.DataFrame) -> dict:
    OUT.mkdir(parents=True, exist_ok=True)
    info = pd.read_csv(C.CCTV_INFO)[["camera_id", "location", "location_en", "latitude", "longitude"]]
    pt = pt[pt.timestamp.dt.hour.between(*C.ANALYSIS_HOURS)].copy()
    pt["hour"] = pt.timestamp.dt.hour
    pt["is_weekend"] = pt.timestamp.dt.dayofweek >= 5
    day = pt[pt.brightness >= MIN_BRIGHTNESS]

    cam = pt.groupby("camera_id").agg(mean_bus=("n_bus", "mean"), frames=("n_bus", "size")).join(
        day.groupby("camera_id").agg(mean_taxi=("n_taxi", "mean"), taxi=("n_taxi", "sum"),
                                     classified=("n_car_classified", "sum")))
    cam["taxi_share"] = cam.taxi / cam.classified.replace(0, np.nan)
    cam = info.merge(cam.reset_index(), on="camera_id")
    cam.sort_values("mean_taxi", ascending=False).to_csv(OUT / "camera_public_transport.csv", index=False,
                                                         encoding="utf-8-sig")
    hourly = pt.groupby("hour").agg(bus=("n_bus", "mean")).join(
        day.groupby("hour").agg(taxi=("n_taxi", "mean"), taxi_sum=("n_taxi", "sum"), cls=("n_car_classified", "sum")))
    hourly["taxi_share"] = hourly.taxi_sum / hourly.cls
    hourly.to_csv(OUT / "hourly_public_transport.csv")
    wk = day.groupby("is_weekend").agg(taxi=("n_taxi", "mean"), t=("n_taxi", "sum"), c=("n_car_classified", "sum"))
    wk["share"] = wk.t / wk.c
    colors = {c: int(pt[f"n_taxi_{c}"].sum()) for c in ["pink", "green-yellow", "yellow", "orange", "green"]}

    s = {
        "car_boxes_classified_daytime": int(day.n_car_classified.sum()),
        "taxis_detected": int(day.n_taxi.sum()),
        "taxi_share_of_cars": float(day.n_taxi.sum() / day.n_car_classified.sum()),
        "taxi_colour_counts": colors,
        "bus_detections": int(pt.n_bus.sum()),
        "mean_bus_per_frame": float(pt.n_bus.mean()),
        "mean_taxi_per_frame_daytime": float(day.n_taxi.mean()),
        "taxi_peak_hour": int(hourly.taxi.idxmax()), "bus_peak_hour": int(hourly.bus.idxmax()),
        "taxi_share_weekday": float(wk.loc[False, "share"]) if False in wk.index else None,
        "taxi_share_weekend": float(wk.loc[True, "share"]) if True in wk.index else None,
        "top_taxi_cameras": cam.nlargest(5, "mean_taxi")[["camera_id", "location_en", "mean_taxi", "taxi_share"]]
        .round(3).to_dict("records"),
        "top_bus_cameras": cam.nlargest(5, "mean_bus")[["camera_id", "location_en", "mean_bus"]].round(3).to_dict("records"),
        "method": f"YOLO car box -> HSV taxi-colour gate (>={COLOR_GATE}) -> CLIP zero-shot (>={CLIP_THRES}); "
                  f"daytime frames (brightness >= {MIN_BRIGHTNESS}) and boxes >= {MIN_AREA}px only",
    }
    (OUT / "summary.json").write_text(json.dumps(s, indent=2, ensure_ascii=False), encoding="utf-8")

    from spatial_analysis import TEXT2  # noqa: F401  (applies plot style)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    ax = axes[0]
    ax.plot(hourly.index, hourly.taxi, color="#f2a600", lw=2, marker="o", ms=4, label="Taxi / frame")
    ax.plot(hourly.index, hourly.bus, color="#00b894", lw=2, marker="o", ms=4, label="Bus / frame")
    ax.set_xticks(hourly.index, [f"{h:02d}" for h in hourly.index])
    ax.set_xlabel("Hour of day")
    ax.set_ylabel("Mean per frame (all cameras)")
    ax.set_title("Public transport in view by hour")
    ax.legend(frameon=False)
    ax.grid(axis="y")
    ax = axes[1]
    pal = {"pink": "#ee7fac", "green-yellow": "#7cb518", "yellow": "#f2c200", "orange": "#f47230", "green": "#008a17"}
    cs = pd.Series(colors).sort_values()
    ax.barh(cs.index, cs.values, color=[pal[c] for c in cs.index], height=0.6)
    for y, v in enumerate(cs.values):
        ax.text(v, y, f" {v:,}", va="center", fontsize=9)
    ax.set_title(f"Taxi colours detected (taxi = {s['taxi_share_of_cars']:.1%} of classified cars)")
    ax.set_xlabel("Taxi detections")
    fig.savefig(C.FIG_DIR / "pt_hourly_colours.png")
    plt.close(fig)
    return s


def main(reclassify: bool = False) -> None:
    C.FIG_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    if PT_COUNTS_CSV.exists() and TYPES_CSV.exists() and not reclassify:
        pt = pd.read_csv(PT_COUNTS_CSV, parse_dates=["timestamp"])
        if not (C.FIG_DIR / "taxi_samples.jpg").exists():
            cars = pd.read_csv(TYPES_CSV, parse_dates=["timestamp"]).merge(
                pd.read_csv(C.COUNTS_CSV, usecols=["camera_id", "timestamp", "rel_path"], parse_dates=["timestamp"])
                .drop_duplicates(["camera_id", "timestamp"]), on=["camera_id", "timestamp"])
            _qa_montage(cars)
    else:
        pt = classify()
    s = analyse(pt)
    print(json.dumps(s, indent=2, ensure_ascii=False))
    print(f"done in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--reclassify", action="store_true")
    main(ap.parse_args().reclassify)
