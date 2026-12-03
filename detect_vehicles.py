"""
Step 1 - AI vehicle detection on every CCTV frame (YOLO11, COCO classes).

For each image it writes
  output/detections/image_counts.csv : camera_id, timestamp, n_car, n_motorcycle, n_bus, n_truck, n_total, pcu, ...
  output/detections/boxes.csv.gz     : every detected vehicle box (normalised xyxy) for in-frame heatmaps
and saves a few annotated frames in output/annotated_samples/ for visual QA.

The script is resumable: re-running skips images already in image_counts.csv.

Usage:
  python detect_vehicles.py                    # all cameras
  python detect_vehicles.py --limit 500        # quick test
  python detect_vehicles.py --weights yolo11x.pt --batch 16
"""
from __future__ import annotations

import argparse
import random
import re
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm
from ultralytics import YOLO
from ultralytics.utils import LOGGER

import config as C

LOGGER.setLevel("ERROR")   # silence per-batch deprecation warnings

FNAME_RE = re.compile(r"_(\d{8})_(\d{6})\.(?:jpe?g|png)$", re.IGNORECASE)
COLORS = {"car": (0, 200, 0), "motorcycle": (0, 165, 255), "bus": (255, 0, 0), "truck": (0, 0, 255)}


# --------------------------------------------------------------------------- io helpers
def imread_unicode(path: Path) -> np.ndarray | None:
    """cv2.imread cannot open non-ASCII (Thai) paths on Windows, so decode from bytes."""
    try:
        buf = np.fromfile(str(path), dtype=np.uint8)
        return cv2.imdecode(buf, cv2.IMREAD_COLOR)
    except Exception:
        return None


def imwrite_unicode(path: Path, img: np.ndarray) -> None:
    ok, buf = cv2.imencode(path.suffix, img)
    if ok:
        buf.tofile(str(path))


def list_images(cameras: list[str] | None) -> pd.DataFrame:
    rows = []
    for cam_dir in sorted(C.IMAGE_DIR.iterdir()):
        if not cam_dir.is_dir() or (cameras and cam_dir.name not in cameras):
            continue
        for p in cam_dir.iterdir():
            m = FNAME_RE.search(p.name)
            if not m:
                continue
            ts = datetime.strptime(m.group(1) + m.group(2), "%Y%m%d%H%M%S")
            rows.append((int(cam_dir.name), ts, str(p.relative_to(C.IMAGE_DIR))))
    df = pd.DataFrame(rows, columns=["camera_id", "timestamp", "rel_path"])
    return df.sort_values(["camera_id", "timestamp"]).reset_index(drop=True)


# --------------------------------------------------------------------------- drawing
def draw_boxes(img: np.ndarray, boxes: list[tuple]) -> np.ndarray:
    out = img.copy()
    h, w = out.shape[:2]
    for name, conf, x1, y1, x2, y2 in boxes:
        p1, p2 = (int(x1 * w), int(y1 * h)), (int(x2 * w), int(y2 * h))
        cv2.rectangle(out, p1, p2, COLORS[name], 1)
        cv2.putText(out, f"{name[:4]} {conf:.2f}", (p1[0], max(p1[1] - 2, 8)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.3, COLORS[name], 1, cv2.LINE_AA)
    counts = {k: sum(b[0] == k for b in boxes) for k in COLORS}
    label = "  ".join(f"{k}:{v}" for k, v in counts.items()) + f"  total:{len(boxes)}"
    cv2.rectangle(out, (0, 0), (w, 14), (0, 0, 0), -1)
    cv2.putText(out, label, (3, 10), cv2.FONT_HERSHEY_SIMPLEX, 0.33, (255, 255, 255), 1, cv2.LINE_AA)
    return out


# --------------------------------------------------------------------------- main loop
def run(args: argparse.Namespace) -> None:
    for d in (C.DET_DIR, C.SAMPLE_DIR):
        d.mkdir(parents=True, exist_ok=True)

    images = list_images(args.cameras)
    print(f"Found {len(images):,} images from {images.camera_id.nunique()} cameras")

    done = set()
    if C.COUNTS_CSV.exists():
        done = set(pd.read_csv(C.COUNTS_CSV, usecols=["rel_path"]).rel_path)
        print(f"Resuming: {len(done):,} images already processed")
    todo = images[~images.rel_path.isin(done)]
    if args.limit:
        todo = todo.sample(min(args.limit, len(todo)), random_state=0).sort_index()
    if todo.empty:
        print("Nothing to do.")
        return

    rng = random.Random(42)
    sample_set = set(rng.sample(list(todo.rel_path), min(C.N_ANNOTATED_SAMPLES, len(todo))))

    device = 0 if torch.cuda.is_available() else "cpu"
    half = device == 0
    print(f"Device: {torch.cuda.get_device_name(0) if half else 'CPU'} | weights: {args.weights}")
    model = YOLO(args.weights)
    cls_ids = list(C.VEHICLE_CLASSES)

    records = todo.to_dict("records")
    batches = [records[i:i + args.batch] for i in range(0, len(records), args.batch)]
    write_header_counts = not C.COUNTS_CSV.exists()
    write_header_boxes = not C.BOXES_CSV.exists()

    pool = ThreadPoolExecutor(C.NUM_LOADERS)

    def load(batch):
        return list(pool.map(lambda r: imread_unicode(C.IMAGE_DIR / r["rel_path"]), batch))

    t0 = time.time()
    pending = pool.submit(load, batches[0])
    pbar = tqdm(total=len(records), unit="img")
    count_rows, box_rows = [], []

    for bi, batch in enumerate(batches):
        imgs = pending.result()
        if bi + 1 < len(batches):                     # prefetch next batch while GPU works
            pending = pool.submit(load, batches[bi + 1])

        valid_idx = [i for i, im in enumerate(imgs) if im is not None]
        results = {}
        if valid_idx:
            preds = model.predict([imgs[i] for i in valid_idx], imgsz=args.imgsz, conf=args.conf,
                                  iou=C.IOU_THRES, classes=cls_ids, device=device, half=half,
                                  verbose=False)
            results = dict(zip(valid_idx, preds))

        for i, rec in enumerate(batch):
            img = imgs[i]
            row = {"camera_id": rec["camera_id"], "timestamp": rec["timestamp"], "rel_path": rec["rel_path"]}
            row.update({f"n_{n}": 0 for n in C.VEHICLE_CLASSES.values()})
            if img is None:
                row.update(n_total=0, pcu=0.0, mean_conf=np.nan, brightness=np.nan, valid=False, status="unreadable")
                count_rows.append(row)
                continue

            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            blank = float(gray.std()) < C.BLANK_STD_THRES
            boxes = []
            r = results.get(i)
            if r is not None and len(r.boxes):
                xyxyn = r.boxes.xyxyn.cpu().numpy()
                cls = r.boxes.cls.cpu().numpy().astype(int)
                conf = r.boxes.conf.cpu().numpy()
                for (x1, y1, x2, y2), c, p in zip(xyxyn, cls, conf):
                    name = C.VEHICLE_CLASSES[c]
                    boxes.append((name, float(p), float(x1), float(y1), float(x2), float(y2)))
                    row[f"n_{name}"] += 1
                    box_rows.append((rec["camera_id"], rec["timestamp"], name, round(float(p), 3),
                                     round(float(x1), 4), round(float(y1), 4), round(float(x2), 4), round(float(y2), 4)))
            row["n_total"] = len(boxes)
            row["pcu"] = sum(C.PCU[b[0]] for b in boxes)
            row["mean_conf"] = float(np.mean([b[1] for b in boxes])) if boxes else np.nan
            row["brightness"] = float(gray.mean())
            row["valid"] = not blank
            row["status"] = "blank" if blank else "ok"
            count_rows.append(row)

            if rec["rel_path"] in sample_set:
                ts = rec["timestamp"].strftime("%Y%m%d_%H%M%S")
                imwrite_unicode(C.SAMPLE_DIR / f"{rec['camera_id']}_{ts}.jpg", draw_boxes(img, boxes))

        pbar.update(len(batch))

        # flush every ~50 batches so progress survives interruption
        if (bi + 1) % 50 == 0 or bi + 1 == len(batches):
            pd.DataFrame(count_rows).to_csv(C.COUNTS_CSV, mode="a", header=write_header_counts, index=False)
            if box_rows:
                pd.DataFrame(box_rows, columns=["camera_id", "timestamp", "cls", "conf", "x1", "y1", "x2", "y2"]) \
                  .to_csv(C.BOXES_CSV, mode="a", header=write_header_boxes, index=False, compression="gzip")
                write_header_boxes = False
            write_header_counts = False
            count_rows, box_rows = [], []

    pbar.close()
    pool.shutdown()
    dt = time.time() - t0
    print(f"Done: {len(records):,} images in {dt/60:.1f} min ({len(records)/dt:.1f} img/s)")
    print(f"-> {C.COUNTS_CSV}\n-> {C.BOXES_CSV}\n-> {C.SAMPLE_DIR}")


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", default=C.YOLO_WEIGHTS)
    ap.add_argument("--imgsz", type=int, default=C.IMG_SIZE)
    ap.add_argument("--conf", type=float, default=C.CONF_THRES)
    ap.add_argument("--batch", type=int, default=C.BATCH_SIZE)
    ap.add_argument("--limit", type=int, default=0, help="process only N random images (testing)")
    ap.add_argument("--cameras", nargs="*", help="camera folder names to process (default: all)")
    return ap.parse_args()


if __name__ == "__main__":
    run(parse_args())
