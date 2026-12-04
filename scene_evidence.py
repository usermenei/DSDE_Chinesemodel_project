"""Render saved scene detections without loading inference models."""
import cv2
import numpy as np
import pandas as pd
import config as C
from image_utils import imread_unicode

W, H = 352, 288

def draw_evidence(fr, objs: pd.DataFrame, cfg: dict, label: str) -> np.ndarray:
    img = imread_unicode(C.IMAGE_DIR / fr.rel_path)
    if img is None:
        return None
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

