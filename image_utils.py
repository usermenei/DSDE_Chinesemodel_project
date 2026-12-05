"""Image I/O used by dashboards and spatial reports without loading YOLO."""
from pathlib import Path

import cv2
import numpy as np

COLORS = {"car": (0, 200, 0), "motorcycle": (0, 165, 255), "bus": (255, 0, 0), "truck": (0, 0, 255)}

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

