"""Pipeline de inferência de patologias em pavimento (detecção + classificação).

Uso como biblioteca:

    from patologia import PatologiaPipeline

    pipe = PatologiaPipeline(device="0")
    dets = pipe.predict(image_bgr)
    for d in dets:
        print(d.label, d.cls_conf, d.box)

Cada detecção contém: caixa (x1,y1,x2,y2), confiança do detector e
classe do crop (`panela`, `remendo`, `otherwise`) com a confiança.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

PKG = Path(__file__).resolve().parent
DEFAULT_DET = PKG.parent / "weights/yolo26n_patologia_v1.pt"
DEFAULT_CLS = PKG.parent / "weights/yolo26n_cls_patologia_v1.pt"

PAD = 0.25          # lado do crop = max(w,h) * (1 + 2*PAD)
IOS_CONTAIN = 0.5   # supressão de caixa aninhada
MAX_AREA_RATIO = 0.6


@dataclass
class Detection:
    box: tuple[float, float, float, float]
    det_conf: float
    label: str
    cls_conf: float


def _area(b) -> float:
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def _inter_over_smaller(a, b) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    i = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    s = min(_area(a), _area(b))
    return i / s if s > 0 else 0.0


def suppress_contained(boxes, scores, ios_thr: float = IOS_CONTAIN,
                       max_area_ratio: float = MAX_AREA_RATIO) -> list[int]:
    """Remove a caixa menor quando >= ios_thr dela está dentro de uma maior.

    Evita "patologia dentro de patologia" (detecções aninhadas redundantes).
    """
    if len(boxes) == 0:
        return []
    order = np.argsort([-_area(b) for b in boxes])
    keep: list[int] = []
    for i in order:
        drop = False
        for j in keep:
            if _area(boxes[i]) > max_area_ratio * _area(boxes[j]):
                continue
            if _inter_over_smaller(boxes[i], boxes[j]) >= ios_thr:
                drop = True
                break
        if not drop:
            keep.append(int(i))
    return keep


class PatologiaPipeline:
    """Detector de patologia (classe única) + classificador de crop."""

    def __init__(self, det_weights: str | Path = DEFAULT_DET,
                 cls_weights: str | Path = DEFAULT_CLS,
                 device: str = "0", conf: float = 0.40, imgsz: int = 1024,
                 suppress_contained_boxes: bool = True, cls_imgsz: int = 224):
        self.det = YOLO(str(det_weights))
        self.cls = YOLO(str(cls_weights))
        self.device = device
        self.conf = conf
        self.imgsz = imgsz
        self.cls_imgsz = cls_imgsz
        self.suppress = suppress_contained_boxes

    def _crop(self, img: np.ndarray, box) -> np.ndarray | None:
        x1, y1, x2, y2 = box
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        s = max(x2 - x1, y2 - y1) * (1 + 2 * PAD)
        h, w = img.shape[:2]
        sx1, sy1 = int(max(0, cx - s / 2)), int(max(0, cy - s / 2))
        sx2, sy2 = int(min(w, cx + s / 2)), int(min(h, cy + s / 2))
        if sx2 - sx1 < 8 or sy2 - sy1 < 8:
            return None
        return cv2.resize(img[sy1:sy2, sx1:sx2], (self.cls_imgsz, self.cls_imgsz))

    def predict(self, image_bgr: np.ndarray) -> list[Detection]:
        """Recebe imagem BGR (OpenCV) e devolve as detecções classificadas."""
        boxes = np.zeros((0, 4))
        scores = np.zeros(0)
        r = self.det.predict(image_bgr, conf=self.conf, imgsz=self.imgsz,
                             device=self.device, verbose=False)[0]
        if r.boxes is not None and len(r.boxes):
            boxes = r.boxes.xyxy.cpu().numpy()
            scores = r.boxes.conf.cpu().numpy()
        if self.suppress and len(boxes) > 1:
            keep = suppress_contained(boxes, scores)
            boxes, scores = boxes[keep], scores[keep]

        crops, valid = [], []
        for b in boxes:
            c = self._crop(image_bgr, b)
            if c is not None:
                crops.append(c)
                valid.append(b)

        out: list[Detection] = []
        if crops:
            for b, s, r in zip(valid, scores, self.cls.predict(
                    crops, imgsz=self.cls_imgsz, device=self.device, verbose=False)):
                out.append(Detection(box=tuple(float(v) for v in b),
                                     det_conf=float(s),
                                     label=self.cls.names[int(r.probs.top1)],
                                     cls_conf=float(r.probs.top1conf)))
        return out

    def predict_path(self, path: str | Path) -> list[Detection]:
        img = cv2.imread(str(path))
        if img is None:
            raise FileNotFoundError(path)
        return self.predict(img)

    @staticmethod
    def annotate(image_bgr: np.ndarray, dets: list[Detection]) -> np.ndarray:
        vis = image_bgr.copy()
        colors = {"panela": (0, 0, 255), "remendo": (0, 200, 0), "otherwise": (255, 160, 0)}
        for d in dets:
            x1, y1, x2, y2 = [int(round(v)) for v in d.box]
            col = colors.get(d.label, (255, 255, 0))
            cv2.rectangle(vis, (x1, y1), (x2, y2), col, 2)
            cv2.putText(vis, f"{d.label} {d.cls_conf:.2f}", (x1 + 3, max(14, y1 - 5)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1, cv2.LINE_AA)
        return vis
