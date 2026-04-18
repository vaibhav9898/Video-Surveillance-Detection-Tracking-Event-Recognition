from __future__ import annotations

from dataclasses import dataclass
from typing import List

import numpy as np

try:
    from ultralytics import YOLO
except ImportError as exc:
    YOLO = None
    IMPORT_ERROR = exc
else:
    IMPORT_ERROR = None


@dataclass
class Detection:
    bbox: List[float]
    confidence: float
    cls: int


class PersonDetector:
    """YOLOv8 detector configured for person class only."""

    def __init__(
        self,
        model_path: str = "yolov8n.pt",
        conf: float = 0.25,
        iou: float = 0.45,
        device: str = "cpu",
    ) -> None:
        if YOLO is None:
            raise ImportError(
                "ultralytics is not installed. Install it with `pip install ultralytics`."
            ) from IMPORT_ERROR

        self.model = YOLO(model_path)
        self.conf = conf
        self.iou = iou
        self.device = device

    def detect(self, frame: np.ndarray) -> List[Detection]:
        """Run person detection on a single frame."""
        results = self.model.predict(
            source=frame,
            conf=self.conf,
            iou=self.iou,
            classes=[0],
            verbose=False,
            device=self.device,
        )

        detections: List[Detection] = []
        if not results:
            return detections

        boxes = results[0].boxes
        if boxes is None or boxes.xyxy is None:
            return detections

        xyxy = boxes.xyxy.cpu().numpy()
        confs = boxes.conf.cpu().numpy()
        clss = boxes.cls.cpu().numpy().astype(int)

        for box, conf, cls in zip(xyxy, confs, clss):
            detections.append(
                Detection(
                    bbox=[float(v) for v in box.tolist()],
                    confidence=float(conf),
                    cls=int(cls),
                )
            )
        return detections
