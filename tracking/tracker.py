from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np

from models.detector import Detection, PersonDetector


@dataclass
class TrackedObject:
    track_id: int
    bbox: List[float]
    confidence: float


def _iou(box_a: List[float], box_b: List[float]) -> float:
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b

    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)

    inter_w = max(0.0, inter_x2 - inter_x1)
    inter_h = max(0.0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h

    area_a = max(0.0, (ax2 - ax1)) * max(0.0, (ay2 - ay1))
    area_b = max(0.0, (bx2 - bx1)) * max(0.0, (by2 - by1))

    union = area_a + area_b - inter_area
    if union <= 0:
        return 0.0
    return inter_area / union


class MultiObjectTracker:
    """Track people using ByteTrack via Ultralytics, with IoU fallback."""

    def __init__(
        self,
        backend: str = "bytetrack",
        tracker_config: str = "bytetrack.yaml",
        iou_threshold: float = 0.3,
        max_age: int = 30,
    ) -> None:
        self.backend = backend
        self.tracker_config = tracker_config
        self.iou_threshold = iou_threshold
        self.max_age = max_age

        self._next_track_id = 1
        self._tracks: Dict[int, Dict[str, object]] = {}

    def update(self, frame: np.ndarray, detector: PersonDetector) -> List[TrackedObject]:
        if self.backend == "bytetrack":
            tracked = self._update_bytetrack(frame, detector)
            if tracked:
                return tracked

        detections = detector.detect(frame)
        return self._update_iou(detections)

    def _update_bytetrack(
        self, frame: np.ndarray, detector: PersonDetector
    ) -> List[TrackedObject]:
        try:
            results = detector.model.track(
                source=frame,
                persist=True,
                conf=detector.conf,
                iou=detector.iou,
                classes=[0],
                tracker=self.tracker_config,
                verbose=False,
                device=detector.device,
            )
        except Exception:
            return []

        if not results:
            return []

        boxes = results[0].boxes
        if boxes is None or boxes.id is None:
            return []

        ids = boxes.id.int().cpu().tolist()
        xyxy = boxes.xyxy.cpu().numpy().tolist()
        confs = boxes.conf.cpu().numpy().tolist()

        tracked: List[TrackedObject] = []
        for track_id, bbox, conf in zip(ids, xyxy, confs):
            tracked.append(
                TrackedObject(
                    track_id=int(track_id),
                    bbox=[float(v) for v in bbox],
                    confidence=float(conf),
                )
            )
        return tracked

    def _update_iou(self, detections: List[Detection]) -> List[TrackedObject]:
        for track in self._tracks.values():
            track["misses"] = int(track["misses"]) + 1

        matches: List[Tuple[float, int, int]] = []
        track_ids = list(self._tracks.keys())

        for det_idx, det in enumerate(detections):
            for track_id in track_ids:
                iou_val = _iou(det.bbox, self._tracks[track_id]["bbox"])
                if iou_val >= self.iou_threshold:
                    matches.append((iou_val, det_idx, track_id))

        matches.sort(key=lambda x: x[0], reverse=True)

        used_dets = set()
        used_tracks = set()
        for _, det_idx, track_id in matches:
            if det_idx in used_dets or track_id in used_tracks:
                continue
            self._tracks[track_id]["bbox"] = detections[det_idx].bbox
            self._tracks[track_id]["confidence"] = detections[det_idx].confidence
            self._tracks[track_id]["misses"] = 0
            used_dets.add(det_idx)
            used_tracks.add(track_id)

        for det_idx, det in enumerate(detections):
            if det_idx in used_dets:
                continue
            self._tracks[self._next_track_id] = {
                "bbox": det.bbox,
                "confidence": det.confidence,
                "misses": 0,
            }
            self._next_track_id += 1

        stale_ids = [
            tid for tid, tinfo in self._tracks.items() if int(tinfo["misses"]) > self.max_age
        ]
        for tid in stale_ids:
            del self._tracks[tid]

        tracked: List[TrackedObject] = []
        for tid, tinfo in self._tracks.items():
            if int(tinfo["misses"]) == 0:
                tracked.append(
                    TrackedObject(
                        track_id=int(tid),
                        bbox=[float(v) for v in tinfo["bbox"]],
                        confidence=float(tinfo["confidence"]),
                    )
                )
        return tracked
