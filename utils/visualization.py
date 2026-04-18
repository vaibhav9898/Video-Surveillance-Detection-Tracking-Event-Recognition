from __future__ import annotations

from typing import List

import cv2
import numpy as np

from events.event_logic import Zone
from tracking.tracker import TrackedObject


def draw_zones(frame: np.ndarray, zones: List[Zone]) -> np.ndarray:
    for zone in zones:
        cv2.polylines(frame, [zone.polygon], isClosed=True, color=(0, 0, 255), thickness=2)
        x, y = zone.polygon[0].tolist()
        cv2.putText(
            frame,
            zone.name,
            (int(x), int(y) - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 0, 255),
            2,
            cv2.LINE_AA,
        )
    return frame


def draw_tracks(frame: np.ndarray, tracks: List[TrackedObject]) -> np.ndarray:
    for tr in tracks:
        x1, y1, x2, y2 = [int(v) for v in tr.bbox]
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 200, 0), 2)
        label = f"ID {tr.track_id} | {tr.confidence:.2f}"
        cv2.putText(
            frame,
            label,
            (x1, max(20, y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (50, 255, 50),
            2,
            cv2.LINE_AA,
        )
    return frame


def draw_frame_events(frame: np.ndarray, frame_events: List[dict]) -> np.ndarray:
    y = 26
    for ev in frame_events[:6]:
        text = f"{ev['event'].upper()} | Z:{ev.get('zone', '-')} | ID:{ev['track_id']}"
        color = (0, 165, 255) if ev["event"] == "intrusion" else (0, 0, 255)
        cv2.putText(
            frame,
            text,
            (10, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            color,
            2,
            cv2.LINE_AA,
        )
        y += 24
    return frame


def annotate_frame(
    frame: np.ndarray,
    zones: List[Zone],
    tracks: List[TrackedObject],
    frame_events: List[dict],
    draw_zone_polygons: bool = True,
) -> np.ndarray:
    out = frame.copy()
    if draw_zone_polygons:
        out = draw_zones(out, zones)
    out = draw_tracks(out, tracks)
    out = draw_frame_events(out, frame_events)
    return out
