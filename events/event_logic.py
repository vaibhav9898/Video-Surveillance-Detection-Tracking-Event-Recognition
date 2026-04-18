from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np

from tracking.tracker import TrackedObject


@dataclass
class Zone:
    name: str
    polygon: np.ndarray


def load_zones(zones_path: str) -> List[Zone]:
    with open(zones_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    zones: List[Zone] = []
    for zone in data.get("zones", []):
        polygon = np.array(zone["polygon"], dtype=np.int32)
        zones.append(Zone(name=zone["name"], polygon=polygon))
    return zones


def bbox_center(bbox: List[float]) -> Tuple[float, float]:
    x1, y1, x2, y2 = bbox
    return (x1 + x2) / 2.0, (y1 + y2) / 2.0


def is_point_in_polygon(point: Tuple[float, float], polygon: np.ndarray) -> bool:
    return cv2.pointPolygonTest(polygon.astype(np.float32), point, False) >= 0


def center_distance(a: Tuple[float, float], b: Tuple[float, float]) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


class EventEngine:
    def __init__(
        self,
        zones: List[Zone],
        loitering_threshold_sec: float = 5.0,
        loitering_stationary_radius_px: float = 30.0,
        intrusion_cooldown_sec: float = 1.0,
        loitering_cooldown_sec: float = 10.0,
        state_timeout_sec: float = 2.0,
    ) -> None:
        self.zones = zones
        self.loitering_threshold_sec = loitering_threshold_sec
        self.loitering_stationary_radius_px = loitering_stationary_radius_px
        self.intrusion_cooldown_sec = intrusion_cooldown_sec
        self.loitering_cooldown_sec = loitering_cooldown_sec
        self.state_timeout_sec = state_timeout_sec

        # key: (zone_name, track_id)
        self.states: Dict[Tuple[str, int], Dict[str, float | bool]] = {}

    def update(
        self,
        frame_idx: int,
        timestamp: float,
        tracked_objects: List[TrackedObject],
    ) -> List[dict]:
        events: List[dict] = []

        seen_now: Dict[Tuple[str, int], bool] = {}

        for obj in tracked_objects:
            center = bbox_center(obj.bbox)

            for zone in self.zones:
                key = (zone.name, obj.track_id)
                inside = is_point_in_polygon(center, zone.polygon)

                if key not in self.states:
                    self.states[key] = {
                        "inside": False,
                        "entry_time": timestamp,
                        "last_seen": timestamp,
                        "stationary_anchor": center,
                        "stationary_start": timestamp,
                        "last_intrusion_event": -1e9,
                        "last_loitering_event": -1e9,
                    }

                state = self.states[key]
                state["last_seen"] = timestamp

                if inside:
                    if not bool(state["inside"]):
                        state["inside"] = True
                        state["entry_time"] = timestamp
                        state["stationary_anchor"] = center
                        state["stationary_start"] = timestamp

                        intrusion_gap = timestamp - float(state["last_intrusion_event"])
                        if intrusion_gap >= self.intrusion_cooldown_sec:
                            state["last_intrusion_event"] = timestamp
                            events.append(
                                {
                                    "frame": frame_idx,
                                    "timestamp": round(timestamp, 4),
                                    "track_id": obj.track_id,
                                    "event": "intrusion",
                                    "zone": zone.name,
                                    "bbox": [round(v, 2) for v in obj.bbox],
                                    "confidence": round(obj.confidence, 4),
                                }
                            )

                    movement_from_anchor = center_distance(
                        center,
                        tuple(state["stationary_anchor"]),
                    )
                    if movement_from_anchor > self.loitering_stationary_radius_px:
                        state["stationary_anchor"] = center
                        state["stationary_start"] = timestamp
                        movement_from_anchor = 0.0

                    stationary_duration = timestamp - float(state["stationary_start"])
                    loitering_gap = timestamp - float(state["last_loitering_event"])
                    if (
                        stationary_duration >= self.loitering_threshold_sec
                        and loitering_gap >= self.loitering_cooldown_sec
                    ):
                        state["last_loitering_event"] = timestamp
                        events.append(
                            {
                                "frame": frame_idx,
                                "timestamp": round(timestamp, 4),
                                "track_id": obj.track_id,
                                "event": "loitering",
                                "zone": zone.name,
                                "duration_sec": round(stationary_duration, 3),
                                "stationary_radius_px": round(self.loitering_stationary_radius_px, 2),
                                "movement_from_anchor_px": round(movement_from_anchor, 3),
                                "bbox": [round(v, 2) for v in obj.bbox],
                                "confidence": round(obj.confidence, 4),
                            }
                        )
                else:
                    state["inside"] = False
                    state["stationary_anchor"] = center
                    state["stationary_start"] = timestamp

                seen_now[key] = True

        stale_keys = []
        for key, state in self.states.items():
            if key not in seen_now and (timestamp - float(state["last_seen"])) > self.state_timeout_sec:
                stale_keys.append(key)

        for key in stale_keys:
            del self.states[key]

        return events


def save_events_json(events: List[dict], output_path: str) -> None:
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(events, f, indent=2)


def save_events_csv(events: List[dict], output_path: str) -> None:
    import csv

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    fieldnames = sorted({key for ev in events for key in ev.keys()})

    with open(output_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for ev in events:
            writer.writerow(ev)
