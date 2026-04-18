from __future__ import annotations

import argparse
import json
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable, Tuple


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Surveillance pipeline: person detection, tracking, and zone events"
    )

    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--video", type=str, help="Path to input video file")
    source.add_argument("--frames", type=str, help="Path to folder containing frame images")

    parser.add_argument("--zones", type=str, required=True, help="Path to zones.json")
    parser.add_argument("--output", type=str, required=True, help="Output directory")

    parser.add_argument("--model", type=str, default="yolov8n.pt", help="YOLO model path")
    parser.add_argument("--device", type=str, default="cpu", help="Inference device")
    parser.add_argument("--conf", type=float, default=0.25, help="Detection confidence threshold")
    parser.add_argument("--iou", type=float, default=0.45, help="Detection IoU threshold")

    parser.add_argument(
        "--tracker",
        type=str,
        default="bytetrack",
        choices=["bytetrack", "iou"],
        help="Tracking backend",
    )
    parser.add_argument(
        "--tracker-config",
        type=str,
        default="bytetrack.yaml",
        help="Tracker config file for Ultralytics tracking",
    )
    parser.add_argument(
        "--tracker-max-age",
        type=int,
        default=30,
        help="IoU fallback track keepalive (frames) for temporary disappearance",
    )
    parser.add_argument(
        "--tracker-iou-threshold",
        type=float,
        default=0.3,
        help="IoU threshold for fallback track association",
    )

    parser.add_argument(
        "--loitering-sec",
        type=float,
        default=5.0,
        help="Loitering threshold in seconds",
    )
    parser.add_argument(
        "--state-timeout-sec",
        type=float,
        default=2.0,
        help="Timeout for stale track-zone states",
    )
    parser.add_argument(
        "--stationary-radius-px",
        type=float,
        default=30.0,
        help="Max center movement to still consider a person stationary for loitering",
    )
    parser.add_argument(
        "--intrusion-cooldown-sec",
        type=float,
        default=1.0,
        help="Cooldown for repeated intrusion alerts for same track-zone",
    )
    parser.add_argument(
        "--loitering-cooldown-sec",
        type=float,
        default=10.0,
        help="Cooldown for repeated loitering alerts for same track-zone",
    )

    parser.add_argument("--fps", type=float, default=30.0, help="FPS for frame-sequence input")
    parser.add_argument("--stride", type=int, default=1, help="Process every Nth frame")
    parser.add_argument("--max-frames", type=int, default=None, help="Optional frame cap")
    parser.add_argument(
        "--save-frames",
        action="store_true",
        help="Save annotated frames alongside output video",
    )
    parser.add_argument(
        "--run-name",
        type=str,
        default=None,
        help="Optional run identifier used in output filenames",
    )
    parser.add_argument(
        "--hide-zones",
        action="store_true",
        help="Do not draw zone polygons in output visuals",
    )

    return parser.parse_args()


def ensure_output_paths(output_root: str) -> Tuple[Path, Path, Path]:
    root = Path(output_root)
    videos_dir = root / "videos"
    logs_dir = root / "logs"
    frames_dir = root / "frames"
    videos_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)
    frames_dir.mkdir(parents=True, exist_ok=True)
    return videos_dir, logs_dir, frames_dir


def select_frame_iterator(args: argparse.Namespace) -> Tuple[Iterable[Tuple[int, float, Any]], float, str]:
    from utils.video_utils import (
        get_video_fps,
        infer_fps_from_seqinfo,
        iter_image_frames,
        iter_video_frames,
        source_stem,
    )

    if args.video:
        fps = get_video_fps(args.video, default_fps=args.fps)
        iterator = iter_video_frames(args.video, stride=args.stride, max_frames=args.max_frames)
        source_name = source_stem(args.video)
    else:
        fps = infer_fps_from_seqinfo(args.frames, default_fps=args.fps)
        iterator = iter_image_frames(
            args.frames,
            fps=fps,
            stride=args.stride,
            max_frames=args.max_frames,
        )
        source_name = source_stem(args.frames.rstrip("/"))

    return iterator, fps, source_name


def main() -> None:
    args = parse_args()

    from events.event_logic import EventEngine, load_zones, save_events_csv, save_events_json
    from models.detector import PersonDetector
    from tracking.tracker import MultiObjectTracker
    from utils.video_utils import create_video_writer
    from utils.visualization import annotate_frame

    videos_dir, logs_dir, frames_dir = ensure_output_paths(args.output)

    zones = load_zones(args.zones)
    if not zones:
        raise ValueError("No zones found in zones config file.")

    detector = PersonDetector(
        model_path=args.model,
        conf=args.conf,
        iou=args.iou,
        device=args.device,
    )
    tracker = MultiObjectTracker(
        backend=args.tracker,
        tracker_config=args.tracker_config,
        iou_threshold=args.tracker_iou_threshold,
        max_age=args.tracker_max_age,
    )
    event_engine = EventEngine(
        zones=zones,
        loitering_threshold_sec=args.loitering_sec,
        loitering_stationary_radius_px=args.stationary_radius_px,
        intrusion_cooldown_sec=args.intrusion_cooldown_sec,
        loitering_cooldown_sec=args.loitering_cooldown_sec,
        state_timeout_sec=args.state_timeout_sec,
    )

    frame_iter, fps, source_name = select_frame_iterator(args)

    run_name = args.run_name or f"{source_name}_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')[:-3]}"

    video_output_path = videos_dir / f"{run_name}_annotated.mp4"
    json_log_path = logs_dir / f"{run_name}_events.json"
    csv_log_path = logs_dir / f"{run_name}_events.csv"
    tracks_log_path = logs_dir / f"{run_name}_tracks.jsonl"
    metadata_path = logs_dir / f"{run_name}_run_metadata.json"

    frame_output_dir = frames_dir / run_name
    if args.save_frames:
        frame_output_dir.mkdir(parents=True, exist_ok=True)

    all_events = []
    processed_frames = 0
    start = time.perf_counter()

    writer = None

    with open(tracks_log_path, "w", encoding="utf-8") as tracks_file:
        for frame_idx, timestamp, frame in frame_iter:
            tracks = tracker.update(frame, detector)
            frame_events = event_engine.update(frame_idx, timestamp, tracks)
            all_events.extend(frame_events)

            track_row = {
                "frame": frame_idx,
                "timestamp": round(timestamp, 4),
                "tracks": [
                    {
                        "track_id": tr.track_id,
                        "bbox": [round(v, 2) for v in tr.bbox],
                        "confidence": round(tr.confidence, 4),
                    }
                    for tr in tracks
                ],
            }
            tracks_file.write(json.dumps(track_row) + "\n")

            annotated = annotate_frame(
                frame,
                zones,
                tracks,
                frame_events,
                draw_zone_polygons=not args.hide_zones,
            )

            if writer is None:
                h, w = annotated.shape[:2]
                writer = create_video_writer(str(video_output_path), fps, w, h)

            writer.write(annotated)

            if args.save_frames:
                out_frame = frame_output_dir / f"{frame_idx:06d}.jpg"
                import cv2

                cv2.imwrite(str(out_frame), annotated)

            processed_frames += 1
            if processed_frames % 100 == 0:
                print(f"Processed {processed_frames} frames | Events: {len(all_events)}")

    if writer is not None:
        writer.release()

    save_events_json(all_events, str(json_log_path))
    save_events_csv(all_events, str(csv_log_path))

    elapsed = max(time.perf_counter() - start, 1e-9)
    perf = {
        "processed_frames": processed_frames,
        "elapsed_sec": round(elapsed, 4),
        "effective_fps": round(processed_frames / elapsed, 4),
        "events_count": len(all_events),
        "run_name": run_name,
        "input": args.video if args.video else args.frames,
        "output_video": str(video_output_path),
        "events_json": str(json_log_path),
        "events_csv": str(csv_log_path),
        "tracks_jsonl": str(tracks_log_path),
        "zones_visualized": not args.hide_zones,
        "tracker": args.tracker,
        "stationary_radius_px": args.stationary_radius_px,
        "loitering_sec": args.loitering_sec,
    }

    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(perf, f, indent=2)

    print("Run complete")
    print(json.dumps(perf, indent=2))


if __name__ == "__main__":
    main()
