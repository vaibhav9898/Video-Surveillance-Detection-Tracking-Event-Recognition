CCTV survillence output: https://drive.google.com/drive/folders/1ioQ3s4n8bD5ahxk-upfq_M66r2zwiRYI?usp=sharing

# Video Surveillance Pipeline (Detection, Tracking, Event Recognition)
This repository implements a modular computer-vision pipeline for surveillance analytics with:

1. Person detection
2. Multi-object tracking with persistent IDs
3. Zone-based event detection (intrusion + stationary loitering)
4. Annotated output video/image sequence and structured logs

It supports both input modes:

- video file via `--video`
- frame sequence via `--frames`

## Architecture Overview

```mermaid
flowchart LR
  A[Video or Frame Sequence] --> B[Frame Reader]
  B --> C[Person Detector YOLOv8]
  C --> D[Tracker ByteTrack or IoU Fallback]
  D --> E[Event Engine]
  E -->|intrusion + loitering| F[Event Logs JSON/CSV]
  D --> G[Per-frame Track Log JSONL]
  E --> H[Visualizer]
  D --> H
  H --> I[Annotated Video or Frames]
```

### Stage Responsibilities

- `models/detector.py`: person detection only (class 0), returns bbox + confidence
- `tracking/tracker.py`: ID assignment with ByteTrack (preferred), IoU fallback with track keepalive
- `events/event_logic.py`: point-in-polygon checks, intrusion, stationary loitering, cooldown/dedup
- `utils/video_utils.py`: frame readers for both video and folder inputs, fps helpers, writer creation
- `utils/visualization.py`: overlays tracks, events, and optional zone polygons
- `run.py`: orchestration, CLI, outputs, runtime metadata

## Model Choices and Trade-offs

### Detector

- Selected: YOLOv8 (`yolov8n.pt` default)
- Why: fast inference, easy deployment, strong off-the-shelf performance
- Trade-off: `yolov8n` is fast but less accurate than larger checkpoints (`yolov8m/l/x`)

### Tracker

- Selected: ByteTrack (Ultralytics integration)
- Why: strong MOT baseline, robust to short-term occlusion and missed detections
- Fallback: IoU-based tracker for environments where tracker backend is unavailable
- Trade-off: fallback tracker is lighter but weaker under heavy occlusion/crowded scenes

## Requirement Coverage

### Core Must-Have

1. Person detection + tracking with IDs: implemented
2. Basic re-identification (temporary disappearance): implemented via ByteTrack persistence and fallback `max_age`
3. Per-frame bbox + confidence output: implemented via `logs/<run_name>_tracks.jsonl`
4. Zone config in JSON polygons: implemented (`config/zones.json`)
5. Intrusion + loitering events: implemented
   - intrusion: entry into zone
   - loitering: stationary inside zone for threshold duration
6. Timestamped event logs with frame/event/bbox/confidence: implemented (JSON + CSV)
7. Annotated output with detections/tracks/zones/events: implemented (zone overlay optional)
8. CLI one-command execution: implemented

### Stretch Implemented

- FPS benchmarking in run metadata (`effective_fps`)
- Configurable alert dedup/cooldowns (`--intrusion-cooldown-sec`, `--loitering-cooldown-sec`)
- Frame sampling (`--stride`)

## Project Structure

- `run.py`
- `config/zones.json`
- `models/detector.py`
- `tracking/tracker.py`
- `events/event_logic.py`
- `utils/video_utils.py`
- `utils/visualization.py`
- `outputs/videos/`
- `outputs/logs/`

## Setup Instructions

Python 3.10+ recommended.

```bash
pip install -r requirements.txt
```

If using conda:

```bash
conda activate project
```

## Configuration

### Zone file

`config/zones.json` example:

```json
{
  "zones": [
    {
      "name": "restricted_area",
      "polygon": [[200, 120], [700, 120], [700, 520], [200, 520]]
    }
  ]
}
```

### Key runtime flags

- `--conf 0.25`: detection confidence threshold
- `--iou 0.45`: detection IoU threshold
- `--tracker bytetrack|iou`: tracker backend
- `--tracker-max-age 30`: fallback track keepalive for re-entry continuity
- `--tracker-iou-threshold 0.3`: fallback association threshold
- `--loitering-sec 5`: stationary loitering duration threshold
- `--stationary-radius-px 30`: allowable in-zone motion for loitering
- `--intrusion-cooldown-sec 1.0`: intrusion alert dedup window
- `--loitering-cooldown-sec 10.0`: loitering alert dedup window
- `--state-timeout-sec 2.0`: stale track-zone state cleanup
- `--stride 1`: process every Nth frame
- `--run-name custom_name`: explicit naming for artifacts
- `--hide-zones`: disable zone drawing while keeping zone event logic active

## Usage

### Video mode

```bash
python run.py --video /path/to/input.mp4 --zones config/zones.json --output outputs
```

### Frame sequence mode

```bash
python run.py --frames /path/to/frames --zones config/zones.json --output outputs
```

MOT17 example:

```bash
python run.py \
  --frames /home1/vaibhav/Project/mot17_data/MOT17/train/MOT17-04-DPM/img1 \
  --zones config/zones.json \
  --output outputs \
  --loitering-sec 5 \
  --stationary-radius-px 30
```

## Output Artifacts

For each run, outputs are uniquely named to prevent overwrite:

- `videos/<run_name>_annotated.mp4`
- `logs/<run_name>_events.json`
- `logs/<run_name>_events.csv`
- `logs/<run_name>_tracks.jsonl`
- `logs/<run_name>_run_metadata.json`

Default `run_name` format:

- `<source>_YYYYMMDD_HHMMSS_mmm`

### Event log example

```json
{
  "frame": 120,
  "timestamp": 4.8,
  "track_id": 3,
  "event": "loitering",
  "zone": "restricted_area",
  "duration_sec": 5.12,
  "bbox": [100.2, 50.1, 180.8, 245.5],
  "confidence": 0.87
}
```

## Sample Results

Example generated artifacts are available under `outputs/videos/` and `outputs/logs/` after running commands above.

## Edge Cases and Handling

- Occlusion/temporary disappearance:
  - ByteTrack persistence
  - Fallback tracker `max_age` keepalive
- ID switches:
  - reduced by ByteTrack; may still occur in crowded scenes
- Empty or unreadable frames:
  - frame readers skip invalid image reads; video open failures fail fast with clear error
- Jitter near zone boundaries:
  - cooldown-based event dedup and stationary radius threshold reduce noise

## Performance Notes

- `logs/<run_name>_run_metadata.json` captures:
  - processed frames
  - elapsed time
  - effective FPS
- CPU-only execution supported
- For higher throughput:
  - increase `--stride`
  - use lower-resolution inputs
  - keep model at `yolov8n.pt`

## Known Limitations

- Re-identification is tracker-based; no appearance embeddings are used
- Camera shake can still degrade stationary loitering reliability
- Single input source per run (multi-camera orchestration is not yet implemented)
- No full MOT evaluation script (MOTA/MOTP) is included yet

## Reproducibility

- Dependency lock is provided via `requirements.txt`
- One-command execution through `run.py` CLI
