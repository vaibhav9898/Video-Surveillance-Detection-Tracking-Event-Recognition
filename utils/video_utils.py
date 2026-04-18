from __future__ import annotations

from pathlib import Path
from typing import Generator, List, Tuple

import cv2


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def _natural_key(path: Path) -> Tuple:
    stem = path.stem
    digits = "".join(ch for ch in stem if ch.isdigit())
    if digits:
        return (0, int(digits), stem)
    return (1, stem)


def list_frame_files(frames_dir: str) -> List[Path]:
    root = Path(frames_dir)
    if not root.exists():
        raise FileNotFoundError(f"Frame directory not found: {frames_dir}")

    files = [p for p in root.iterdir() if p.suffix.lower() in IMAGE_EXTS and p.is_file()]
    return sorted(files, key=_natural_key)


def infer_fps_from_seqinfo(frames_dir: str, default_fps: float = 30.0) -> float:
    seqinfo = Path(frames_dir).parent / "seqinfo.ini"
    if not seqinfo.exists():
        return default_fps

    try:
        for line in seqinfo.read_text(encoding="utf-8").splitlines():
            if line.startswith("frameRate="):
                return float(line.split("=", 1)[1].strip())
    except Exception:
        return default_fps

    return default_fps


def iter_video_frames(
    video_path: str,
    stride: int = 1,
    max_frames: int | None = None,
) -> Generator[Tuple[int, float, any], None, None]:
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Unable to open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0:
        fps = 30.0

    frame_idx = -1
    emitted = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame_idx += 1

            if frame_idx % max(stride, 1) != 0:
                continue

            timestamp = frame_idx / fps
            yield frame_idx, timestamp, frame

            emitted += 1
            if max_frames is not None and emitted >= max_frames:
                break
    finally:
        cap.release()


def iter_image_frames(
    frames_dir: str,
    fps: float,
    stride: int = 1,
    max_frames: int | None = None,
) -> Generator[Tuple[int, float, any], None, None]:
    frame_files = list_frame_files(frames_dir)

    emitted = 0
    for frame_idx, img_path in enumerate(frame_files):
        if frame_idx % max(stride, 1) != 0:
            continue

        frame = cv2.imread(str(img_path))
        if frame is None:
            continue

        timestamp = frame_idx / fps
        yield frame_idx, timestamp, frame

        emitted += 1
        if max_frames is not None and emitted >= max_frames:
            break


def create_video_writer(output_path: str, fps: float, width: int, height: int) -> cv2.VideoWriter:
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    if not writer.isOpened():
        raise RuntimeError(f"Unable to create writer at: {output_path}")
    return writer


def get_video_fps(video_path: str, default_fps: float = 30.0) -> float:
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return default_fps
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        if fps and fps > 0:
            return float(fps)
        return default_fps
    finally:
        cap.release()


def source_stem(path: str) -> str:
    return Path(path).stem
