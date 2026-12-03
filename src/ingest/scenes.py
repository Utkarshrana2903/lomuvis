import time
from dataclasses import dataclass
from pathlib import Path
from typing import List

import cv2
from scenedetect import ContentDetector, SceneManager, open_video

from src.config import (
    KEYFRAMES_DIR,
    MAX_SCENE_GAP_SEC,
    MIN_SCENE_LEN_SEC,
    SCENE_THRESHOLD,
)


@dataclass
class KeyframeRecord:
    video_id: str
    frame_index: int
    timestamp_sec: float
    start_sec: float
    end_sec: float
    frame_path: str


def _plan_sample_timestamps(
    scenes: List[tuple[float, float]],
    video_duration_sec: float,
    max_gap_sec: float = MAX_SCENE_GAP_SEC,
) -> List[tuple[float, float, float]]:
    """
    Returns a list of (sample_ts, scene_start, scene_end) tuples.
    Takes the midpoint of each scene, plus periodic samples if a scene is very long.
    """
    if not scenes:
        # No cuts detected (e.g., a single continuous webcam/lecture shot)
        scenes = [(0.0, video_duration_sec)]

    samples: List[tuple[float, float, float]] = []
    for start_sec, end_sec in scenes:
        duration = end_sec - start_sec
        if duration <= max_gap_sec:
            mid = start_sec + (duration / 2.0)
            samples.append((mid, start_sec, end_sec))
        else:
            # Split long static scenes into chunks of max_gap_sec
            cursor = start_sec
            while cursor < end_sec:
                chunk_end = min(cursor + max_gap_sec, end_sec)
                mid = cursor + ((chunk_end - cursor) / 2.0)
                samples.append((mid, cursor, chunk_end))
                cursor = chunk_end

    return samples


def extract_keyframes(video_path: str | Path) -> List[KeyframeRecord]:
    """
    Detects scene changes in a video and saves representative JPEG keyframes.
    """
    video_path = Path(video_path).resolve()
    if not video_path.exists():
        raise FileNotFoundError(f"Video not found: {video_path}")

    video_id = video_path.stem
    out_dir = KEYFRAMES_DIR / video_id
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()

    # 1. Run PySceneDetect
    video = open_video(str(video_path))
    fps = video.frame_rate
    min_scene_frames = max(1, int(MIN_SCENE_LEN_SEC * fps))

    scene_manager = SceneManager()
    scene_manager.add_detector(
        ContentDetector(threshold=SCENE_THRESHOLD, min_scene_len=min_scene_frames)
    )
    scene_manager.detect_scenes(video=video, show_progress=True)
    raw_scenes = scene_manager.get_scene_list()

    # Convert PySceneDetect FrameTimecode objects to float seconds
    scenes_sec = [(s[0].get_seconds(), s[1].get_seconds()) for s in raw_scenes]

    # 2. Extract exact frames using OpenCV
    cap = cv2.VideoCapture(str(video_path))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    video_duration_sec = total_frames / fps if fps > 0 else 0.0

    planned_samples = _plan_sample_timestamps(scenes_sec, video_duration_sec)
    records: List[KeyframeRecord] = []

    for idx, (ts_sec, start_sec, end_sec) in enumerate(planned_samples):
        frame_num = int(round(ts_sec * fps))
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_num)
        ok, frame = cap.read()
        if not ok:
            continue

        frame_file = out_dir / f"frame_{idx:04d}_{ts_sec:.2f}s.jpg"
        cv2.imwrite(str(frame_file), frame, [int(cv2.IMWRITE_JPEG_QUALITY), 90])

        records.append(
            KeyframeRecord(
                video_id=video_id,
                frame_index=frame_num,
                timestamp_sec=round(float(ts_sec), 2),
                start_sec=round(float(start_sec), 2),
                end_sec=round(float(end_sec), 2),
                frame_path=str(frame_file),
            )
        )

    cap.release()
    elapsed = time.perf_counter() - t0
    scan_fps = total_frames / elapsed if elapsed > 0 else 0.0

    print(
        f"[scenes] '{video_id}': scanned {total_frames} frames in {elapsed:.2f}s "
        f"({scan_fps:.1f} frames/sec) -> extracted {len(records)} keyframes "
        f"(saved {100 * (1 - len(records) / max(1, total_frames)):.2f}% frames)"
    )
    return records


if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("Usage: python -m src.ingest.scenes <path_to_video.mp4>")
        sys.exit(1)

    keyframes = extract_keyframes(sys.argv[1])
    for kf in keyframes[:5]:
        print(" ", kf)