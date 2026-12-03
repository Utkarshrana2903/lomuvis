import gc
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import List

# Register pip-installed CUDA 12 DLLs on Windows so CTranslate2 finds cublas64_12.dll
if sys.platform == "win32":
    _nvidia_dir = Path(sys.prefix) / "Lib" / "site-packages" / "nvidia"
    if _nvidia_dir.exists():
        for _bin_dir in _nvidia_dir.glob("*/bin"):
            if _bin_dir.is_dir():
                os.add_dll_directory(str(_bin_dir))
                os.environ["PATH"] = str(_bin_dir) + os.pathsep + os.environ.get("PATH", "")

import torch
from faster_whisper import WhisperModel

from src.config import (
    TRANSCRIPT_OVERLAP_SEC,
    TRANSCRIPT_WINDOW_SEC,
    WHISPER_COMPUTE_TYPE,
    WHISPER_MODEL_SIZE,
)


@dataclass
class TranscriptChunk:
    video_id: str
    chunk_index: int
    start_sec: float
    end_sec: float
    text: str


def _build_overlapping_chunks(
    video_id: str,
    segments: List[dict],
    window_sec: float = TRANSCRIPT_WINDOW_SEC,
    overlap_sec: float = TRANSCRIPT_OVERLAP_SEC,
) -> List[TranscriptChunk]:
    """
    Merges raw Whisper segments into ~window_sec chunks with ~overlap_sec overlap
    so spoken concepts near chunk boundaries remain searchable.
    """
    chunks: List[TranscriptChunk] = []
    n = len(segments)
    i = 0

    while i < n:
        start_sec = segments[i]["start"]
        texts: List[str] = []
        end_sec = start_sec
        j = i

        while j < n and (segments[j]["end"] - start_sec) <= window_sec:
            texts.append(segments[j]["text"])
            end_sec = segments[j]["end"]
            j += 1

        # If a single segment exceeds window_sec, still emit it as one chunk
        if j == i:
            texts.append(segments[i]["text"])
            end_sec = segments[i]["end"]
            j = i + 1

        merged_text = " ".join(texts).strip()
        if merged_text:
            chunks.append(
                TranscriptChunk(
                    video_id=video_id,
                    chunk_index=len(chunks),
                    start_sec=round(float(start_sec), 2),
                    end_sec=round(float(end_sec), 2),
                    text=merged_text,
                )
            )

        if j >= n:
            break

        # Step forward while keeping roughly `overlap_sec` of trailing context
        next_start_target = end_sec - overlap_sec
        next_i = i + 1
        while next_i < j and segments[next_i]["end"] <= next_start_target:
            next_i += 1
        i = next_i

    return chunks


def transcribe_video(video_path: str | Path) -> List[TranscriptChunk]:
    """
    Transcribes speech from a video file with Faster-Whisper and returns
    timestamped overlapping text chunks. Unloads the model afterward to free VRAM.
    """
    video_path = Path(video_path).resolve()
    if not video_path.exists():
        raise FileNotFoundError(f"Video not found: {video_path}")

    video_id = video_path.stem
    t0 = time.perf_counter()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    compute_type = WHISPER_COMPUTE_TYPE if device == "cuda" else "int8"

    print(f"[audio] Loading Faster-Whisper '{WHISPER_MODEL_SIZE}' on {device} ({compute_type})...")
    model = WhisperModel(WHISPER_MODEL_SIZE, device=device, compute_type=compute_type)

    try:
        raw_segments, info = model.transcribe(
            str(video_path),
            beam_size=5,
            vad_filter=False,
            word_timestamps=True,
            condition_on_previous_text=False,
            no_speech_threshold=0.6,
        )
        segments = []
        for seg in raw_segments:
            text = seg.text.strip()
            if not text:
                continue
            # Use exact first/last word timestamps to prevent 50s+ stretched segments
            start = float(seg.words[0].start) if seg.words else float(seg.start)
            end = float(seg.words[-1].end) if seg.words else float(seg.end)
            segments.append({"start": start, "end": end, "text": text})
    finally:
        # Explicitly free VRAM before the vision pass loads SigLIP 2
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    chunks = _build_overlapping_chunks(video_id, segments)
    elapsed = time.perf_counter() - t0
    print(
        f"[audio] '{video_id}': detected language='{info.language}' "
        f"({info.language_probability:.2f}), {len(segments)} raw segments -> "
        f"{len(chunks)} chunks in {elapsed:.2f}s"
    )
    return chunks


if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("Usage: python -m src.ingest.audio <path_to_video.mp4>")
        sys.exit(1)

    results = transcribe_video(sys.argv[1])
    for chunk in results[:5]:
        print(f"  [{chunk.start_sec:.1f}s - {chunk.end_sec:.1f}s] {chunk.text}")