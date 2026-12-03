import time
import uuid
from pathlib import Path

import cv2
import numpy as np
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    FilterSelector,
    MatchValue,
    PointStruct,
    VectorParams,
)

from src.config import (
    AUDIO_COLLECTION,
    DEDUP_COSINE_THRESHOLD,
    QDRANT_DIR,
    VISUAL_COLLECTION,
)
from src.ingest.audio import transcribe_video
from src.ingest.embedders import SigLIP2Embedder, TextEmbedder
from src.ingest.scenes import extract_keyframes


def _make_point_id(video_id: str, modality: str, idx: int) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_DNS, f"{video_id}:{modality}:{idx}"))


def _ensure_collection(client: QdrantClient, name: str, vector_size: int) -> None:
    if not client.collection_exists(name):
        client.create_collection(
            collection_name=name,
            vectors_config=VectorParams(size=vector_size, distance=Distance.COSINE),
        )


def _delete_video_points(client: QdrantClient, collection: str, video_id: str) -> None:
    if client.collection_exists(collection):
        client.delete(
            collection_name=collection,
            points_selector=FilterSelector(
                filter=Filter(
                    must=[FieldCondition(key="video_id", match=MatchValue(value=video_id))]
                )
            ),
        )


def _get_video_duration_sec(video_path: Path) -> float:
    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
    frames = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0
    cap.release()
    return frames / fps if fps > 0 else 0.0


def _dir_size_mb(path: Path) -> float:
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file()) / (1024 * 1024)


def _deduplicate_keyframes(keyframes, vectors: np.ndarray, threshold: float = DEDUP_COSINE_THRESHOLD):
    """Drops consecutive keyframes whose normalized cosine similarity >= threshold."""
    if len(keyframes) <= 1:
        return keyframes, vectors, 0

    kept_idx = [0]
    for i in range(1, len(keyframes)):
        sim = float(np.dot(vectors[i], vectors[kept_idx[-1]]))
        if sim < threshold:
            kept_idx.append(i)

    pruned = len(keyframes) - len(kept_idx)
    kept_kf = [keyframes[i] for i in kept_idx]
    kept_vecs = vectors[kept_idx]
    return kept_kf, kept_vecs, pruned


def index_video(video_path: str | Path) -> dict:
    video_path = Path(video_path).resolve()
    video_id = video_path.stem
    duration_sec = _get_video_duration_sec(video_path)
    t0 = time.perf_counter()
    print(f"\n=== Indexing: {video_path.name} ({duration_sec:.1f}s) ===")

    # Pass 1: Scene detection + keyframe extraction
    keyframes = extract_keyframes(video_path)

    # Pass 2: Speech transcription (GPU -> unloads automatically)
    chunks = transcribe_video(video_path)

    # Pass 3: Visual embeddings + near-duplicate pruning
    visual_vecs = None
    pruned_frames = 0
    if keyframes:
        vision_embedder = SigLIP2Embedder()
        try:
            t_vis = time.perf_counter()
            visual_vecs = vision_embedder.embed_images([kf.frame_path for kf in keyframes])
            keyframes, visual_vecs, pruned_frames = _deduplicate_keyframes(keyframes, visual_vecs)
            print(
                f"[indexer] Embedded keyframes (dim={visual_vecs.shape[1]}) in "
                f"{time.perf_counter() - t_vis:.2f}s | kept {len(keyframes)}, pruned {pruned_frames} near-duplicates"
            )
        finally:
            vision_embedder.unload()

    # Pass 4: Transcript embeddings
    audio_vecs = None
    if chunks:
        text_embedder = TextEmbedder()
        try:
            t_txt = time.perf_counter()
            audio_vecs = text_embedder.embed_passages([c.text for c in chunks])
            print(
                f"[indexer] Embedded {len(chunks)} transcript chunks (dim={audio_vecs.shape[1]}) "
                f"in {time.perf_counter() - t_txt:.2f}s"
            )
        finally:
            text_embedder.unload()

    # Pass 5: Upsert into local on-disk Qdrant
    client = QdrantClient(path=str(QDRANT_DIR))
    try:
        _delete_video_points(client, VISUAL_COLLECTION, video_id)
        _delete_video_points(client, AUDIO_COLLECTION, video_id)

        if keyframes and visual_vecs is not None:
            _ensure_collection(client, VISUAL_COLLECTION, visual_vecs.shape[1])
            visual_points = [
                PointStruct(
                    id=_make_point_id(kf.video_id, "visual", i),
                    vector=visual_vecs[i].tolist(),
                    payload={
                        "video_id": kf.video_id,
                        "video_file": video_path.name,
                        "modality": "visual",
                        "timestamp_sec": kf.timestamp_sec,
                        "start_sec": kf.start_sec,
                        "end_sec": kf.end_sec,
                        "frame_path": kf.frame_path,
                    },
                )
                for i, kf in enumerate(keyframes)
            ]
            client.upsert(collection_name=VISUAL_COLLECTION, points=visual_points)

        if chunks and audio_vecs is not None:
            _ensure_collection(client, AUDIO_COLLECTION, audio_vecs.shape[1])
            audio_points = [
                PointStruct(
                    id=_make_point_id(c.video_id, "audio", i),
                    vector=audio_vecs[i].tolist(),
                    payload={
                        "video_id": c.video_id,
                        "video_file": video_path.name,
                        "modality": "audio",
                        "timestamp_sec": c.start_sec,
                        "start_sec": c.start_sec,
                        "end_sec": c.end_sec,
                        "text": c.text,
                    },
                )
                for i, c in enumerate(chunks)
            ]
            client.upsert(collection_name=AUDIO_COLLECTION, points=audio_points)

        vis_count = client.count(VISUAL_COLLECTION).count if client.collection_exists(VISUAL_COLLECTION) else 0
        aud_count = client.count(AUDIO_COLLECTION).count if client.collection_exists(AUDIO_COLLECTION) else 0
    finally:
        client.close()

    total_time = time.perf_counter() - t0
    speed_x = duration_sec / total_time if total_time > 0 else 0.0
    db_mb = _dir_size_mb(QDRANT_DIR)

    print(
        f"[indexer] Done in {total_time:.2f}s ({speed_x:.2f}x real-time) | "
        f"Qdrant totals -> visual: {vis_count}, audio: {aud_count} | DB size: {db_mb:.2f} MB"
    )
    return {
        "video_id": video_id,
        "duration_sec": round(duration_sec, 2),
        "index_time_sec": round(total_time, 2),
        "realtime_speed_x": round(speed_x, 2),
        "visual_vectors": len(keyframes),
        "pruned_duplicates": pruned_frames,
        "audio_vectors": len(chunks),
        "db_size_mb": round(db_mb, 2),
    }


if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("Usage: python -m src.ingest.indexer <video.mp4 OR folder_of_videos>")
        sys.exit(1)

    target = Path(sys.argv[1])
    if target.is_dir():
        videos = sorted(target.glob("*.mp4"))
        if not videos:
            print(f"No .mp4 files found in {target}")
            sys.exit(1)
        stats = [index_video(v) for v in videos]
        total_dur_hr = sum(s["duration_sec"] for s in stats) / 3600.0
        total_time = sum(s["index_time_sec"] for s in stats)
        db_mb = _dir_size_mb(QDRANT_DIR)
        mb_per_hr = db_mb / total_dur_hr if total_dur_hr > 0 else 0.0
        print(
            f"\n=== Folder Summary ({len(stats)} videos, {total_dur_hr * 60:.1f} min total) ===\n"
            f"  Total indexing time: {total_time:.1f}s ({(total_dur_hr * 3600) / max(0.1, total_time):.2f}x real-time)\n"
            f"  Qdrant DB size:      {db_mb:.2f} MB (~{mb_per_hr:.1f} MB per hour of video)"
        )
    else:
        index_video(target)