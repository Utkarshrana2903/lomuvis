import json
import random
import time
from collections import defaultdict
from pathlib import Path
from typing import List

from google import genai
from PIL import Image
from qdrant_client import QdrantClient

from src.config import AUDIO_COLLECTION, QDRANT_DIR, ROOT_DIR, VISUAL_COLLECTION

MODEL_ID = "gemini-3.5-flash-lite"
OUTPUT_PATH = ROOT_DIR / "eval" / "queries_150.json"
SEED = 42

# Target counts per category
N_VISUAL = 50
N_AUDIO = 50
N_CROSS_MODAL = 50
REQUEST_DELAY_SEC = 4.2  # Gentle pacing for free-tier rate limits


def _fetch_all_points(client: QdrantClient, collection: str) -> list:
    if not client.collection_exists(collection):
        return []
    points = []
    offset = None
    while True:
        batch, offset = client.scroll(
            collection_name=collection,
            limit=256,
            offset=offset,
            with_payload=True,
            with_vectors=False,
        )
        points.extend(batch)
        if offset is None:
            break
    return points


def _round_robin_sample(by_video: dict, total: int, rng: random.Random) -> list:
    """Samples evenly across all videos so no single long video dominates the eval set."""
    buckets = {vid: list(items) for vid, items in by_video.items() if items}
    for items in buckets.values():
        rng.shuffle(items)

    sampled = []
    video_ids = list(buckets.keys())
    rng.shuffle(video_ids)

    while len(sampled) < total and buckets:
        for vid in list(video_ids):
            if vid not in buckets:
                continue
            sampled.append(buckets[vid].pop())
            if not buckets[vid]:
                del buckets[vid]
            if len(sampled) >= total:
                break
    return sampled


def _clean_query(text: str) -> str:
    q = text.strip().splitlines()[0].strip()
    return q.strip("\"'`.- ")


def _call_teacher(client: genai.Client, contents: list, retries: int = 5) -> str:
    for attempt in range(retries):
        try:
            resp = client.models.generate_content(model=MODEL_ID, contents=contents)
            time.sleep(REQUEST_DELAY_SEC)
            return _clean_query(resp.text or "")
        except Exception as e:
            err_str = str(e)
            wait = 62 if ("429" in err_str or "RESOURCE_EXHAUSTED" in err_str) else 2 ** (attempt + 1)
            print(f"  [retry {attempt + 1}/{retries}] Rate limit hit — waiting {wait}s...")
            time.sleep(wait)
    return ""


def main() -> None:
    rng = random.Random(SEED)
    qdrant = QdrantClient(path=str(QDRANT_DIR))
    try:
        vis_pts = _fetch_all_points(qdrant, VISUAL_COLLECTION)
        aud_pts = _fetch_all_points(qdrant, AUDIO_COLLECTION)
    finally:
        qdrant.close()

    print(f"Loaded {len(vis_pts)} visual frames and {len(aud_pts)} audio chunks from Qdrant.")

    vis_by_vid = defaultdict(list)
    for p in vis_pts:
        fp = p.payload.get("frame_path")
        if fp and Path(fp).exists():
            vis_by_vid[p.payload["video_id"]].append(p.payload)

    aud_by_vid = defaultdict(list)
    for p in aud_pts:
        text = (p.payload.get("text") or "").strip()
        # Filter out very short fragments and non-ASCII transcripts (e.g., Hindi)
        if len(text.split()) >= 10 and text.isascii():
            aud_by_vid[p.payload["video_id"]].append(p.payload)

    # Build temporally overlapping (visual, audio) pairs for cross-modal queries
    cross_by_vid = defaultdict(list)
    for vid, a_list in aud_by_vid.items():
        v_list = vis_by_vid.get(vid, [])
        for a in a_list:
            for v in v_list:
                if a["start_sec"] <= v["timestamp_sec"] <= a["end_sec"]:
                    cross_by_vid[vid].append((v, a))
                    break

    vis_samples = _round_robin_sample(vis_by_vid, N_VISUAL, rng)
    aud_samples = _round_robin_sample(aud_by_vid, N_AUDIO, rng)
    cross_samples = _round_robin_sample(cross_by_vid, N_CROSS_MODAL, rng)

    ai = genai.Client()
    dataset: List[dict] = []

    # 1. Visual queries
    print(f"\nGenerating {len(vis_samples)} visual queries...")
    for i, v in enumerate(vis_samples, start=1):
        img = Image.open(v["frame_path"]).convert("RGB")
        prompt = (
            "Write ONE concise natural-language video search query (5-10 words) describing "
            "a distinct visual object, person, or action visible in this frame. "
            "Be specific enough to identify this scene. Return ONLY the query text."
        )
        q = _call_teacher(ai, [img, prompt])
        if q:
            ts = float(v["timestamp_sec"])
            dataset.append({
                "query": q,
                "video_id": v["video_id"],
                "start_sec": round(max(0.0, min(float(v["start_sec"]), ts - 5.0)), 1),
                "end_sec": round(max(float(v["end_sec"]), ts + 5.0), 1),
                "category": "visual",
            })
        if i % 10 == 0:
            print(f"  visual: {i}/{len(vis_samples)}")

    # 2. Audio queries (paraphrased semantic search)
    print(f"\nGenerating {len(aud_samples)} audio queries...")
    for i, a in enumerate(aud_samples, start=1):
        prompt = (
            f"Transcript segment:\n\"{a['text']}\"\n\n"
            "Write ONE natural video search query (6-12 words) a user would type to find "
            "this spoken explanation or line. Paraphrase the meaning instead of copying "
            "exact phrases verbatim. Return ONLY the query text."
        )
        q = _call_teacher(ai, [prompt])
        if q:
            dataset.append({
                "query": q,
                "video_id": a["video_id"],
                "start_sec": round(float(a["start_sec"]), 1),
                "end_sec": round(float(a["end_sec"]), 1),
                "category": "audio",
            })
        if i % 10 == 0:
            print(f"  audio: {i}/{len(aud_samples)}")

    # 3. Cross-modal queries
    print(f"\nGenerating {len(cross_samples)} cross-modal queries...")
    for i, (v, a) in enumerate(cross_samples, start=1):
        img = Image.open(v["frame_path"]).convert("RGB")
        prompt = (
            f"Spoken transcript at this exact moment:\n\"{a['text']}\"\n\n"
            "Write ONE natural video search query (7-12 words) that combines BOTH what is "
            "visually shown in this frame and the topic being spoken about. Paraphrase the "
            "speech rather than quoting it directly. Return ONLY the query text."
        )
        q = _call_teacher(ai, [img, prompt])
        if q:
            dataset.append({
                "query": q,
                "video_id": a["video_id"],
                "start_sec": round(min(float(v["start_sec"]), float(a["start_sec"])), 1),
                "end_sec": round(max(float(v["end_sec"]), float(a["end_sec"])), 1),
                "category": "cross_modal",
            })
        if i % 10 == 0:
            print(f"  cross_modal: {i}/{len(cross_samples)}")

    OUTPUT_PATH.write_text(json.dumps(dataset, indent=2), encoding="utf-8")
    print(f"\nSaved {len(dataset)} generated queries to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()