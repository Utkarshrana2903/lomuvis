import json
from pathlib import Path
from qdrant_client.models import FieldCondition, Filter, MatchValue

from src.config import AUDIO_COLLECTION, ROOT_DIR, VISUAL_COLLECTION
from src.search.retriever import MultimodalRetriever

QUERIES_PATH = ROOT_DIR / "eval" / "queries_150.json"
TOLERANCE_SEC = 3.0


def main() -> None:
    queries = json.loads(QUERIES_PATH.read_text(encoding="utf-8"))
    retriever = MultimodalRetriever()

    wrong_video = []
    wrong_timestamp = []

    try:
        for item in queries:
            out = retriever.search(item["query"], top_k=5, mode="hybrid")
            hits = out["results"]

            hit_exact = any(
                h["video_id"] == item["video_id"]
                and (item["start_sec"] - TOLERANCE_SEC) <= h["timestamp_sec"] <= (item["end_sec"] + TOLERANCE_SEC)
                for h in hits
            )
            if hit_exact:
                continue

            same_vid_hits = [h for h in hits if h["video_id"] == item["video_id"]]
            if same_vid_hits:
                wrong_timestamp.append((item, hits))
            else:
                wrong_video.append((item, hits))

        total_misses = len(wrong_video) + len(wrong_timestamp)
        print(f"=== Recall@5 Failure Breakdown ({total_misses} / {len(queries)} misses) ===")
        print(f"  1. Right Video, Wrong Timestamp: {len(wrong_timestamp)} ({len(wrong_timestamp)/max(1,total_misses)*100:.1f}%)")
        print(f"  2. Wrong Video Entirely:         {len(wrong_video)} ({len(wrong_video)/max(1,total_misses)*100:.1f}%)\n")

        print("=== Inspecting Right-Video / Wrong-Timestamp Misses ===")
        for item, hits in wrong_timestamp:
            vid = item["video_id"]
            s_win, e_win = item["start_sec"] - 10.0, item["end_sec"] + 10.0
            v_filter = Filter(must=[FieldCondition(key="video_id", match=MatchValue(value=vid))])

            # Score all visual frames in this video to see if the target frame exists and where it ranks
            vis_vec = retriever.vision_embedder.embed_texts([item["query"]])[0].tolist()
            all_vis = retriever.client.query_points(
                collection_name=VISUAL_COLLECTION, query=vis_vec, query_filter=v_filter, limit=200
            ).points
            in_win_vis = [
                (rank, pt.payload["timestamp_sec"], round(float(pt.score), 4))
                for rank, pt in enumerate(all_vis, start=1)
                if s_win <= float(pt.payload["timestamp_sec"]) <= e_win
            ]

            # Score all audio chunks in this video
            aud_vec = retriever.text_embedder.embed_query(item["query"]).tolist()
            all_aud = retriever.client.query_points(
                collection_name=AUDIO_COLLECTION, query=aud_vec, query_filter=v_filter, limit=200
            ).points
            in_win_aud = [
                (rank, pt.payload["start_sec"], pt.payload["end_sec"], round(float(pt.score), 4))
                for rank, pt in enumerate(all_aud, start=1)
                if float(pt.payload["start_sec"]) <= e_win and float(pt.payload["end_sec"]) >= s_win
            ]

            print(f"[{item['category']}] '{item['query']}'")
            print(f"  Expected: {vid} [{item['start_sec']}s - {item['end_sec']}s]")
            print(f"  Top-3 Got: {[(h['video_id'], round(h['timestamp_sec'], 1), '+'.join(h['matched_modalities']), h['visual_score'], h['audio_score']) for h in hits[:3]]}")
            print(f"  Indexed Visual Frames near window (within-video rank, ts, score): {in_win_vis or 'NONE (sampling gap)'}")
            print(f"  Indexed Audio Chunks near window (within-video rank, start, end, score): {in_win_aud or 'NONE'}\n")
    finally:
        retriever.close()


if __name__ == "__main__":
    main()