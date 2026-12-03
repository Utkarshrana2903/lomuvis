import itertools
import json
from collections import defaultdict

import numpy as np

from src.config import AUDIO_COLLECTION, ROOT_DIR, VISUAL_COLLECTION
from src.search.retriever import MultimodalRetriever

VAL_PATH = ROOT_DIR / "eval" / "val_75.json"
TOLERANCE_SEC = 3.0


def is_hit_relevant(hit: dict, item: dict) -> bool:
    return (
        hit["video_id"] == item["video_id"]
        and (float(item["start_sec"]) - TOLERANCE_SEC)
        <= float(hit["timestamp_sec"])
        <= (float(item["end_sec"]) + TOLERANCE_SEC)
    )


def main() -> None:
    queries = json.loads(VAL_PATH.read_text(encoding="utf-8"))
    retriever = MultimodalRetriever()

    # Pre-fetch raw ungated top-20 candidates once so the grid search runs in milliseconds
    cached = []
    try:
        for item in queries:
            vis_vec = retriever.vision_embedder.embed_texts([item["query"]])[0].tolist()
            aud_vec = retriever.text_embedder.embed_query(item["query"]).tolist()
            v_pts = retriever._query_collection(VISUAL_COLLECTION, vis_vec, limit=20)
            a_pts = retriever._query_collection(AUDIO_COLLECTION, aud_vec, limit=20)
            cached.append((item, v_pts, a_pts))

        grid = list(
            itertools.product(
                [15, 25, 60],        # rrf_k
                [0.25, 0.4, 0.6, 1.0],  # fusion_alpha
                [0.55, 0.60, 0.65],  # aud_threshold
                [0.10, 0.12],        # vis_threshold
                [1.0, 1.15],         # vis_weight
            )
        )

        rows = []
        for rrf_k, alpha, a_th, v_th, v_w in grid:
            r1, r5, rr = [], [], []
            by_cat = defaultdict(list)

            for item, v_pts, a_pts in cached:
                v_filt = [p for p in v_pts if float(p.score) >= v_th]
                a_filt = [p for p in a_pts if float(p.score) >= a_th]
                hits = retriever._fuse_rrf(
                    v_filt,
                    a_filt,
                    top_k=10,
                    rrf_k=rrf_k,
                    fusion_alpha=alpha,
                    vis_weight=v_w,
                    aud_weight=1.0,
                )
                first_rank = next(
                    (rk for rk, h in enumerate(hits, start=1) if is_hit_relevant(h.to_dict(), item)),
                    None,
                )
                hit5 = 1.0 if (first_rank is not None and first_rank <= 5) else 0.0
                r1.append(1.0 if first_rank == 1 else 0.0)
                r5.append(hit5)
                rr.append((1.0 / first_rank) if first_rank is not None else 0.0)
                by_cat[item["category"]].append(hit5)

            v_r5 = float(np.mean(by_cat["visual"])) * 100
            a_r5 = float(np.mean(by_cat["audio"])) * 100
            c_r5 = float(np.mean(by_cat["cross_modal"])) * 100
            min_cat = min(v_r5, a_r5, c_r5)
            rows.append((float(np.mean(r5)) * 100, min_cat, float(np.mean(rr)), float(np.mean(r1)) * 100, v_r5, a_r5, c_r5, rrf_k, alpha, a_th, v_th, v_w))

        # Rank by overall Recall@5, then worst-category Recall@5 (balance), then MRR
        rows.sort(key=lambda x: (x[0], x[1], x[2]), reverse=True)
        print("Top 10 Configs on val_75.json (sorted by Overall R@5, Min-Category R@5, MRR):\n")
        print("| R@5 | R@1 | MRR | Vis R@5 | Aud R@5 | Cross R@5 | k | alpha | a_th | v_th | v_w |")
        print("| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
        for r5, _, mrr, r1, vr, ar, cr, k, alpha, ath, vth, vw in rows[:10]:
            print(f"| {r5:.1f}% | {r1:.1f}% | {mrr:.3f} | {vr:.1f}% | {ar:.1f}% | {cr:.1f}% | {k} | {alpha} | {ath} | {vth} | {vw} |")
    finally:
        retriever.close()


if __name__ == "__main__":
    main()