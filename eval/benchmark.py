import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import List

import numpy as np

from src.config import ROOT_DIR
from src.search.retriever import MultimodalRetriever, SearchMode

DEFAULT_QUERIES_PATH = ROOT_DIR / "eval" / "queries.json"
TOLERANCE_SEC = 3.0
MAX_PRINTED_MISSES = 10


def is_hit_relevant(hit: dict, item: dict, tolerance: float = TOLERANCE_SEC) -> bool:
    if hit["video_id"] != item["video_id"]:
        return False
    ts = float(hit["timestamp_sec"])
    return (float(item["start_sec"]) - tolerance) <= ts <= (float(item["end_sec"]) + tolerance)


def evaluate_config(
    retriever: MultimodalRetriever,
    queries: List[dict],
    label: str,
    mode: SearchMode,
    use_gating: bool = True,
    use_temporal_dedup: bool = True,
    use_bm25: bool = False,
    use_reranker: bool = False,
    top_k: int = 10,
) -> dict:
    r1_hits, r5_hits, r10_hits, rr_scores = [], [], [], []
    latencies = []
    comp_totals = defaultdict(list)
    by_cat = defaultdict(lambda: {"r1": [], "r5": [], "rr": []})
    misses = []

    for item in queries:
        out = retriever.search(
            item["query"],
            top_k=top_k,
            mode=mode,
            use_gating=use_gating,
            use_temporal_dedup=use_temporal_dedup,
            use_bm25=use_bm25,
            use_reranker=use_reranker,
        )
        latencies.append(out["latency_ms"])
        for k, v in out["latency_breakdown"].items():
            comp_totals[k].append(v)

        first_rel_rank = None
        for rank, hit in enumerate(out["results"], start=1):
            if is_hit_relevant(hit, item):
                first_rel_rank = rank
                break

        hit_r1 = 1.0 if first_rel_rank == 1 else 0.0
        hit_r5 = 1.0 if (first_rel_rank is not None and first_rel_rank <= 5) else 0.0
        hit_r10 = 1.0 if (first_rel_rank is not None and first_rel_rank <= 10) else 0.0
        rr = (1.0 / first_rel_rank) if first_rel_rank is not None else 0.0

        r1_hits.append(hit_r1)
        r5_hits.append(hit_r5)
        r10_hits.append(hit_r10)
        rr_scores.append(rr)

        if hit_r5 == 0.0:
            misses.append((item, out["results"][:3]))

        cat = item.get("category", "all")
        by_cat[cat]["r1"].append(hit_r1)
        by_cat[cat]["r5"].append(hit_r5)
        by_cat[cat]["rr"].append(rr)

    return {
        "label": label,
        "mode": mode,
        "n": len(queries),
        "recall_at_1": float(np.mean(r1_hits)) * 100,
        "recall_at_5": float(np.mean(r5_hits)) * 100,
        "recall_at_10": float(np.mean(r10_hits)) * 100,
        "mrr": float(np.mean(rr_scores)),
        "p50_ms": float(np.percentile(latencies, 50)),
        "p95_ms": float(np.percentile(latencies, 95)),
        "components_avg_ms": {k: float(np.mean(v)) for k, v in comp_totals.items()},
        "by_category": {
            cat: {
                "n": len(vals["r1"]),
                "recall_at_1": float(np.mean(vals["r1"])) * 100,
                "recall_at_5": float(np.mean(vals["r5"])) * 100,
                "mrr": float(np.mean(vals["rr"])),
            }
            for cat, vals in by_cat.items()
        },
        "misses": misses,
    }


def main() -> None:
    queries_file = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_QUERIES_PATH
    if not queries_file.exists():
        raise FileNotFoundError(f"Queries file not found: {queries_file}")

    raw = json.loads(queries_file.read_text(encoding="utf-8"))
    queries = [q for q in raw if not q["query"].startswith("REPLACE_WITH_")]
    if not queries:
        raise ValueError(f"No valid queries found in {queries_file}.")

    print(f"Evaluating {len(queries)} labeled queries from '{queries_file.name}' (tolerance = ±{TOLERANCE_SEC}s)...\n")

    configs = [
        ("Visual Only", "visual", True, True, False, False),
        ("Audio Only (Dense + BM25)", "audio", True, True, True, False),
        ("Audio Only (+ Cross-Encoder)", "audio", True, True, True, True),
        ("Hybrid (Raw RRF)", "hybrid", False, False, False, False),
        ("Hybrid + Gating + Dedup + BM25", "hybrid", True, True, True, False),
        ("Full Pipeline (+ Cross-Encoder)", "hybrid", True, True, True, True),
    ]

    retriever = MultimodalRetriever()
    try:
        summaries = [
            evaluate_config(
                retriever,
                queries,
                label,
                mode,
                use_gating,
                use_dedup,
                use_bm25=use_bm25,
                use_reranker=use_reranker,
            )
            for label, mode, use_gating, use_dedup, use_bm25, use_reranker in configs
        ]
    finally:
        retriever.close()

    # 1. Progressive 6-Row Ablation Table
    print("### Progressive Retrieval Ablation")
    print("| Configuration | Recall@1 | Recall@5 | Recall@10 | MRR | P50 Latency | P95 Latency |")
    print("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
    for s in summaries:
        print(
            f"| **{s['label']}** | {s['recall_at_1']:.1f}% | {s['recall_at_5']:.1f}% | "
            f"{s['recall_at_10']:.1f}% | {s['mrr']:.3f} | {s['p50_ms']:.1f} ms | {s['p95_ms']:.1f} ms |"
        )

    # 2. Category Breakdown (Visual vs Audio vs Full Pipeline)
    categories = sorted({q.get("category", "all") for q in queries})
    by_label = {s["label"]: s["by_category"] for s in summaries}
    full_label = "Full Pipeline (+ Cross-Encoder)"
    aud_label = "Audio Only (+ Cross-Encoder)"

    print("\n### Recall@5 by Query Category")
    print("| Category (n) | Visual Only | Audio Only (+ Cross-Encoder) | Full Pipeline |")
    print("| :--- | :---: | :---: | :---: |")
    for cat in categories:
        n_cat = by_label[full_label][cat]["n"]
        v = by_label["Visual Only"][cat]["recall_at_5"]
        a = by_label[aud_label][cat]["recall_at_5"]
        f = by_label[full_label][cat]["recall_at_5"]
        print(f"| **{cat}** ({n_cat}) | {v:.1f}% | {a:.1f}% | **{f:.1f}%** |")

    # 3. Full Pipeline Latency Breakdown
    full_summary = summaries[-1]
    comp = full_summary["components_avg_ms"]
    print("\n### Full Pipeline Latency Breakdown (Mean)")
    print("| Component | Mean (ms) |")
    print("| :--- | :---: |")
    for k in (
        "vis_embed_ms",
        "vis_search_ms",
        "aud_embed_ms",
        "aud_search_ms",
        "bm25_ms",
        "rerank_ms",
        "rrf_ms",
        "total_ms",
    ):
        print(f"| `{k}` | {comp.get(k, 0.0):.2f} ms |")

    # 4. Sample Top-5 Misses from Full Pipeline
    misses = full_summary["misses"]
    if misses:
        shown = misses[:MAX_PRINTED_MISSES]
        print(f"\n### Sample Top-5 Misses ({len(shown)} of {len(misses)} total)")
        for item, top3 in shown:
            print(
                f"- [{item.get('category', 'all')}] '{item['query']}' "
                f"(expected {item['video_id']} [{item['start_sec']}-{item['end_sec']}s])"
            )
            if top3:
                h = top3[0]
                mods = "+".join(h["matched_modalities"])
                print(
                    f"    Got #1: {h['video_id']} @ {h['timestamp_sec']:.1f}s "
                    f"({mods}, vis={h.get('visual_score')}, aud={h.get('audio_score')})"
                )


if __name__ == "__main__":
    main()