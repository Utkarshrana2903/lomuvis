import re
import time
from dataclasses import asdict, dataclass
from typing import Dict, List, Literal, Optional

import numpy as np
import torch
from qdrant_client import QdrantClient
from qdrant_client.models import FieldCondition, Filter, MatchValue
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder

from src.config import (
    AUDIO_COLLECTION,
    AUDIO_RRF_WEIGHT,
    AUDIO_SCORE_THRESHOLD,
    BM25_MIN_SCORE,
    BM25_RRF_WEIGHT,
    FUSION_MAX_RANK,
    MAX_CLUSTER_SPAN_SEC,
    QDRANT_DIR,
    RERANK_TOP_N,
    RERANKER_MODEL_ID,
    RRF_K,
    TIME_MERGE_WINDOW_SEC,
    VISUAL_COLLECTION,
    VISUAL_DEDUP_WINDOW_SEC,
    VISUAL_RRF_WEIGHT,
    VISUAL_SCORE_THRESHOLD,
)
from src.ingest.embedders import SigLIP2Embedder, TextEmbedder

SearchMode = Literal["hybrid", "visual", "audio"]

_STOPWORDS = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has", "he",
    "how", "in", "is", "it", "its", "of", "on", "or", "that", "the", "their",
    "them", "there", "they", "this", "to", "was", "we", "were", "what", "when",
    "where", "which", "who", "why", "will", "with", "you", "your", "about",
    "into", "over", "showing", "video", "clip", "scene", "shot", "moment",
})
_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _tokenize(text: str) -> List[str]:
    return [tok for tok in _TOKEN_RE.findall(text.lower()) if len(tok) > 1 and tok not in _STOPWORDS]


@dataclass
class _AudioCandidate:
    id: object
    score: Optional[float]  # Dense BGE cosine score (None if BM25-only)
    rank_score: float       # Score used for within-modality Z-score normalization
    payload: dict
    bm25_score: float = 0.0


@dataclass
class SearchHit:
    video_id: str
    video_file: str
    timestamp_sec: float
    start_sec: float
    end_sec: float
    rrf_score: float
    matched_modalities: List[str]
    visual_rank: Optional[int] = None
    audio_rank: Optional[int] = None
    visual_score: Optional[float] = None
    audio_score: Optional[float] = None
    norm_peak_score: float = 0.0
    frame_path: Optional[str] = None
    transcript: Optional[str] = None

    def to_dict(self) -> dict:
        d = asdict(self)
        d.pop("norm_peak_score", None)
        return d


class MultimodalRetriever:
    """
    Loads SigLIP 2 + BGE + MiniLM Cross-Encoder once into GPU memory (~1.2 GB VRAM total)
    and builds an in-memory BM25 index over audio transcripts for sub-100ms hybrid retrieval.
    """

    def __init__(self) -> None:
        self.client = QdrantClient(path=str(QDRANT_DIR))
        self.vision_embedder = SigLIP2Embedder()
        self.text_embedder = TextEmbedder()

        # Build lightweight in-memory BM25 index from Qdrant audio payloads
        self._bm25_records: List[dict] = []
        self._bm25_index: Optional[BM25Okapi] = None
        self._build_bm25_index()

        # Load second-stage audio Cross-Encoder (~90 MB in FP16)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        ce_kwargs = {"torch_dtype": torch.float16} if device == "cuda" else {}
        print(f"[retriever] Loading Cross-Encoder '{RERANKER_MODEL_ID}' on {device}...")
        self.reranker = CrossEncoder(
            RERANKER_MODEL_ID,
            device=device,
            model_kwargs=ce_kwargs,
        )

        # Warm up all encoders once so the first user query is fast
        self.vision_embedder.embed_texts(["warmup"])
        self.text_embedder.embed_query("warmup")
        self.reranker.predict([("warmup", "warmup")], show_progress_bar=False)

    def _build_bm25_index(self) -> None:
        if not self.client.collection_exists(AUDIO_COLLECTION):
            return

        records = []
        offset = None
        while True:
            batch, offset = self.client.scroll(
                collection_name=AUDIO_COLLECTION,
                limit=500,
                offset=offset,
                with_payload=True,
                with_vectors=False,
            )
            for rec in batch:
                records.append({"id": rec.id, "payload": rec.payload})
            if offset is None:
                break

        if not records:
            return

        self._bm25_records = records
        tokenized_corpus = [_tokenize(r["payload"].get("text", "")) for r in records]
        self._bm25_index = BM25Okapi(tokenized_corpus)

    def _search_bm25(
        self, query: str, limit: int, video_id: Optional[str] = None
    ) -> List[tuple]:
        """Returns [(record_dict, bm25_score), ...] sorted descending."""
        if self._bm25_index is None:
            return []
        q_tokens = _tokenize(query)
        if not q_tokens:
            return []

        scores = self._bm25_index.get_scores(q_tokens)
        top_indices = np.argsort(scores)[::-1]

        results = []
        for idx in top_indices:
            sc = float(scores[idx])
            if sc <= 0.0:
                break
            rec = self._bm25_records[int(idx)]
            if video_id and rec["payload"].get("video_id") != video_id:
                continue
            results.append((rec, sc))
            if len(results) >= limit:
                break
        return results

    def _query_collection(
        self,
        collection_name: str,
        query_vector: List[float],
        limit: int,
        video_id: Optional[str] = None,
    ):
        if not self.client.collection_exists(collection_name):
            return []

        q_filter = None
        if video_id:
            q_filter = Filter(
                must=[FieldCondition(key="video_id", match=MatchValue(value=video_id))]
            )

        response = self.client.query_points(
            collection_name=collection_name,
            query=query_vector,
            query_filter=q_filter,
            limit=limit,
        )
        return response.points

    @staticmethod
    def _combine_audio_dense_sparse(
        dense_points,
        bm25_hits: List[tuple],
        candidate_k: int,
        aud_threshold: Optional[float],
        bm25_weight: float = BM25_RRF_WEIGHT,
        bm25_min_score: float = BM25_MIN_SCORE,
        rrf_k: int = RRF_K,
    ) -> List[_AudioCandidate]:
        """Fuses Dense BGE and Sparse BM25 into one ranked audio candidate list."""
        merged: Dict[object, _AudioCandidate] = {}

        for rank, pt in enumerate(dense_points, start=1):
            dense_sc = float(pt.score)
            if aud_threshold is not None and dense_sc < aud_threshold:
                continue
            merged[pt.id] = _AudioCandidate(
                id=pt.id,
                score=dense_sc,
                rank_score=1.0 / (rrf_k + rank),
                payload=pt.payload,
            )

        # Keep a lookup of raw dense scores so BM25-rescued hits still report their BGE score if present
        raw_dense_by_id = {pt.id: float(pt.score) for pt in dense_points}

        for rank, (rec, bm25_sc) in enumerate(bm25_hits, start=1):
            rid = rec["id"]
            bm25_rrf = bm25_weight / (rrf_k + rank)
            if rid in merged:
                merged[rid].rank_score += bm25_rrf
                merged[rid].bm25_score = bm25_sc
            elif bm25_sc >= bm25_min_score or aud_threshold is None:
                merged[rid] = _AudioCandidate(
                    id=rid,
                    score=raw_dense_by_id.get(rid),
                    rank_score=bm25_rrf,
                    payload=rec["payload"],
                    bm25_score=bm25_sc,
                )

        ranked = sorted(merged.values(), key=lambda c: c.rank_score, reverse=True)
        return ranked[:candidate_k]

    def _rerank_audio(
        self,
        query: str,
        candidates: List[_AudioCandidate],
        top_n: int = RERANK_TOP_N,
    ) -> List[_AudioCandidate]:
        """Reranks top-N audio transcript chunks with full query-passage cross-attention."""
        if not candidates or self.reranker is None:
            return candidates

        shortlist = candidates[:top_n]
        pairs = [(query, c.payload.get("text", "")) for c in shortlist]
        logits = self.reranker.predict(pairs, batch_size=16, show_progress_bar=False)

        for cand, logit in zip(shortlist, logits):
            cand.rank_score = float(logit)

        shortlist.sort(key=lambda c: c.rank_score, reverse=True)
        return shortlist

    @staticmethod
    def _is_temporally_close(
        start_a: float, end_a: float, start_b: float, end_b: float, window: float
    ) -> bool:
        """True if two time ranges overlap or are within `window` seconds."""
        return (start_a <= end_b + window) and (start_b <= end_a + window)

    @staticmethod
    def _z_scores(values: List[float]) -> List[float]:
        """Normalizes scores within a modality so tie-breaking is scale-invariant."""
        if not values:
            return []
        arr = np.array(values, dtype=np.float32)
        std = float(np.std(arr))
        if std < 1e-6:
            return [0.0] * len(values)
        mean = float(np.mean(arr))
        return ((arr - mean) / std).tolist()

    def _fuse_rrf(
        self,
        visual_points,
        audio_points: List[_AudioCandidate],
        top_k: int,
        rrf_k: int = RRF_K,
        vis_dedup_window: float = VISUAL_DEDUP_WINDOW_SEC,
        merge_window: float = TIME_MERGE_WINDOW_SEC,
        use_temporal_dedup: bool = True,
        max_cluster_span: float = MAX_CLUSTER_SPAN_SEC,
        fusion_max_rank: int = FUSION_MAX_RANK,
        vis_weight: float = VISUAL_RRF_WEIGHT,
        aud_weight: float = AUDIO_RRF_WEIGHT,
    ) -> List[SearchHit]:
        clusters: List[SearchHit] = []
        vis_z = self._z_scores([float(pt.score) for pt in visual_points])
        aud_z = self._z_scores([float(c.rank_score) for c in audio_points])

        # 1. Seed clusters with visual hits (tight visual dedup window prevents collapsing distinct shots)
        for rank, (pt, z_val) in enumerate(zip(visual_points, vis_z), start=1):
            p = pt.payload
            v_vid = p["video_id"]
            v_start = float(p["start_sec"])
            v_end = float(p["end_sec"])

            if use_temporal_dedup:
                existing = next(
                    (
                        h
                        for h in clusters
                        if h.video_id == v_vid
                        and self._is_temporally_close(
                            h.start_sec, h.end_sec, v_start, v_end, vis_dedup_window
                        )
                        and (max(h.end_sec, v_end) - min(h.start_sec, v_start)) <= max_cluster_span
                    ),
                    None,
                )
                if existing is not None:
                    existing.start_sec = min(existing.start_sec, v_start)
                    existing.end_sec = max(existing.end_sec, v_end)
                    continue

            clusters.append(
                SearchHit(
                    video_id=v_vid,
                    video_file=p["video_file"],
                    timestamp_sec=float(p["timestamp_sec"]),
                    start_sec=v_start,
                    end_sec=v_end,
                    rrf_score=vis_weight / (rrf_k + rank),
                    matched_modalities=["visual"],
                    visual_rank=rank,
                    visual_score=round(float(pt.score), 4),
                    norm_peak_score=round(float(z_val), 4),
                    frame_path=p.get("frame_path"),
                )
            )

        # 2. Merge strong audio hits into overlapping top-N visual clusters, or create audio-only hits
        for rank, (cand, z_val) in enumerate(zip(audio_points, aud_z), start=1):
            p = cand.payload
            a_vid = p["video_id"]
            a_start = float(p["start_sec"])
            a_end = float(p["end_sec"])
            a_rrf = aud_weight / (rrf_k + rank)
            a_score = round(float(cand.score), 4) if cand.score is not None else None

            merged = False
            if rank <= fusion_max_rank:
                for hit in clusters:
                    if (
                        hit.video_id == a_vid
                        and hit.audio_rank is None
                        and hit.visual_rank is not None
                        and hit.visual_rank <= fusion_max_rank
                        and self._is_temporally_close(
                            hit.start_sec, hit.end_sec, a_start, a_end, merge_window
                        )
                    ):
                        hit.rrf_score += a_rrf
                        hit.audio_rank = rank
                        hit.audio_score = a_score
                        hit.norm_peak_score = max(hit.norm_peak_score, round(float(z_val), 4))
                        hit.transcript = p.get("text")
                        hit.matched_modalities.append("audio")
                        # Anchor timestamp to the stronger modality: if audio outranked visual,
                        # jump to the start of the spoken chunk instead of letting a weaker frame pull it.
                        if rank < hit.visual_rank:
                            hit.timestamp_sec = a_start
                        merged = True
                        break

            if not merged:
                clusters.append(
                    SearchHit(
                        video_id=a_vid,
                        video_file=p["video_file"],
                        timestamp_sec=a_start,
                        start_sec=a_start,
                        end_sec=a_end,
                        rrf_score=a_rrf,
                        matched_modalities=["audio"],
                        audio_rank=rank,
                        audio_score=a_score,
                        norm_peak_score=round(float(z_val), 4),
                        transcript=p.get("text"),
                    )
                )

        clusters.sort(
            key=lambda h: (h.rrf_score, h.norm_peak_score),
            reverse=True,
        )
        for hit in clusters:
            hit.rrf_score = round(hit.rrf_score, 6)
        return clusters[:top_k]

    def search(
        self,
        query: str,
        top_k: int = 5,
        mode: SearchMode = "hybrid",
        video_id: Optional[str] = None,
        candidate_k: int = 20,
        use_gating: bool = True,
        use_temporal_dedup: bool = True,
        use_bm25: bool = True,
        use_reranker: bool = True,
        vis_weight: float = VISUAL_RRF_WEIGHT,
        aud_weight: float = AUDIO_RRF_WEIGHT,
        vis_threshold: float = VISUAL_SCORE_THRESHOLD,
        aud_threshold: float = AUDIO_SCORE_THRESHOLD,
        fusion_max_rank: int = FUSION_MAX_RANK,
    ) -> dict:
        t_start = time.perf_counter()
        timings = {
            "vis_embed_ms": 0.0,
            "vis_search_ms": 0.0,
            "aud_embed_ms": 0.0,
            "aud_search_ms": 0.0,
            "bm25_ms": 0.0,
            "rerank_ms": 0.0,
            "rrf_ms": 0.0,
        }

        raw_visual = []
        raw_audio = []
        visual_points = []
        audio_candidates: List[_AudioCandidate] = []
        v_thresh = vis_threshold if use_gating else None
        a_thresh = aud_threshold if use_gating else None

        if mode in ("hybrid", "visual"):
            t0 = time.perf_counter()
            vis_vec = self.vision_embedder.embed_texts([query])[0].tolist()
            timings["vis_embed_ms"] = round((time.perf_counter() - t0) * 1000, 2)

            t0 = time.perf_counter()
            raw_visual = self._query_collection(
                VISUAL_COLLECTION, vis_vec, limit=candidate_k, video_id=video_id
            )
            timings["vis_search_ms"] = round((time.perf_counter() - t0) * 1000, 2)
            visual_points = (
                [p for p in raw_visual if float(p.score) >= v_thresh]
                if v_thresh is not None
                else raw_visual
            )

        if mode in ("hybrid", "audio"):
            t0 = time.perf_counter()
            aud_vec = self.text_embedder.embed_query(query).tolist()
            timings["aud_embed_ms"] = round((time.perf_counter() - t0) * 1000, 2)

            t0 = time.perf_counter()
            raw_audio = self._query_collection(
                AUDIO_COLLECTION, aud_vec, limit=candidate_k, video_id=video_id
            )
            timings["aud_search_ms"] = round((time.perf_counter() - t0) * 1000, 2)

            bm25_hits = []
            if use_bm25:
                t0 = time.perf_counter()
                bm25_hits = self._search_bm25(query, limit=candidate_k, video_id=video_id)
                timings["bm25_ms"] = round((time.perf_counter() - t0) * 1000, 2)

            audio_candidates = self._combine_audio_dense_sparse(
                raw_audio,
                bm25_hits,
                candidate_k=candidate_k,
                aud_threshold=a_thresh,
            )

            if use_reranker and audio_candidates:
                t0 = time.perf_counter()
                audio_candidates = self._rerank_audio(query, audio_candidates)
                timings["rerank_ms"] = round((time.perf_counter() - t0) * 1000, 2)

        # Fallback-safe guarantee: never return [] if raw candidates exist
        if not visual_points and not audio_candidates:
            if mode in ("hybrid", "visual") and raw_visual:
                visual_points = raw_visual[:top_k]
            if mode in ("hybrid", "audio") and raw_audio:
                audio_candidates = [
                    _AudioCandidate(id=p.id, score=float(p.score), rank_score=float(p.score), payload=p.payload)
                    for p in raw_audio[:top_k]
                ]

        t0 = time.perf_counter()
        hits = self._fuse_rrf(
            visual_points,
            audio_candidates,
            top_k=top_k,
            use_temporal_dedup=use_temporal_dedup,
            fusion_max_rank=fusion_max_rank,
            vis_weight=vis_weight,
            aud_weight=aud_weight,
        )
        timings["rrf_ms"] = round((time.perf_counter() - t0) * 1000, 2)

        total_ms = round((time.perf_counter() - t_start) * 1000, 2)
        timings["total_ms"] = total_ms

        return {
            "query": query,
            "mode": mode,
            "latency_ms": total_ms,
            "latency_breakdown": timings,
            "results": [h.to_dict() for h in hits],
        }

    def close(self) -> None:
        self.client.close()
        self.vision_embedder.unload()
        self.text_embedder.unload()
        if hasattr(self, "reranker") and self.reranker is not None:
            del self.reranker
            self.reranker = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()