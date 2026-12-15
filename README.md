<p align="center">
  <img src="assets/banner.png" alt="Lomuvis — Local Multimodal Video Search" width="100%" />
</p>

# Lomuvis — Local Multimodal Video Search

**Lomuvis** (**Lo**cal **Mu**ltimodal **Vi**deo **S**earch) is a local semantic search engine ("Ctrl+F for local videos") that indexes raw `.mp4` files across **visual keyframes** and **spoken audio** and jumps directly to the exact matching timestamp in a lightweight HTML5 web player—running end-to-end inside a **4 GB VRAM** budget with no Docker or cloud dependencies.

<p align="center">
  <img src="assets/demo.png" alt="Lomuvis Web UI Demo" width="100%" />
</p>

---

## System Architecture

```text
Offline Ingestion (Sequential GPU Passes, < 1.8 GB Peak VRAM)
─────────────────────────────────────────────────────────────
  video.mp4 ──► PySceneDetect (scene cuts + gap fallback)
                  └──► SigLIP 2 (FP16, 768-d) ──► Cosine Dedup (>= 0.95) ──► Qdrant [visual]
            ──► Faster-Whisper (INT8, 20s chunks / 5s overlap)
                  └──► BGE-small (384-d) + BM25 Index ─────────────────────► Qdrant [audio]

Online Hybrid Retrieval (< 100 ms P50 Latency, ~1.1 GB Resident VRAM)
─────────────────────────────────────────────────────────────────────
  Query ──► SigLIP 2 Text Tower ──► Visual Top-K ──► Score Gate (>= 0.12) ──┐
        ──► BGE + BM25 ───────────► Audio Top-K  ──► MiniLM Cross-Encoder ──┼─► RRF Fusion (k=15)
                                                     + Score Gate (>= 0.55) ┘     + Z-Score Tie-Break
                                                                                  + Temporal Dedup
                                                                                  └─► FastAPI + HTML5 Player
```

### 1. Offline Ingestion (`src/ingest/`)

- **Scene Detection (`PySceneDetect`):** Extracts representative keyframes at visual cuts with fallback interval sampling for static shots and cosine near-duplicate pruning (`>= 0.95`), reducing redundant frames by **>98%**.
- **Audio Pass (`Faster-Whisper` + `BGE`):** Transcribes speech in `INT8` precision into overlapping **20s windows (5s overlap)** and embeds transcript chunks with `BAAI/bge-small-en-v1.5` (384-d).
- **Visual Pass (`SigLIP 2`):** Encodes keyframes in `FP16` with `google/siglip2-base-patch16-224` (768-d) in a separate sequential pass with explicit CUDA cache flushes so ingestion stays comfortably under **4 GB VRAM**.
- **Local Vector Storage (`Qdrant` Local Mode):** Persists independent visual and audio collections plus timestamp metadata directly on disk using deterministic `uuid5` IDs so re-indexing is idempotent.

### 2. Online Hybrid Retrieval (`src/search/retriever.py`)

- **Dual-Space + Lexical Search:** Encodes queries into both vector spaces (`SigLIP 2` text tower + `BGE`), paired with an in-memory **BM25** lexical pass over transcripts to catch exact technical terms and proper nouns.
- **Cross-Encoder Reranking:** Reranks top audio candidates with `cross-encoder/ms-marco-MiniLM-L6-v2` for sharper top-1 semantic precision on paraphrased queries.
- **Calibrated RRF & Temporal Localization:** Fuses visual and audio lists via **Reciprocal Rank Fusion** (`k=15`, `w_vis=1.15`, `w_aud=1.0`) with fallback-safe score gating (`τ_vis=0.12`, `τ_aud=0.55`), `FUSION_MAX_RANK=8` coincidence guards, within-modality **Z-score tie-breaking**, pinpoint visual timestamp anchoring, and span-capped temporal deduplication (`2.5s` visual dedup, `5.0s` cross-modal merge, `15.0s` max span).

### 3. Web UI (`src/api/main.py` & `frontend/index.html`)

- Zero-build dark UI served by **FastAPI** with seekable HTTP byte-range video streaming.
- Interactive **Match Timeline** plotting clickable, color-coded pins (emerald = visual, amber = audio, indigo = fused) directly beneath the player.
- Keyboard shortcuts (`Ctrl+K` / `/`), playback controls (`-5s` / `+5s`, `1x`–`2x` speed), highlighted query keywords in transcripts, saved recent searches, and live component-level latency telemetry.

---

## Key Engineering Decisions

- **Independent Embedding Spaces over Forced Joint Spaces:** Visual frames (768-d) and transcripts (384-d) are indexed separately and fused at rank time via RRF, avoiding cross-modal alignment loss while keeping index storage at **~7.5 MB per hour of video**.
- **Modality-Calibrated Score Gating over Hard Query Routing:** Rather than using a brittle pre-retrieval classifier that breaks on ambiguous queries, both modalities run in parallel and filter low-confidence noise independently before fusion—with fallback guards so queries never return empty results.
- **Within-Modality Z-Score Tie-Breaking:** SigLIP 2 cosines (`~0.12–0.25`), BGE cosines (`~0.55–0.85`), and Cross-Encoder logits live on incompatible scales. Breaking RRF ties with within-modality Z-score peakiness prevents higher-magnitude audio scores from systematically overriding sharp visual matches.
- **Visual Timestamp Anchoring:** When a pinpoint visual frame merges with a wider 20s transcript window, anchoring the fused hit to the visual frame prevents 5–10s timestamp drift.

---

## Benchmarks & Ablation Study

Evaluated on **50 English videos** (**133.4 minutes** total across coding explainers, science/education, DIY/crafts, product unboxings, and movie trailers — **1,750 deduplicated keyframes** and **615 transcript chunks**) running locally on an **NVIDIA GeForce RTX 2050 (4 GB VRAM)**.

- **Indexing Throughput:** `3.24x` real-time (133.4 min indexed in 2,472.4s)
- **Vector Index Footprint:** `16.63 MB` total (**~7.5 MB / hour** of video)
- **Evaluation Protocol:** 150 balanced queries (50 visual, 50 audio, 50 cross-modal) stratified into **75 validation (`eval/val_75.json`)** and **75 held-out test (`eval/test_75.json`)** queries with **±3.0s** timestamp tolerance to prevent tuning leakage.

### 1. Progressive Retrieval Ablation — Validation (`eval/val_75.json`)

| Configuration                       | Recall@1  | Recall@5  | Recall@10 |    MRR    | P50 Latency | P95 Latency  |
| :---------------------------------- | :-------: | :-------: | :-------: | :-------: | :---------: | :----------: |
| **Visual Only** (SigLIP 2)          |   44.0%   |   77.3%   |   84.0%   |   0.573   |  106.5 ms   |   128.2 ms   |
| **Audio Only** (Dense + BM25)       |   36.0%   |   62.7%   |   72.0%   |   0.473   |   39.9 ms   |   67.6 ms    |
| **Audio Only** (+ Cross-Encoder)    |   42.7%   |   60.0%   |   70.7%   |   0.512   |   80.2 ms   |   114.9 ms   |
| **Hybrid** (Raw RRF)                |   50.7%   |   89.3%   |   98.7%   |   0.657   |  139.9 ms   |   252.0 ms   |
| **Hybrid + Gating + Dedup + BM25**  |   52.0%   |   92.0%   |   97.3%   |   0.677   |  146.9 ms   |   214.0 ms   |
| **Full Pipeline (+ Cross-Encoder)** | **54.7%** | **92.0%** | **97.3%** | **0.705** | **89.6 ms** | **119.3 ms** |

### 2. Locked Holdout Evaluation — Test (`eval/test_75.json`)

| Configuration                       | Recall@1  | Recall@5  | Recall@10 |    MRR    | P50 Latency | P95 Latency  |
| :---------------------------------- | :-------: | :-------: | :-------: | :-------: | :---------: | :----------: |
| **Visual Only** (SigLIP 2)          |   37.3%   |   74.7%   |   84.0%   |   0.527   |   39.5 ms   |   71.6 ms    |
| **Audio Only** (Dense + BM25)       |   40.0%   |   65.3%   |   76.0%   |   0.513   |   24.8 ms   |   49.2 ms    |
| **Audio Only** (+ Cross-Encoder)    |   45.3%   |   68.0%   |   76.0%   |   0.546   |   61.0 ms   |   83.5 ms    |
| **Hybrid** (Raw RRF)                |   45.3%   |   84.0%   |   93.3%   |   0.608   |   61.2 ms   |   90.2 ms    |
| **Hybrid + Gating + Dedup + BM25**  |   44.0%   | **85.3%** |   93.3%   |   0.592   |   60.9 ms   |   81.8 ms    |
| **Full Pipeline (+ Cross-Encoder)** | **48.0%** |   84.0%   | **93.3%** | **0.631** | **98.0 ms** | **117.2 ms** |

### 3. Recall@5 by Query Category (`eval/test_75.json`, Full Pipeline)

| Category (n)         | Visual Only | Audio Only (+ Cross-Encoder) | Full Pipeline |
| :------------------- | :---------: | :--------------------------: | :-----------: |
| **Audio** (25)       |    52.0%    |            92.0%             |   **80.0%**   |
| **Cross-Modal** (25) |    88.0%    |            76.0%             |   **88.0%**   |
| **Visual** (25)      |    84.0%    |            36.0%             |   **84.0%**   |

### 4. Mean Query Latency Breakdown (`eval/test_75.json`, Total = `98.28 ms`)

| Stage                                 | Mean (ms) | Share |
| :------------------------------------ | :-------: | :---: |
| Visual Query Embed (`SigLIP 2`)       | 19.79 ms  | 20.1% |
| Visual Qdrant Search                  | 12.53 ms  | 12.7% |
| Audio Query Embed (`BGE-small`)       | 29.21 ms  | 29.7% |
| Audio Qdrant Search + BM25            |  3.96 ms  | 4.0%  |
| Cross-Encoder Rerank (`MiniLM-L6-v2`) | 32.02 ms  | 32.6% |
| RRF Fusion & Temporal Dedup           |  0.61 ms  | 0.6%  |

---

## Project Structure

```text
lomuvis/
├── assets/                  # Logo, README banner, and web UI demo screenshot
├── data/
│   ├── videos/              # Local .mp4 files (gitignored)
│   ├── keyframes/           # Extracted .jpg keyframes (gitignored)
│   └── qdrant_db/           # Local on-disk Qdrant collections (gitignored)
├── src/
│   ├── config.py            # Model IDs, VRAM/batch settings, RRF & gating thresholds
│   ├── ingest/
│   │   ├── scenes.py        # PySceneDetect keyframe extraction
│   │   ├── audio.py         # Faster-Whisper INT8 transcription & window chunking
│   │   ├── embedders.py     # SigLIP 2 (vision/text) & BGE (transcript) wrappers
│   │   └── indexer.py       # Sequential GPU ingestion -> Qdrant local store
│   ├── search/
│   │   └── retriever.py     # Dual search, BM25, MiniLM reranker, calibrated RRF
│   └── api/
│       └── main.py          # FastAPI endpoints & seekable byte-range streaming
├── frontend/
│   └── index.html           # Zero-build search UI + match-timeline video player
├── eval/
│   ├── benchmark.py         # Progressive ablation & latency telemetry harness
│   ├── val_75.json          # 75-query stratified validation split
│   └── test_75.json         # 75-query locked holdout test split
└── requirements.txt
```

---

## Quickstart

```bash
# 1. Clone & set up environment
git clone https://github.com/Utkarshrana2903/lomuvis.git
cd lomuvis
python -m venv .venv
.venv\Scripts\activate   # Windows (use `source .venv/bin/activate` on macOS/Linux)

# 2. Install PyTorch (CUDA) + dependencies
pip install -r requirements.txt

# 3. Drop .mp4 files into data/videos/ and index them
python -m src.ingest.indexer data/videos

# 4. Launch the FastAPI server & web UI
python -m uvicorn src.api.main:app --host 127.0.0.1 --port 8000
# Open http://127.0.0.1:8000

# 5. Run the evaluation benchmark (validation or locked holdout test)
python -m eval.benchmark eval/val_75.json
python -m eval.benchmark eval/test_75.json
```

---

## Known Limitations & Future Work

- **Frame-Level vs. Temporal Action Modeling:** Embedding single keyframes via SigLIP 2 keeps indexing fast on 4 GB VRAM, but limits discrimination on directional motion or multi-frame state transitions compared to video-native encoders (e.g., X-CLIP / InternVideo).
- **Recurring-Subject Timestamp Localization:** Error analysis on `val_75.json` showed that most remaining Top-5 misses retrieve the **correct video** at an earlier or later appearance of the same object/topic, pointing to multi-frame context pooling or sliding-window reranking as the next accuracy lever.
- **Query-Adaptive Fusion & ONNX Quantization:** Learning query-dependent visual/audio weights would further reduce single-modality dilution on pure spoken queries, while exporting BGE and MiniLM to ONNX INT8 would cut query encoding/reranking latency roughly in half.
