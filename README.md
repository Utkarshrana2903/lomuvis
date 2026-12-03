# Video Ctrl+F — Local Multimodal Video Search Engine

A local semantic search engine ("Ctrl+F for videos") that indexes raw `.mp4` videos across **visual frames** and **spoken audio** and jumps directly to the exact matching timestamp in an HTML5 web player.

![Video Ctrl+F Demo](assets/demo.png)

## Architecture

1. **Offline Ingestion (`src/ingest/`)**
   - **Scene Detection (`PySceneDetect`):** Extracts representative keyframes at visual cuts with fallback interval sampling for static shots and cosine near-duplicate suppression (`>= 0.95`).
   - **Audio Pass (`Faster-Whisper`):** Transcribes speech in `INT8` precision into overlapping 20s windows (5s overlap) and embeds chunks with `BAAI/bge-small-en-v1.5`.
   - **Visual Pass (`SigLIP 2`):** Encodes keyframes in `FP16` with `google/siglip2-base-patch16-224` sequentially so ingestion stays within **4 GB VRAM**.
   - **Storage (`Qdrant` Local Mode):** Persists visual and audio vectors + timestamp metadata directly on disk (no Docker required).

2. **Online Hybrid Retrieval (`src/search/retriever.py`)**
   - Encodes queries into both vector spaces (`SigLIP 2` text tower + `BGE`), plus an in-memory **BM25** lexical pass over transcripts.
   - Reranks top-15 audio candidates with a Cross-Encoder (`cross-encoder/ms-marco-MiniLM-L6-v2`).
   - Fuses visual and audio rankings via **Reciprocal Rank Fusion (RRF)** (`k=15`) with score gating, Z-score tie-breaking, and span-capped temporal clustering.

3. **Web UI (`src/api/main.py` & `frontend/index.html`)**
   - FastAPI server with seekable byte-range video streaming, clickable match-timeline pins, keyboard shortcuts (`Ctrl+K` / `/`), and live component latency telemetry.

---

## Benchmarks

Evaluated on **50 videos (133.4 minutes total; 1,750 keyframes + 615 audio chunks)** running locally on an **NVIDIA GeForce RTX 2050 (4 GB VRAM)**:

- **Indexing Speed:** `3.24x` real-time
- **Vector Storage Footprint:** `7.5 MB / hour` of video
- **150-Query Benchmark (Base Hybrid Pipeline):** `86.0%` Recall@5, `95.3%` Recall@10, `0.645` MRR (`96.0%` Recall@5 on cross-modal queries), `49.5 ms` P50 / `63.8 ms` P95 latency

### Progressive Retrieval Ablation (`eval/val_75.json`, ±3.0s tolerance)

| Configuration                    | Recall@1  | Recall@5  | Recall@10 |    MRR    | P50 Latency | P95 Latency |
| :------------------------------- | :-------: | :-------: | :-------: | :-------: | :---------: | :---------: |
| **Visual Only**                  |   44.0%   |   77.3%   |   84.0%   |   0.573   |   52.9 ms   |   63.4 ms   |
| **Audio Only (Dense)**           |   36.0%   |   62.7%   |   70.7%   |   0.465   |   43.1 ms   |   50.4 ms   |
| **Audio Only (Dense + BM25)**    |   36.0%   |   62.7%   |   72.0%   |   0.473   |   46.7 ms   |   71.9 ms   |
| **Hybrid (Raw RRF)**             |   45.3%   |   84.0%   |   96.0%   |   0.615   |   95.8 ms   |  111.9 ms   |
| **Hybrid + Gating + Dedup**      |   48.0%   |   89.3%   |   97.3%   |   0.659   |   95.2 ms   |  146.0 ms   |
| **Full Pipeline (+ BM25 Audio)** | **50.7%** | **89.3%** | **96.0%** | **0.666** |   97.2 ms   |  116.9 ms   |

### Recall@5 by Query Category (`eval/val_75.json`)

| Category (n)         | Visual Only | Audio Only (Dense+BM25) | Full Pipeline |
| :------------------- | :---------: | :---------------------: | :-----------: |
| **audio** (25)       |    44.0%    |          88.0%          |   **88.0%**   |
| **cross_modal** (25) |    88.0%    |          76.0%          |   **88.0%**   |
| **visual** (25)      |   100.0%    |          24.0%          |   **92.0%**   |

---

## Quickstart

```bash
# 1. Clone & set up environment
git clone [https://github.com/](https://github.com/)https://github.com/Utkarshrana2903/video-ctrl-f.git
cd video-ctrl-f
python -m venv .venv
.venv\Scripts\activate   # Windows

# 2. Install PyTorch (CUDA) + dependencies
pip install -r requirements.txt

# 3. Drop .mp4 files into data/videos/ and index them
python -m src.ingest.indexer data/videos

# 4. Launch the FastAPI server & web UI
python -m uvicorn src.api.main:app --host 127.0.0.1 --port 8000
# Open [http://127.0.0.1:8000](http://127.0.0.1:8000)

# 5. Run the evaluation benchmark
python -m eval.benchmark eval/val_75.json
```
