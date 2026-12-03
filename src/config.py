from pathlib import Path

# Project root & data directories
ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
VIDEOS_DIR = DATA_DIR / "videos"
KEYFRAMES_DIR = DATA_DIR / "keyframes"
QDRANT_DIR = DATA_DIR / "qdrant_db"

# Ensure directories exist
for d in (VIDEOS_DIR, KEYFRAMES_DIR, QDRANT_DIR):
    d.mkdir(parents=True, exist_ok=True)

# --- Scene Detection (PySceneDetect) ---
SCENE_THRESHOLD = 27.0       # Lower = more sensitive to subtle cuts; default is 27.0
MIN_SCENE_LEN_SEC = 1.0      # Ignore micro-cuts shorter than 1 second
MAX_SCENE_GAP_SEC = 10.0     # If a static shot lasts >10s (e.g., a lecture), sample every 10s

# --- Models (Sized for 4 GB VRAM, loaded sequentially) ---
VISION_MODEL_ID = "google/siglip2-base-patch16-224"
VISION_BATCH_SIZE = 16       # Safe batch size in FP16 for 4 GB VRAM

WHISPER_MODEL_SIZE = "small" # "small" (~0.5 GB in int8) or "distil-large-v3" (~1.5 GB)
WHISPER_COMPUTE_TYPE = "int8"

TEXT_EMBED_MODEL_ID = "BAAI/bge-small-en-v1.5"
TRANSCRIPT_WINDOW_SEC = 20.0 # Group spoken words into ~20s searchable chunks
TRANSCRIPT_OVERLAP_SEC = 5.0 # Overlap so a sentence split on a boundary isn't lost

# --- Qdrant Collections ---
VISUAL_COLLECTION = "video_visual_frames"
AUDIO_COLLECTION = "video_audio_chunks"

# --- Hybrid Search (Reciprocal Rank Fusion) ---
RRF_K = 15                     # Steeper rank decay preserves top-3 single-modality hits
VISUAL_DEDUP_WINDOW_SEC = 2.5  # Tight window for collapsing adjacent visual keyframes
TIME_MERGE_WINDOW_SEC = 5.0    # Cross-modal window for aligning visual hits with audio chunks
MAX_CLUSTER_SPAN_SEC = 15.0    # Cap visual cluster width so distinct events don't chain together
FUSION_MAX_RANK = 8            # Only apply dual-modality RRF boost when both ranks are within top-N
VISUAL_RRF_WEIGHT = 1.15       # Slight visual boost to balance visual vs. audio recall
AUDIO_RRF_WEIGHT = 1.0         # Baseline audio RRF weight
AUDIO_SCORE_THRESHOLD = 0.55   # Conservative BGE gate (with fallback so [] is never returned)
VISUAL_SCORE_THRESHOLD = 0.12   # Keep all SigLIP 2 candidates (fallback-safe)

# --- Lexical Audio Search (In-Memory BM25) ---
BM25_RRF_WEIGHT = 0.5          # Weight of sparse BM25 relative to dense BGE inside audio retrieval
BM25_MIN_SCORE = 2.0           # Minimum BM25 score to bypass a borderline dense BGE threshold

# --- Redundancy Suppression ---
DEDUP_COSINE_THRESHOLD = 0.95  # Skip consecutive keyframes that are >95% visually identical

# --- Second-Stage Audio Reranker (Cross-Encoder) ---
RERANKER_MODEL_ID = "cross-encoder/ms-marco-MiniLM-L6-v2"
RERANK_TOP_N = 15              # Rerank top-15 audio candidates in one GPU batch (~10-15ms)