from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal, Optional

from fastapi import FastAPI, Query
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from src.config import KEYFRAMES_DIR, ROOT_DIR, VIDEOS_DIR
from src.search.retriever import MultimodalRetriever

retriever: Optional[MultimodalRetriever] = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global retriever
    retriever = MultimodalRetriever()
    yield
    if retriever is not None:
        retriever.close()


app = FastAPI(title="Lomuvis — Local Multimodal Search Engine", lifespan=lifespan)

# Serve local videos (supports HTML5 seeking) and keyframe thumbnails
app.mount("/videos", StaticFiles(directory=str(VIDEOS_DIR)), name="videos")
app.mount("/keyframes", StaticFiles(directory=str(KEYFRAMES_DIR)), name="keyframes")


def _to_keyframe_url(frame_path: Optional[str]) -> Optional[str]:
    if not frame_path:
        return None
    try:
        rel = Path(frame_path).resolve().relative_to(KEYFRAMES_DIR.resolve())
        return f"/keyframes/{rel.as_posix()}"
    except ValueError:
        return None


@app.get("/")
def serve_frontend():
    return FileResponse(ROOT_DIR / "frontend" / "index.html")


@app.get("/api/videos")
def list_videos():
    videos = sorted(VIDEOS_DIR.glob("*.mp4"))
    return {
        "videos": [
            {"video_id": v.stem, "video_file": v.name, "url": f"/videos/{v.name}"}
            for v in videos
        ]
    }


@app.get("/api/search")
def search_videos(
    q: str = Query(..., min_length=1, description="Natural-language search query"),
    mode: Literal["hybrid", "visual", "audio"] = "hybrid",
    top_k: int = Query(5, ge=1, le=20),
    video_id: Optional[str] = None,
):
    assert retriever is not None
    data = retriever.search(query=q, top_k=top_k, mode=mode, video_id=video_id or None)

    for hit in data["results"]:
        hit["video_url"] = f"/videos/{hit['video_file']}"
        hit["thumbnail_url"] = _to_keyframe_url(hit.get("frame_path"))

    return data