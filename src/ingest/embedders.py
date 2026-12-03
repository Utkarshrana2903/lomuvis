import gc
from pathlib import Path
from typing import List

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from sentence_transformers import SentenceTransformer
from transformers import AutoModel, AutoProcessor

from src.config import TEXT_EMBED_MODEL_ID, VISION_BATCH_SIZE, VISION_MODEL_ID


def _to_tensor(output) -> torch.Tensor:
    """Handles both raw Tensor and ModelOutput objects across transformers versions."""
    if isinstance(output, torch.Tensor):
        return output
    if hasattr(output, "pooler_output") and output.pooler_output is not None:
        return output.pooler_output
    return output[0]


class SigLIP2Embedder:
    """Encodes video keyframes and natural-language queries into a shared visual-text space."""

    def __init__(self, model_id: str = VISION_MODEL_ID):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.dtype = torch.float16 if self.device == "cuda" else torch.float32

        print(f"[embedders] Loading SigLIP 2 '{model_id}' on {self.device} ({self.dtype})...")
        self.processor = AutoProcessor.from_pretrained(model_id)
        self.model = AutoModel.from_pretrained(model_id).to(self.device, dtype=self.dtype)
        self.model.eval()

    @torch.inference_mode()
    def embed_images(
        self,
        image_paths: List[str | Path],
        batch_size: int = VISION_BATCH_SIZE,
    ) -> np.ndarray:
        if not image_paths:
            return np.empty((0, 0), dtype=np.float32)

        all_vecs: List[np.ndarray] = []
        for i in range(0, len(image_paths), batch_size):
            batch_paths = image_paths[i : i + batch_size]
            images = [Image.open(p).convert("RGB") for p in batch_paths]

            inputs = self.processor(images=images, return_tensors="pt")
            inputs = {
                k: v.to(self.device, dtype=self.dtype if v.is_floating_point() else None)
                for k, v in inputs.items()
            }

            feats = _to_tensor(self.model.get_image_features(**inputs))
            feats = F.normalize(feats.float(), p=2, dim=-1)
            all_vecs.append(feats.cpu().numpy())

        return np.vstack(all_vecs).astype(np.float32)

    @torch.inference_mode()
    def embed_texts(self, texts: List[str]) -> np.ndarray:
        if not texts:
            return np.empty((0, 0), dtype=np.float32)

        # SigLIP 2 expects max_length padding and lowercase prompts for best retrieval accuracy
        cleaned = [t.lower().strip() for t in texts]
        inputs = self.processor(
            text=cleaned,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        feats = _to_tensor(self.model.get_text_features(**inputs))
        feats = F.normalize(feats.float(), p=2, dim=-1)
        return feats.cpu().numpy().astype(np.float32)

    def unload(self) -> None:
        del self.model
        del self.processor
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


class TextEmbedder:
    """Encodes transcript chunks and text queries using BGE-small."""

    QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

    def __init__(self, model_id: str = TEXT_EMBED_MODEL_ID):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"[embedders] Loading BGE '{model_id}' on {self.device}...")
        self.model = SentenceTransformer(model_id, device=self.device)

    def embed_passages(self, texts: List[str], batch_size: int = 32) -> np.ndarray:
        if not texts:
            return np.empty((0, 0), dtype=np.float32)
        vecs = self.model.encode(
            texts,
            batch_size=batch_size,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return np.asarray(vecs, dtype=np.float32)

    def embed_query(self, query: str) -> np.ndarray:
        vec = self.model.encode(
            [self.QUERY_PREFIX + query.strip()],
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return np.asarray(vec[0], dtype=np.float32)

    def unload(self) -> None:
        del self.model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()