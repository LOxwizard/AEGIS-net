"""Offline local FAISS vector store for FEMA / NWCG SOP retrieval (KB-BE-002).

Uses deterministic local dense feature hashing (word tokens, bigrams, character 3-grams)
indexed in faiss.IndexFlatIP with L2-normalized vectors so retrieval works 100% offline
with zero cloud API dependencies during wildfire communication blackouts.
"""

from __future__ import annotations

import hashlib
import json
import re
from typing import Any

import faiss
import numpy as np

from app.core.config import Settings
from app.core.errors import NotFoundError
from app.models.schemas import RetrievedSOPChunk

EMBEDDING_DIM: int = 256
TOKEN_PATTERN = re.compile(r"[a-z0-9_]+")


def embed_text_deterministic(text: str, dim: int = EMBEDDING_DIM) -> np.ndarray:
    """Create a deterministic L2-normalized float32 vector for offline FAISS cosine search."""
    vec = np.zeros(dim, dtype=np.float32)
    tokens = TOKEN_PATTERN.findall(text.lower())
    if not tokens:
        return vec

    features: list[tuple[str, float]] = []
    for token in tokens:
        features.append((f"w:{token}", 2.0))
        if len(token) >= 4:
            for idx in range(len(token) - 2):
                features.append((f"c:{token[idx : idx + 3]}", 0.5))
    for idx in range(len(tokens) - 1):
        features.append((f"b:{tokens[idx]}_{tokens[idx + 1]}", 1.5))

    for feat, weight in features:
        digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
        raw_int = int.from_bytes(digest, byteorder="little", signed=False)
        bucket = raw_int % dim
        sign = 1.0 if ((raw_int >> 16) & 1) == 0 else -1.0
        vec[bucket] += sign * weight

    norm = float(np.linalg.norm(vec))
    if norm > 0.0:
        vec /= norm
    return vec


class LocalFAISSSOPStore:
    """Builds, persists, reloads, and queries the local offline FAISS SOP index."""

    def __init__(self, settings: Settings) -> None:
        self._sop_dir = settings.resolved_path(settings.sop_docs_dir)
        self._index_dir = settings.resolved_path(settings.faiss_index_dir)
        self._index_path = self._index_dir / "sop.index"
        self._meta_path = self._index_dir / "chunks.json"
        self._index: faiss.IndexFlatIP | None = None
        self._chunks: list[dict[str, Any]] = []
        self._provenance_notice: str = ""

    @property
    def is_ready(self) -> bool:
        """Return whether persisted FAISS index files exist on disk."""
        return self._index_path.is_file() and self._meta_path.is_file()

    def ensure_loaded(self, *, force_rebuild: bool = False) -> None:
        """Load persisted FAISS index or build it deterministically from data/sops/."""
        if not force_rebuild and self._index is not None and self._chunks:
            return
        if not force_rebuild and self.is_ready:
            self._load_from_disk()
            return
        self._build_and_persist()

    def _build_and_persist(self) -> None:
        corpus_file = self._sop_dir / "fema_nwcg_sample_sops.json"
        if not corpus_file.is_file():
            raise NotFoundError(
                f"SOP corpus file not found at {corpus_file}.",
                code="SOP_CORPUS_MISSING",
            )

        payload = json.loads(corpus_file.read_text(encoding="utf-8"))
        self._provenance_notice = str(payload.get("provenance_notice", ""))
        chunks: list[dict[str, Any]] = list(payload.get("chunks", []))
        if not chunks:
            raise NotFoundError("SOP corpus contains zero chunks.", code="SOP_CORPUS_EMPTY")

        vectors = np.vstack(
            [
                embed_text_deterministic(
                    f"{chunk['title']} {' '.join(chunk.get('keywords', []))} {chunk['excerpt']}"
                )
                for chunk in chunks
            ]
        ).astype(np.float32)

        index = faiss.IndexFlatIP(EMBEDDING_DIM)
        index.add(vectors)

        self._index_dir.mkdir(parents=True, exist_ok=True)
        faiss.write_index(index, str(self._index_path))
        self._meta_path.write_text(
            json.dumps(
                {
                    "provenance_notice": self._provenance_notice,
                    "chunks": chunks,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        self._index = index
        self._chunks = chunks

    def _load_from_disk(self) -> None:
        self._index = faiss.read_index(str(self._index_path))
        meta = json.loads(self._meta_path.read_text(encoding="utf-8"))
        self._provenance_notice = str(meta.get("provenance_notice", ""))
        self._chunks = list(meta.get("chunks", []))

    def query(
        self, query_text: str, *, top_k: int = 3
    ) -> tuple[list[RetrievedSOPChunk], list[str]]:
        """Retrieve top-k SOP chunks and aggregated candidate actions from local FAISS."""
        self.ensure_loaded()
        assert self._index is not None

        k = max(1, min(top_k, len(self._chunks)))
        query_vec = embed_text_deterministic(query_text).reshape(1, EMBEDDING_DIM)
        scores, indices = self._index.search(query_vec, k)

        retrieved: list[RetrievedSOPChunk] = []
        candidate_actions: list[str] = []
        seen_actions: set[str] = set()

        for score_val, idx_val in zip(scores[0], indices[0], strict=True):
            if idx_val < 0 or idx_val >= len(self._chunks):
                continue
            chunk = self._chunks[int(idx_val)]
            # Normalize cosine score to [0.0, 1.0] display range
            bounded_score = round(max(0.0, min(1.0, float(score_val))), 4)
            retrieved.append(
                RetrievedSOPChunk(
                    doc_id=chunk["doc_id"],
                    chunk_id=chunk["chunk_id"],
                    title=chunk["title"],
                    score=bounded_score,
                    excerpt=chunk["excerpt"],
                    provenance_notice=self._provenance_notice,
                )
            )
            for action in chunk.get("recommended_actions", []):
                if action not in seen_actions:
                    seen_actions.add(action)
                    candidate_actions.append(action)

        return retrieved, candidate_actions
