from dataclasses import dataclass
from typing import Dict, List, Literal, Optional

import numpy as np

from recognition.database import FaceDatabase


@dataclass
class MatchResult:
    """Result of matching a face embedding against known students."""

    name: str
    score: float
    matched: bool
    confidence: float = 0.0
    student_id: Optional[str] = None


class FaceMatcher:
    """
    Cosine-similarity matcher for 512-D normalized ArcFace embeddings.
    """

    def __init__(
        self,
        threshold: float = 0.45,
        strategy: Literal["max", "centroid"] = "max",
    ):
        self.threshold = threshold
        self.strategy = strategy
        self._gallery_embeddings = np.empty((0, 512), dtype=np.float32)
        self._gallery_labels: List[str] = []

    def fit(self, database: FaceDatabase) -> None:
        """Load gallery embeddings and labels from a FaceDatabase."""
        if self.strategy == "centroid":
            if not database.centroids:
                self._gallery_embeddings = np.empty((0, 512), dtype=np.float32)
                self._gallery_labels = []
                return
            labels = sorted(database.centroids.keys())
            self._gallery_labels = labels
            self._gallery_embeddings = np.stack(
                [database.centroids[lbl] for lbl in labels], axis=0
            ).astype(np.float32)
        else:
            if len(database.labels) == 0:
                self._gallery_embeddings = np.empty((0, 512), dtype=np.float32)
                self._gallery_labels = []
                return
            self._gallery_embeddings = database.embeddings.astype(np.float32)
            self._gallery_labels = list(database.labels)

    def fit_arrays(
        self, embeddings: np.ndarray, labels: List[str]
    ) -> None:
        """Load gallery directly from (N, 512) normalized embeddings and labels."""
        if len(labels) == 0 or embeddings.size == 0:
            self._gallery_embeddings = np.empty((0, 512), dtype=np.float32)
            self._gallery_labels = []
            return
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1.0, norms)
        self._gallery_embeddings = (embeddings / norms).astype(np.float32)
        self._gallery_labels = list(labels)

    @staticmethod
    def calibrate_confidence(score: float, threshold: float = 0.45) -> float:
        """
        Map raw ArcFace cosine similarity into a calibrated [0.0, 1.0] confidence.
        Same-person ArcFace cosine similarities typically lie in [0.50, 0.75] while
        impostors lie below 0.38, so centering a logistic curve just below the
        threshold maps solid matches (>= 0.55) to >= 0.90 without weakening the
        raw-score threshold check.
        """
        midpoint = threshold - 0.08
        steepness = 13.0
        val = 1.0 / (1.0 + float(np.exp(-steepness * (score - midpoint))))
        return float(np.clip(val, 0.0, 0.999))

    def match(
        self,
        embedding: Optional[np.ndarray],
        threshold: Optional[float] = None,
    ) -> MatchResult:
        """
        Compare a single 512-D embedding against the gallery using cosine similarity.
        """
        thresh = self.threshold if threshold is None else threshold
        if (
            embedding is None
            or len(self._gallery_labels) == 0
            or self._gallery_embeddings.shape[0] == 0
        ):
            return MatchResult(name="Unknown", score=0.0, matched=False, confidence=0.0)

        emb = np.asarray(embedding, dtype=np.float32).reshape(-1)
        norm = np.linalg.norm(emb)
        if norm == 0:
            return MatchResult(name="Unknown", score=0.0, matched=False, confidence=0.0)
        emb = emb / norm

        # Cosine similarity (gallery embeddings are already L2-normalized)
        similarities = self._gallery_embeddings @ emb
        best_idx = int(np.argmax(similarities))
        best_score = float(similarities[best_idx])
        confidence = self.calibrate_confidence(best_score, thresh)

        if best_score >= thresh:
            return MatchResult(
                name=self._gallery_labels[best_idx],
                score=best_score,
                matched=True,
                confidence=confidence,
            )

        return MatchResult(
            name="Unknown",
            score=best_score,
            matched=False,
            confidence=confidence,
        )

    def match_scores_by_student(
        self, embedding: Optional[np.ndarray]
    ) -> Dict[str, float]:
        """Return the highest cosine similarity score per student."""
        if (
            embedding is None
            or len(self._gallery_labels) == 0
            or self._gallery_embeddings.shape[0] == 0
        ):
            return {}

        emb = np.asarray(embedding, dtype=np.float32).reshape(-1)
        norm = np.linalg.norm(emb)
        if norm == 0:
            return {}
        emb = emb / norm

        similarities = self._gallery_embeddings @ emb
        scores: Dict[str, float] = {}
        for label, sim in zip(self._gallery_labels, similarities):
            val = float(sim)
            if label not in scores or val > scores[label]:
                scores[label] = val
        return scores
