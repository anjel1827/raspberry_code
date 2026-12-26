import json
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from recognition.Face_engine import FaceEngine

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".jfif", ".bmp", ".webp"}


class FaceDatabase:
    """
    Scans a known_faces directory (one subfolder per student),
    extracts 512-D normalized ArcFace embeddings via FaceEngine,
    and caches them to disk for fast startup.
    """

    def __init__(
        self,
        known_faces_dir: str = "known_faces",
        cache_path: str = "recognition/embeddings_cache.npz",
    ):
        self.known_faces_dir = Path(known_faces_dir)
        self.cache_path = Path(cache_path)

        # Parallel arrays of per-image embeddings and student labels
        self.embeddings: np.ndarray = np.empty((0, 512), dtype=np.float32)
        self.labels: List[str] = []
        self.image_paths: List[str] = []

        # Per-student L2-normalized mean embeddings (centroids)
        self.centroids: Dict[str, np.ndarray] = {}

    def _scan_files(self) -> List[Tuple[str, Path]]:
        """Return sorted (student_name, image_path) pairs from known_faces_dir."""
        if not self.known_faces_dir.exists():
            raise FileNotFoundError(
                f"Known faces directory not found: {self.known_faces_dir}"
            )

        entries: List[Tuple[str, Path]] = []
        for student_dir in sorted(self.known_faces_dir.iterdir()):
            if not student_dir.is_dir():
                continue
            student_name = student_dir.name
            for img_path in sorted(student_dir.iterdir()):
                if img_path.is_file() and img_path.suffix.lower() in IMAGE_EXTENSIONS:
                    entries.append((student_name, img_path))
        return entries

    def _compute_manifest(self, entries: List[Tuple[str, Path]]) -> List[dict]:
        """Build a lightweight file manifest to detect changes in known_faces."""
        manifest = []
        for student_name, img_path in entries:
            stat = img_path.stat()
            manifest.append({
                "student": student_name,
                "path": str(img_path.as_posix()),
                "mtime_ns": stat.st_mtime_ns,
                "size": stat.st_size,
            })
        return manifest

    @staticmethod
    def _pick_primary_face(results: List[dict]) -> Optional[dict]:
        """Select the largest detected face (by bounding box area)."""
        if not results:
            return None
        return max(
            results,
            key=lambda r: max(0, r["bbox"][2] - r["bbox"][0])
            * max(0, r["bbox"][3] - r["bbox"][1]),
        )

    def _extract_from_image(
        self, engine: FaceEngine, img_path: Path
    ) -> Optional[np.ndarray]:
        """Load an image and extract a single normalized 512-D face embedding."""
        img = cv2.imread(str(img_path))
        if img is None:
            print(f"[FaceDatabase] Warning: Could not read image {img_path}")
            return None

        results = engine.process_frame(img)
        if not results:
            # Retry with border padding for tightly cropped portraits
            h, w = img.shape[:2]
            pad_y, pad_x = max(40, h // 2), max(40, w // 2)
            padded = cv2.copyMakeBorder(
                img, pad_y, pad_y, pad_x, pad_x, cv2.BORDER_CONSTANT, value=(0, 0, 0)
            )
            results = engine.process_frame(padded)

        face = self._pick_primary_face(results)
        if face is None:
            print(f"[FaceDatabase] Warning: No face detected in {img_path}")
            return None

        emb = face["embedding"]
        norm = np.linalg.norm(emb)
        if norm == 0:
            return None
        return (emb / norm).astype(np.float32)

    def _build_centroids(self) -> None:
        """Compute L2-normalized mean embedding per student."""
        self.centroids = {}
        if len(self.labels) == 0:
            return

        grouped: Dict[str, List[np.ndarray]] = {}
        for label, emb in zip(self.labels, self.embeddings):
            grouped.setdefault(label, []).append(emb)

        for label, embs in grouped.items():
            mean_emb = np.mean(np.stack(embs, axis=0), axis=0)
            norm = np.linalg.norm(mean_emb)
            if norm > 0:
                self.centroids[label] = (mean_emb / norm).astype(np.float32)

    def build(self, engine: FaceEngine, force_rebuild: bool = False) -> None:
        """
        Load cached embeddings if known_faces hasn't changed;
        otherwise extract embeddings from all student folders and save cache.
        """
        entries = self._scan_files()
        manifest = self._compute_manifest(entries)
        manifest_json = json.dumps(manifest, sort_keys=True)

        if not force_rebuild and self.cache_path.exists():
            try:
                data = np.load(self.cache_path, allow_pickle=False)
                cached_manifest = str(data["manifest_json"].item())
                if cached_manifest == manifest_json:
                    self.embeddings = data["embeddings"].astype(np.float32)
                    self.labels = [str(x) for x in data["labels"].tolist()]
                    self.image_paths = [str(x) for x in data["image_paths"].tolist()]
                    self._build_centroids()
                    print(
                        f"[FaceDatabase] Loaded {len(self.labels)} embeddings "
                        f"for {len(self.centroids)} students from cache."
                    )
                    return
            except Exception as exc:
                print(f"[FaceDatabase] Cache invalid, rebuilding ({exc}).")

        embeddings_list: List[np.ndarray] = []
        labels_list: List[str] = []
        paths_list: List[str] = []

        for student_name, img_path in entries:
            emb = self._extract_from_image(engine, img_path)
            if emb is not None:
                embeddings_list.append(emb)
                labels_list.append(student_name)
                paths_list.append(str(img_path.as_posix()))

        if embeddings_list:
            self.embeddings = np.stack(embeddings_list, axis=0).astype(np.float32)
        else:
            self.embeddings = np.empty((0, 512), dtype=np.float32)

        self.labels = labels_list
        self.image_paths = paths_list
        self._build_centroids()

        os.makedirs(self.cache_path.parent, exist_ok=True)
        np.savez(
            self.cache_path,
            embeddings=self.embeddings,
            labels=np.array(self.labels),
            image_paths=np.array(self.image_paths),
            manifest_json=np.array(manifest_json),
        )
        print(
            f"[FaceDatabase] Extracted and cached {len(self.labels)} embeddings "
            f"for {len(self.centroids)} students."
        )
