from dataclasses import dataclass
from typing import List, Tuple

import cv2
import numpy as np

from recognition.Face_engine import FaceEngine
from recognition.liveness import LivenessDetector, LivenessResult
from recognition.matcher import FaceMatcher, MatchResult


@dataclass
class FaceResult:
    """Combined detection, liveness, and recognition output for one face."""

    bbox: Tuple[int, int, int, int]
    detector_score: float
    liveness: LivenessResult
    match: MatchResult


class RecognitionPipeline:
    """
    End-to-end face recognition & anti-spoofing pipeline:
    1. Detect faces & extract 512-D ArcFace embeddings (InsightFace).
    2. Verify liveness with MiniFASNet (reject phone/print spoofs).
    3. Match live faces against the gallery synchronized from the backend.
    """

    def __init__(
        self,
        models_dir: str = "recognition/models",
        model_name: str = "buffalo_sc",
        detection_size: Tuple[int, int] = (640, 640),
        recognition_threshold: float = 0.45,
        liveness_threshold: float = 0.65,
    ):
        self.engine = FaceEngine(
            model_name=model_name, detection_size=detection_size
        )
        self.liveness = LivenessDetector(
            models_dir=models_dir, threshold=liveness_threshold
        )
        self.matcher = FaceMatcher(
            threshold=recognition_threshold, strategy="max"
        )
        self._initialized = False
        self._remote_gallery = None

    def initialize(self, remote: bool = True) -> None:
        """Load models and start with an empty synchronized gallery."""
        if not remote:
            raise RuntimeError("Standalone recognition has been removed. Pair the device with Live Trace.")
        self.engine.load_model()
        self.liveness.load_models()
        self.set_remote_gallery(np.empty((0, 512), dtype=np.float32), [], {})
        self._initialized = True

    def set_remote_gallery(self, embeddings, student_ids, names):
        # Build a complete replacement before publishing it to the inference thread.
        matcher = FaceMatcher(threshold=self.matcher.threshold, strategy="max")
        matcher.fit_arrays(embeddings, student_ids)
        self._remote_gallery = (matcher, dict(names))

    def process_frame(self, frame: np.ndarray) -> List[FaceResult]:
        """Run detection, liveness check, and recognition on a BGR frame."""
        if not self._initialized:
            raise RuntimeError("Call initialize() before process_frame().")

        faces = self.engine.detect_faces(frame)
        results: List[FaceResult] = []
        gallery = self._remote_gallery
        matcher, names = gallery

        for face in faces:
            bbox_arr = face.bbox.astype(int)
            bbox = (
                int(bbox_arr[0]),
                int(bbox_arr[1]),
                int(bbox_arr[2]),
                int(bbox_arr[3]),
            )
            det_score = float(face.det_score)

            liveness_res = self.liveness.predict(frame, bbox)

            if liveness_res.is_live:
                embedding = self.engine.extract_embedding(face)
                match_res = matcher.match(embedding)
                if match_res.matched:
                    match_res.student_id = match_res.name
                    match_res.name = names[match_res.student_id]
            else:
                match_res = MatchResult(name="Spoof", score=0.0, matched=False)

            results.append(
                FaceResult(
                    bbox=bbox,
                    detector_score=det_score,
                    liveness=liveness_res,
                    match=match_res,
                )
            )

        return results

    @staticmethod
    def draw_results(
        frame: np.ndarray, results: List[FaceResult]
    ) -> np.ndarray:
        """Draw bounding boxes and labels onto a copy of the BGR frame."""
        annotated = frame.copy()

        for res in results:
            x1, y1, x2, y2 = res.bbox
            if not res.liveness.is_live:
                color = (0, 0, 255)  # Red for spoof
                label = "SPOOF"
            elif res.match.matched:
                color = (0, 200, 0)  # Green for verified live student
                label = res.match.name
            else:
                color = (0, 200, 255)  # Yellow for live but unknown person
                label = "Unknown"

            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
            text_y = max(20, y1 - 10)
            cv2.putText(
                annotated,
                label,
                (x1, text_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                color,
                2,
                cv2.LINE_AA,
            )

        return annotated
