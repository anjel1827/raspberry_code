from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np
import onnxruntime as ort


@dataclass
class LivenessResult:
    """Result of MiniFASNet anti-spoofing check."""

    is_live: bool
    score: float
    label: str


class LivenessDetector:
    """
    Face anti-spoofing detector using an ensemble of MiniFASNetV2 (scale 2.7)
    and MiniFASNetV1SE (scale 4.0) ONNX models with OpenCV preprocessing.
    """

    DEFAULT_MODELS: Tuple[Tuple[str, float], ...] = (
        ("MiniFASNetV2.onnx", 2.7),
        ("MiniFASNetV1SE.onnx", 4.0),
    )

    def __init__(
        self,
        models_dir: str = "recognition/models",
        threshold: float = 0.65,
        input_size: Tuple[int, int] = (80, 80),
        providers: Optional[Sequence[str]] = None,
    ):
        self.models_dir = Path(models_dir)
        self.threshold = threshold
        self.input_size = input_size  # (width, height)
        self.providers = list(providers) if providers else ["CPUExecutionProvider"]
        self._sessions: List[Tuple[ort.InferenceSession, str, float]] = []

    def load_models(self) -> None:
        """Load MiniFASNet ONNX sessions."""
        self._sessions = []
        for filename, scale in self.DEFAULT_MODELS:
            model_path = self.models_dir / filename
            if not model_path.exists():
                raise FileNotFoundError(
                    f"MiniFASNet ONNX model not found: {model_path}"
                )
            session = ort.InferenceSession(
                str(model_path), providers=self.providers
            )
            input_name = session.get_inputs()[0].name
            self._sessions.append((session, input_name, scale))
        print(
            f"[LivenessDetector] Loaded {len(self._sessions)} MiniFASNet ONNX models."
        )

    @staticmethod
    def _softmax(logits: np.ndarray) -> np.ndarray:
        shifted = logits - np.max(logits)
        exp = np.exp(shifted)
        return exp / np.sum(exp)

    def _crop_face(
        self, frame: np.ndarray, bbox: Sequence[int], scale: float
    ) -> Optional[np.ndarray]:
        """
        Crop a scaled context patch around the face bounding box [x1, y1, x2, y2]
        and resize to (80, 80) BGR float32 NCHW tensor.
        """
        if frame is None or frame.size == 0:
            return None

        src_h, src_w = frame.shape[:2]
        x1, y1, x2, y2 = [float(v) for v in bbox]
        box_w = x2 - x1
        box_h = y2 - y1
        if box_w <= 1 or box_h <= 1:
            return None

        effective_scale = min(
            (src_h - 1) / box_h,
            min((src_w - 1) / box_w, scale),
        )
        new_w = box_w * effective_scale
        new_h = box_h * effective_scale

        center_x = x1 + box_w / 2.0
        center_y = y1 + box_h / 2.0

        left = max(0, int(center_x - new_w / 2.0))
        top = max(0, int(center_y - new_h / 2.0))
        right = min(src_w - 1, int(center_x + new_w / 2.0))
        bottom = min(src_h - 1, int(center_y + new_h / 2.0))

        if right <= left or bottom <= top:
            return None

        crop = frame[top : bottom + 1, left : right + 1]
        resized = cv2.resize(crop, self.input_size)
        # MiniFASNet expects BGR float32 in [0, 255] with shape (1, 3, H, W)
        tensor = resized.transpose(2, 0, 1)[np.newaxis, ...].astype(np.float32)
        return tensor

    def predict(
        self,
        frame: np.ndarray,
        bbox: Sequence[int],
        threshold: Optional[float] = None,
    ) -> LivenessResult:
        """
        Run MiniFASNet ensemble on the face region and return LivenessResult.
        Class index 1 corresponds to a real (live) face; indices 0 and 2 are spoof.
        """
        if not self._sessions:
            raise RuntimeError("Call load_models() before predict().")

        thresh = self.threshold if threshold is None else threshold
        probs_sum = np.zeros(3, dtype=np.float32)
        valid_models = 0

        for session, input_name, scale in self._sessions:
            tensor = self._crop_face(frame, bbox, scale)
            if tensor is None:
                continue
            logits = session.run(None, {input_name: tensor})[0][0]
            probs_sum += self._softmax(logits)
            valid_models += 1

        if valid_models == 0:
            return LivenessResult(is_live=False, score=0.0, label="Spoof")

        avg_probs = probs_sum / float(valid_models)
        real_score = float(avg_probs[1])
        is_live = real_score >= thresh
        return LivenessResult(
            is_live=is_live,
            score=real_score,
            label="Real" if is_live else "Spoof",
        )
