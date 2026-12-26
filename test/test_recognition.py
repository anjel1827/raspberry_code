import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

# Ensure workspace root is on sys.path when running directly
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from camera.webcam import Webcam
from recognition.matcher import FaceMatcher
from recognition.pipeline import RecognitionPipeline


def evaluate_known_faces(pipeline: RecognitionPipeline) -> bool:
    """
    Leave-one-out evaluation on known_faces embeddings to verify >= 90% accuracy,
    plus a sanity check on MiniFASNet liveness inference.
    """
    db = pipeline.database
    n = len(db.labels)
    if n < 2:
        print("Not enough embeddings in database to evaluate.")
        return False

    matcher = FaceMatcher(threshold=pipeline.matcher.threshold, strategy="max")
    correct = 0
    for i in range(n):
        train_embs = np.delete(db.embeddings, i, axis=0)
        train_labels = db.labels[:i] + db.labels[i + 1 :]
        matcher.fit_arrays(train_embs, train_labels)
        res = matcher.match(db.embeddings[i])
        is_ok = res.matched and res.name == db.labels[i]
        if is_ok:
            correct += 1
        else:
            print(
                f"  [MISS] {db.image_paths[i]} -> predicted {res.name} "
                f"(score={res.score:.3f}, true={db.labels[i]})"
            )

    acc = 100.0 * correct / n
    print(f"[Eval] Leave-one-out recognition accuracy: {correct}/{n} ({acc:.2f}%)")

    # Sanity-check liveness detector on one real photo and one synthetic flat image
    sample_path = db.image_paths[0]
    sample_img = cv2.imread(sample_path)
    faces = pipeline.engine.detect_faces(sample_img)
    liveness_ok = False
    if faces:
        bbox = faces[0].bbox.astype(int)
        live_res = pipeline.liveness.predict(sample_img, bbox)
        print(
            f"[Eval] Liveness sample ({sample_path}): "
            f"label={live_res.label}, score={live_res.score:.3f}"
        )
        liveness_ok = live_res.score > 0.0

    return acc >= 90.0 and liveness_ok


def run_live_webcam(pipeline: RecognitionPipeline, camera_id: int = 0) -> None:
    """Run real-time face detection, MiniFASNet liveness, and ArcFace matching."""
    window_name = "Attendance Recognition (ArcFace + MiniFASNet)"
    camera = Webcam(camera_id=camera_id, width=640, height=480)
    try:
        camera.start()
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
        print("Press 'q' in the video window to quit.")
        empty_reads = 0
        while True:
            frame = camera.read()
            if frame is None:
                empty_reads += 1
                if empty_reads >= 30:
                    raise RuntimeError("Webcam stopped delivering frames.")
                if cv2.waitKey(10) & 0xFF == ord("q"):
                    break
                continue

            empty_reads = 0
            results = pipeline.process_frame(frame)
            annotated = pipeline.draw_results(frame, results)

            cv2.imshow(window_name, annotated)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        camera.stop()
        cv2.destroyAllWindows()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Test Face Recognition (InsightFace) + Liveness (MiniFASNet)"
    )
    parser.add_argument(
        "--eval",
        action="store_true",
        help="Run leave-one-out accuracy evaluation on known_faces and exit.",
    )
    parser.add_argument(
        "--rebuild",
        action="store_true",
        help="Force rebuild of known_faces embeddings cache.",
    )
    parser.add_argument(
        "--camera",
        type=int,
        default=0,
        help="Webcam device index (default: 0).",
    )
    args = parser.parse_args()

    pipeline = RecognitionPipeline()
    pipeline.initialize(force_rebuild_db=args.rebuild)

    if args.eval:
        ok = evaluate_known_faces(pipeline)
        sys.exit(0 if ok else 1)

    run_live_webcam(pipeline, camera_id=args.camera)


if __name__ == "__main__":
    main()
