import cv2
import numpy as np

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
