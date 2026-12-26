import argparse
import sys
from pathlib import Path

import cv2

# Ensure workspace root is on sys.path when running directly
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from camera.webcam import Webcam
from device_client import DeviceClient
from recognition.pipeline import RecognitionPipeline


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
        "--camera",
        type=int,
        default=0,
        help="Webcam device index (default: 0).",
    )
    args = parser.parse_args()

    device = DeviceClient.from_env()
    pipeline = RecognitionPipeline()
    pipeline.initialize()
    device.start(pipeline)
    try:
        run_live_webcam(pipeline, camera_id=args.camera)
    finally:
        device.stop()


if __name__ == "__main__":
    main()
