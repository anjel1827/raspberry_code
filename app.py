import argparse
import base64
import csv
import importlib.util
import os
import threading
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from flask import Flask, jsonify, render_template, request

from attendance_client import send_attendance
from device_client import DeviceClient
from recognition.pipeline import RecognitionPipeline

app = Flask(__name__)

# Configuration
CSV_FILE = "attendance.csv"
ATTENDANCE_COOLDOWN = 30
last_seen = {}
_inference_lock = threading.Lock()

print("[*] Loading Face Recognition & Liveness Pipeline...")
pipeline = RecognitionPipeline(
    known_faces_dir="known_faces",
    models_dir="recognition/models",
    cache_path="recognition/embeddings_cache.npz",
    recognition_threshold=0.45,
    liveness_threshold=0.65,
)
device = DeviceClient.from_env()
pipeline.initialize(remote=device is not None)
if device is not None:
    device.start(pipeline)
print("[+] Pipeline loaded.")

if not os.path.exists(CSV_FILE):
    with open(CSV_FILE, "w", newline="") as f:
        csv.writer(f).writerow(
            ["name", "timestamp", "score", "confidence", "liveness_score"]
        )


def log_attendance(name: str, score: float, confidence: float, liveness_score: float) -> None:
    timestamp = datetime.now().isoformat(timespec="seconds")
    conf_str = f"{confidence:.1f}%"
    with open(CSV_FILE, "a", newline="") as f:
        csv.writer(f).writerow(
            [
                name,
                timestamp,
                f"{score:.3f}",
                conf_str,
                f"{liveness_score:.3f}",
            ]
        )
    print(f"[+] LOGGED: {name}")
    if device is None:
        send_attendance(name, detected_at=timestamp)


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/recognize", methods=["POST"])
def api_recognize():
    """Receives a base64 image from the browser, runs liveness + recognition, returns result."""
    try:
        data = request.get_json(silent=True)
        if not data or "image" not in data:
            return jsonify({"error": "No image provided"}), 400

        # Decode base64 image
        raw_image = data["image"]
        img_data = raw_image.split(",", 1)[1] if "," in raw_image else raw_image
        img_bytes = base64.b64decode(img_data)
        np_arr = np.frombuffer(img_bytes, np.uint8)
        frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
        if frame is None:
            return jsonify({"error": "Invalid image data"}), 400

        # Run AI (InsightFace detection/recognition + MiniFASNet liveness)
        with _inference_lock:
            results = pipeline.process_frame(frame)

        response_faces = []
        now = datetime.now().timestamp()

        for res in results:
            is_live = bool(res.liveness.is_live)
            liveness_score = float(res.liveness.score)
            name = res.match.name if is_live else "Spoof"
            score = float(res.match.score)
            confidence = float(res.match.confidence) * 100.0
            bbox = list(res.bbox)

            response_faces.append(
                {
                    "name": name,
                    "student_id": res.match.student_id,
                    "score": score,
                    "confidence": confidence,
                    "is_live": is_live,
                    "liveness_label": res.liveness.label,
                    "liveness_score": liveness_score,
                    "bbox": bbox,
                }
            )

            if is_live and res.match.matched and name != "Unknown":
                if device is not None:
                    device.queue_match(res)
                if now - last_seen.get(name, 0) > ATTENDANCE_COOLDOWN:
                    last_seen[name] = now
                    log_attendance(name, score, confidence, liveness_score)

        return jsonify({"faces": response_faces})

    except Exception as e:
        print(f"[!] Error processing frame: {e}")
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Attendance Recognition Flask Server")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=5000)
    parser.add_argument(
        "--https",
        action="store_true",
        help="Enable HTTPS (requires cryptography or certs/cert.pem + certs/key.pem).",
    )
    args = parser.parse_args()

    ssl_ctx = None
    if args.https:
        cert_file = Path("certs/cert.pem")
        key_file = Path("certs/key.pem")
        if cert_file.exists() and key_file.exists():
            ssl_ctx = (str(cert_file), str(key_file))
        elif importlib.util.find_spec("cryptography") is not None:
            ssl_ctx = "adhoc"
        else:
            print("[!] --https requested but 'cryptography' is not installed; falling back to HTTP.")

    app.run(host=args.host, port=args.port, threaded=True, ssl_context=ssl_ctx)
