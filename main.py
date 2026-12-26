import argparse
import sys


def run_gui(camera_id: int) -> None:
    import tkinter as tk
    from gui.app import AttendanceApp

    root = tk.Tk()
    AttendanceApp(root, camera_id=camera_id)
    root.mainloop()


def run_web(host: str, port: int, use_https: bool) -> None:
    import importlib.util
    from pathlib import Path
    import app as flask_app

    ssl_ctx = None
    if use_https:
        cert_file = Path("certs/cert.pem")
        key_file = Path("certs/key.pem")
        if cert_file.exists() and key_file.exists():
            ssl_ctx = (str(cert_file), str(key_file))
        elif importlib.util.find_spec("cryptography") is not None:
            ssl_ctx = "adhoc"
        else:
            print("[!] --https requested but 'cryptography' is not installed; falling back to HTTP.")

    flask_app.app.run(host=host, port=port, threaded=True, ssl_context=ssl_ctx)


def run_api(host: str, port: int) -> None:
    import uvicorn

    uvicorn.run("api_server:app", host=host, port=port, reload=False)


def run_eval(rebuild: bool) -> int:
    from recognition.eval import evaluate_known_faces
    from recognition.pipeline import RecognitionPipeline

    pipeline = RecognitionPipeline()
    pipeline.initialize(force_rebuild_db=rebuild)
    ok = evaluate_known_faces(pipeline)
    return 0 if ok else 1


def run_camera_preview(camera_id: int) -> None:
    import cv2
    from camera.webcam import Webcam

    window_name = "Webcam VideoCapture"
    cam = Webcam(camera_id=camera_id, width=640, height=480)
    try:
        cam.start()
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
        print("Webcam opened. Press 'q' or 'ESC' to quit.")
        while True:
            frame = cam.read()
            if frame is None:
                if cv2.waitKey(10) & 0xFF in (ord("q"), 27):
                    break
                continue
            cv2.imshow(window_name, frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1:
                break
    finally:
        cam.stop()
        cv2.destroyAllWindows()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Attendance System - Unified Launcher (Windows & Raspberry Pi)"
    )
    parser.add_argument(
        "--mode",
        choices=["gui", "web", "api", "eval", "camera"],
        default="gui",
        help="Run mode: gui (Tkinter app, default), web (Flask server), api (FastAPI backend), eval (accuracy test), camera (OpenCV preview).",
    )
    parser.add_argument(
        "--camera",
        type=int,
        default=0,
        help="Webcam device index (default: 0, i.e. /dev/video0 on Raspberry Pi).",
    )
    parser.add_argument("--host", default="0.0.0.0", help="Flask host (web mode).")
    parser.add_argument("--port", type=int, default=5000, help="Flask port (web mode).")
    parser.add_argument(
        "--https",
        action="store_true",
        help="Enable HTTPS in web mode (needed for phone camera over LAN).",
    )
    parser.add_argument(
        "--rebuild",
        action="store_true",
        help="Force rebuild known_faces embeddings cache (eval mode).",
    )
    args = parser.parse_args()

    if args.mode == "gui":
        run_gui(camera_id=args.camera)
    elif args.mode == "web":
        run_web(host=args.host, port=args.port, use_https=args.https)
    elif args.mode == "api":
        run_api(host=args.host, port=args.port if args.port != 5000 else 8000)
    elif args.mode == "eval":
        sys.exit(run_eval(rebuild=args.rebuild))
    elif args.mode == "camera":
        run_camera_preview(camera_id=args.camera)


if __name__ == "__main__":
    main()
