import csv
import os
import threading
import time
import tkinter as tk
from datetime import datetime
from typing import List, Optional

import cv2
from PIL import Image, ImageTk

from attendance_client import send_attendance
from device_client import DeviceClient
from camera.webcam import Webcam
from gui.components import build_header_bar
from recognition.pipeline import FaceResult, RecognitionPipeline


class AttendanceApp:
    """
    Tkinter split-screen GUI for Face Recognition + MiniFASNet Liveness:
    - Top header bar with Minimize (—), Maximize/Restore (□), and Close (✕) buttons
    - Left (60%): Live webcam feed with bounding boxes
    - Right (40%): Welcome panel with student name, liveness/match status, and attendance log
    """

    CSV_FILE = "attendance.csv"
    ATTENDANCE_COOLDOWN = 30.0

    def __init__(self, root: tk.Tk, camera_id: int = 0):
        self.root = root
        self.camera_id = camera_id
        self.camera: Optional[Webcam] = None
        self.photo: Optional[ImageTk.PhotoImage] = None
        self.is_maximized = False
        self._normal_geometry = "1050x650"

        # AI pipeline
        self.pipeline: Optional[RecognitionPipeline] = None
        self.pipeline_ready = False
        self.device = None

        # Threading & shared frame/results
        self.lock = threading.Lock()
        self.latest_frame = None
        self.latest_results: List[FaceResult] = []
        self.running = True

        # Welcome panel & attendance cooldown state
        self.last_seen_time = 0.0
        self.last_logged = {}

        self._ensure_csv()
        self._configure_window()
        self.build_interface()

        self.root.protocol("WM_DELETE_WINDOW", self.on_close)

        # Load AI models in background so the GUI window appears immediately
        threading.Thread(target=self._init_ai_worker, daemon=True).start()
        self.start_camera()

    def _ensure_csv(self) -> None:
        if not os.path.exists(self.CSV_FILE):
            with open(self.CSV_FILE, "w", newline="") as f:
                csv.writer(f).writerow(
                    ["name", "timestamp", "score", "confidence", "liveness_score"]
                )

    def _log_attendance(
        self, name: str, score: float, confidence: float, liveness_score: float
    ) -> None:
        now = time.time()
        if now - self.last_logged.get(name, 0.0) <= self.ATTENDANCE_COOLDOWN:
            return
        self.last_logged[name] = now

        timestamp = datetime.now().isoformat(timespec="seconds")
        confidence = score * 100.0
        conf_str = f"{confidence:.1f}%"
        with open(self.CSV_FILE, "a", newline="") as f:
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
        if self.device is None:
            send_attendance(name, detected_at=timestamp)

    def _configure_window(self) -> None:
        self.root.title("Face Recognition Attendance")
        self.root.geometry(self._normal_geometry)
        self.root.minsize(800, 520)
        self.root.configure(bg="#101820")

    def minimize_window(self) -> None:
        self.root.iconify()

    def toggle_maximize(self) -> None:
        self.is_maximized = not self.is_maximized
        try:
            self.root.state("zoomed" if self.is_maximized else "normal")
        except tk.TclError:
            try:
                self.root.attributes("-zoomed", self.is_maximized)
            except tk.TclError:
                self.root.attributes("-fullscreen", self.is_maximized)
        self.max_btn.config(text="❐" if self.is_maximized else "□")

    def build_interface(self) -> None:
        _, self.max_btn = build_header_bar(
            self.root,
            title="FACE RECOGNITION ATTENDANCE",
            on_minimize=self.minimize_window,
            on_toggle_maximize=self.toggle_maximize,
            on_close=self.on_close,
        )

        # Main 60/40 split content
        self.content = tk.Frame(self.root, bg="#101820")
        self.content.pack(fill="both", expand=True, padx=10, pady=10)

        self.content.grid_columnconfigure(0, weight=3)
        self.content.grid_columnconfigure(1, weight=2)
        self.content.grid_rowconfigure(0, weight=1)

        # Left: Camera panel
        self.camera_frame = tk.Frame(self.content, bg="#1E293B")
        self.camera_frame.grid(row=0, column=0, sticky="nsew", padx=5)

        self.camera_view = tk.Label(
            self.camera_frame,
            text="Waiting for camera...",
            bg="#1E293B",
            fg="white",
            font=("Arial", 18),
        )
        self.camera_view.pack(fill="both", expand=True)

        # Right: Welcome & status panel
        self.welcome_frame = tk.Frame(self.content, bg="#F1F5F9")
        self.welcome_frame.grid(row=0, column=1, sticky="nsew", padx=5)

        tk.Label(
            self.welcome_frame,
            text="Welcome!",
            font=("Arial", 26, "bold"),
            bg="#F1F5F9",
            fg="#0F172A",
        ).pack(pady=(70, 20))

        self.name_label = tk.Label(
            self.welcome_frame,
            text="Waiting for recognition...",
            font=("Arial", 17),
            bg="#F1F5F9",
            fg="#334155",
            wraplength=300,
        )
        self.name_label.pack(pady=15)

        self.status_label = tk.Label(
            self.welcome_frame,
            text="LOADING AI MODELS...",
            font=("Arial", 14, "bold"),
            bg="#F1F5F9",
            fg="#F59E0B",
        )
        self.status_label.pack(pady=20)

        self.liveness_label = tk.Label(
            self.welcome_frame,
            text="",
            font=("Arial", 12),
            bg="#F1F5F9",
            fg="#475569",
        )
        self.liveness_label.pack(pady=5)

    def _init_ai_worker(self) -> None:
        try:
            pipeline = RecognitionPipeline(
                known_faces_dir="known_faces",
                models_dir="recognition/models",
                cache_path="recognition/embeddings_cache.npz",
                recognition_threshold=0.45,
                liveness_threshold=0.65,
            )
            self.device = DeviceClient.from_env()
            pipeline.initialize(remote=self.device is not None)
            if self.device is not None:
                self.device.start(pipeline)
            self.pipeline = pipeline
            self.pipeline_ready = True
            if self.running:
                self.root.after(
                    0,
                    lambda: self.status_label.config(
                        text="SYSTEM READY", fg="#16A34A"
                    ),
                )
        except Exception as error:
            print(f"[Error] Failed to initialize AI models: {error}")
            if self.running:
                self.root.after(
                    0,
                    lambda err=error: self.status_label.config(
                        text=f"AI MODEL ERROR:\n{err}", fg="#EF4444"
                    ),
                )

    def start_camera(self) -> None:
        try:
            self.camera = Webcam(camera_id=self.camera_id, width=640, height=480)
            self.camera.start()

            threading.Thread(target=self._recognition_loop, daemon=True).start()
            self.update_camera()
        except Exception as error:
            self.camera_view.config(text=f"Camera error:\n{error}")
            self.status_label.config(text="CAMERA ERROR", fg="#EF4444")

    def _recognition_loop(self) -> None:
        while self.running:
            if not self.pipeline_ready or self.pipeline is None:
                time.sleep(0.05)
                continue

            with self.lock:
                frame = (
                    None if self.latest_frame is None else self.latest_frame.copy()
                )

            if frame is None:
                time.sleep(0.02)
                continue

            try:
                results = self.pipeline.process_frame(frame)
                if self.device is not None:
                    for result in results:
                        self.device.queue_match(result)
                with self.lock:
                    self.latest_results = results
            except Exception as exc:
                print(f"[Worker Error] Face processing exception: {exc}")

            time.sleep(0.03)

    def update_camera(self) -> None:
        if not self.running or self.camera is None:
            return

        frame = self.camera.read()
        if frame is not None:
            with self.lock:
                self.latest_frame = frame
                current_results = list(self.latest_results)

            if self.pipeline is not None and current_results:
                display_frame = self.pipeline.draw_results(frame, current_results)
            else:
                display_frame = frame

            self._update_panel_status(current_results)

            rgb_frame = cv2.cvtColor(display_frame, cv2.COLOR_BGR2RGB)
            panel_w = max(1, self.camera_frame.winfo_width() - 20)
            panel_h = max(1, self.camera_frame.winfo_height() - 20)

            image = Image.fromarray(rgb_frame)
            image.thumbnail((panel_w, panel_h), Image.Resampling.LANCZOS)

            self.photo = ImageTk.PhotoImage(image)
            self.camera_view.config(image=self.photo, text="")

        self.root.after(30, self.update_camera)

    def _update_panel_status(self, results: List[FaceResult]) -> None:
        if not self.pipeline_ready:
            return

        now = time.time()
        if results:
            self.last_seen_time = now

            live_matched = [
                r for r in results if r.liveness.is_live and r.match.matched
            ]
            spoofs = [r for r in results if not r.liveness.is_live]

            if live_matched:
                best = max(live_matched, key=lambda r: r.match.score)
                confidence = best.match.confidence * 100.0
                self._log_attendance(
                    best.match.name, best.match.score, confidence, best.liveness.score
                )
                self.name_label.config(
                    text=best.match.name,
                    fg="#0F172A",
                    font=("Arial", 22, "bold"),
                )
                self.status_label.config(
                    text="RECOGNIZED",
                    fg="#16A34A",
                )
                self.liveness_label.config(
                    text="",
                    fg="#16A34A",
                )
            elif spoofs:
                self.name_label.config(
                    text="Spoof Detected",
                    fg="#DC2626",
                    font=("Arial", 20, "bold"),
                )
                self.status_label.config(
                    text="ACCESS DENIED",
                    fg="#DC2626",
                )
                self.liveness_label.config(
                    text="",
                    fg="#DC2626",
                )
            else:
                self.name_label.config(
                    text="Unknown Person",
                    fg="#D97706",
                    font=("Arial", 18, "bold"),
                )
                self.status_label.config(
                    text="NOT REGISTERED",
                    fg="#D97706",
                )
                self.liveness_label.config(
                    text="",
                    fg="#475569",
                )
        else:
            if now - self.last_seen_time > 2.5:
                self.name_label.config(
                    text="Waiting for recognition...",
                    fg="#334155",
                    font=("Arial", 17),
                )
                self.status_label.config(
                    text="SYSTEM READY",
                    fg="#16A34A",
                )
                self.liveness_label.config(text="")

    def on_close(self) -> None:
        self.running = False
        if self.device is not None:
            self.device.stop()
        if self.camera is not None:
            self.camera.stop()
            self.camera = None
        if self.root.winfo_exists():
            self.root.destroy()


def main() -> None:
    root = tk.Tk()
    AttendanceApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
