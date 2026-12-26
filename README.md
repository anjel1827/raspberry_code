# Face Recognition & Anti-Spoofing Attendance System

A cross-platform (Windows & Raspberry Pi) student attendance system built with **InsightFace (`buffalo_sc` / ArcFace)** for face detection and 512-D embedding recognition, **MiniFASNet (`MiniFASNetV2` + `MiniFASNetV1SE` ONNX)** for anti-spoofing liveness detection, **OpenCV**, a **Tkinter** split-screen GUI, a **Flask** browser-camera server, and a **FastAPI** attendance backend configurable via `.env`.

---

## System Workflow

1. **Video Capture** (`camera/webcam.py`): Captures frames from a USB/built-in webcam using `CAP_DSHOW`/`CAP_MSMF` on Windows and `CAP_V4L2` on Raspberry Pi/Linux.
2. **Face Detection & Embedding** (`recognition/Face_engine.py`): InsightFace `buffalo_sc` detects faces and extracts L2-normalized 512-dimensional ArcFace embeddings.
3. **Liveness Detection** (`recognition/liveness.py`): Runs an ONNX Runtime ensemble of `MiniFASNetV2.onnx` (scale `2.7`) and `MiniFASNetV1SE.onnx` (scale `4.0`) to reject photos/phone screens (`SPOOF`) and allow real faces (`Real`).
4. **Student Matching** (`recognition/database.py`, `recognition/matcher.py`): Scans `known_faces/<student_name>/`, caches embeddings in `recognition/embeddings_cache.npz`, and matches live faces via cosine similarity.
5. **Display & Attendance Logging**:
   - **Tkinter GUI** (`gui/app.py`): 60/40 split view with live video (green bounding box showing only the student's name) on the left, Welcome/status panel on the right, and mouse/touch **Minimize (`—`)**, **Maximize/Restore (`□`)**, and **Close (`✕`)** buttons in the header.
   - **Flask Web App** (`app.py`, `templates/index.html`): Streams frames from any device's browser camera (PC, phone, or another laptop) to `/api/recognize`.
   - **FastAPI Backend & `.env` Client** (`api_server.py`, `attendance_client.py`): Sends `POST` requests with `{"student_name", "detected_at"}` to the URL configured in `.env`, recording once per student per day in `attendance_api_records.csv` (and locally in `attendance.csv`).

---

## Project Structure

```text
AttendanceSystemFinal_1/
├── main.py                     # Unified CLI launcher (gui, web, api, eval, camera)
├── app.py                      # Flask web server for phone/laptop browser cameras
├── api_server.py               # FastAPI backend receiving detected student attendance
├── attendance_client.py        # Reads .env and POSTs detected student + timestamp
├── run_gui.py                  # Direct Tkinter GUI launcher
├── requirements.txt            # Python dependencies
├── .env / .env.example         # Configurable ATTENDANCE_API_URL and cooldown settings
├── RASPBERRY_PI_SETUP.md       # Raspberry Pi deployment & mplayer webcam guide
├── camera/
│   └── webcam.py               # Cross-platform OpenCV Webcam wrapper
├── gui/
│   ├── app.py                  # Tkinter split-screen AttendanceApp
│   └── components.py           # Header bar with Minimize, Maximize, Close buttons
├── recognition/
│   ├── Face_engine.py          # InsightFace detector & 512-D ArcFace extractor
│   ├── database.py             # known_faces scanner & NPZ embedding cache
│   ├── matcher.py              # Cosine-similarity FaceMatcher
│   ├── liveness.py             # MiniFASNetV2 + MiniFASNetV1SE ONNX ensemble
│   ├── pipeline.py             # End-to-end RecognitionPipeline & frame annotation
│   ├── eval.py                 # Leave-one-out accuracy & liveness evaluation
│   └── models/                 # MiniFASNetV2.onnx & MiniFASNetV1SE.onnx
├── templates/
│   └── index.html              # Browser camera UI for Flask web mode
├── test/
│   ├── test_recognition.py     # Recognition + liveness evaluation & live test
│   └── test_webcam.py          # Standalone OpenCV VideoCapture preview
└── known_faces/                # Subfolders per student containing reference photos
```

---

## Setup & Installation (Windows)

```powershell
# 1. Create and activate virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install dependencies
pip install -r requirements.txt
```

For Raspberry Pi installation, `mplayer tv://` webcam verification, and deployment steps, see [RASPBERRY_PI_SETUP.md](RASPBERRY_PI_SETUP.md).

---

## Configuration (`.env`)

For a paired Live Trace device, create a camera in the web application's Devices
tab for its class and copy the generated token into the Raspberry Pi's `.env`:

```env
LIVETRACE_BACKEND_URL=http://192.168.1.100:8070
LIVETRACE_DEVICE_TOKEN=<camera-pairing-token>
DEVICE_SYNC_INTERVAL=10
DEVICE_STATE_PATH=device_state.sqlite3
```

Use the actual backend address (HTTPS for remote deployments). Run `python main.py --mode gui` on the Pi.
The device downloads its class's 512-dimensional `buffalo_sc` gallery and the
current lesson, acknowledges the version, performs matching and liveness locally,
and sends one attendance event per student and lesson. No camera frames are sent
to the backend in paired mode. The SQLite state stores the last gallery, lesson,
and pending events across restarts; events retry when connectivity returns.
On successful sync, removed students disappear from the gallery. Use a separate
state path when pairing to a different device. No attendance is sent without a
known lesson. The backend validates late submissions against the lesson window.

For standalone mode, leave both `LIVETRACE_BACKEND_URL` and `LIVETRACE_DEVICE_TOKEN` empty.

Copy `.env.example` to `.env` and set your backend endpoint without modifying any code:

```env
ATTENDANCE_API_URL=http://127.0.0.1:8000/api/attendance
ATTENDANCE_API_TIMEOUT=5
ATTENDANCE_COOLDOWN=30
```

When a live registered student is recognized, `attendance_client.py` sends:

```json
{
  "student_name": "Angelina",
  "detected_at": "2026-12-26T07:37:50"
}
```

---

## Usage (`main.py`)

| Mode | Command | Description |
| :--- | :--- | :--- |
| **Tkinter GUI** (default) | `python main.py --mode gui` | Split-screen desktop/kiosk app with Minimize/Maximize/Close buttons |
| **FastAPI Backend** | `python main.py --mode api` | Starts FastAPI server on port `8000` (`POST /api/attendance`, `GET /api/attendance`, `GET /api/health`) |
| **Flask Web Camera** | `python main.py --mode web` | Starts Flask server on port `5000` (add `--https` for phone browser camera over LAN) |
| **Accuracy Evaluation** | `python main.py --mode eval` | Runs leave-one-out recognition test on `known_faces/` and MiniFASNet liveness check |
| **OpenCV Camera Test** | `python main.py --mode camera` | Opens plain OpenCV `VideoCapture` window |

### Typical Two-Terminal Run (FastAPI + GUI)

```powershell
# Terminal 1: Start FastAPI attendance receiver
.\.venv\Scripts\python.exe main.py --mode api

# Terminal 2: Start Tkinter recognition GUI
.\.venv\Scripts\python.exe main.py --mode gui
```
