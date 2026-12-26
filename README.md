# Face Recognition & Anti-Spoofing Attendance System

A paired Live Trace camera device for Windows and Raspberry Pi with InsightFace face embeddings, MiniFASNet liveness detection, OpenCV, a Tkinter GUI, and a Flask browser-camera server. The central Live Trace backend manages enrollment, synchronized galleries and attendance.

---

## System Workflow

1. **Video Capture** (`camera/webcam.py`): Captures frames from a USB/built-in webcam using `CAP_DSHOW`/`CAP_MSMF` on Windows and `CAP_V4L2` on Raspberry Pi/Linux.
2. **Face Detection & Embedding** (`recognition/Face_engine.py`): InsightFace `buffalo_sc` detects faces and extracts L2-normalized 512-dimensional ArcFace embeddings.
3. **Liveness Detection** (`recognition/liveness.py`): Runs an ONNX Runtime ensemble of `MiniFASNetV2.onnx` (scale `2.7`) and `MiniFASNetV1SE.onnx` (scale `4.0`) to reject photos/phone screens (`SPOOF`) and allow real faces (`Real`).
4. **Student Matching** (`device_client.py`, `recognition/matcher.py`): Synchronizes the assigned class gallery from the backend, stores it in SQLite, and matches live faces locally via cosine similarity.
5. **Display & Attendance Logging**:
   - **Tkinter GUI** (`gui/app.py`): 60/40 split view with live video (green bounding box showing only the student's name) on the left, Welcome/status panel on the right, and mouse/touch **Minimize (`—`)**, **Maximize/Restore (`□`)**, and **Close (`✕`)** buttons in the header.
   - **Flask Web App** (`app.py`, `templates/index.html`): Streams frames from any device's browser camera (PC, phone, or another laptop) to `/api/recognize`.
   - **Device Client** (`device_client.py`): Queues attendance events by student ID and lesson ID, and sends them to the central backend.

---

## Project Structure

```text
AttendanceSystemFinal_1/
├── main.py                     # Launcher (gui, web, camera preview)
├── app.py                      # Flask web server for phone/laptop browser cameras
├── device_client.py            # Backend pairing, gallery synchronization and event delivery
├── attendance_client.py        # Reads .env configuration
├── run_gui.py                  # Direct Tkinter GUI launcher
├── requirements.txt            # Python dependencies
├── .env / .env.example         # Required backend URL and device token
├── RASPBERRY_PI_SETUP.md       # Raspberry Pi deployment & mplayer webcam guide
├── camera/
│   └── webcam.py               # Cross-platform OpenCV Webcam wrapper
├── gui/
│   ├── app.py                  # Tkinter split-screen AttendanceApp
│   └── components.py           # Header bar with Minimize, Maximize, Close buttons
├── recognition/
│   ├── Face_engine.py          # InsightFace detector & 512-D ArcFace extractor
│   ├── matcher.py              # Cosine-similarity FaceMatcher
│   ├── liveness.py             # MiniFASNetV2 + MiniFASNetV1SE ONNX ensemble
│   ├── pipeline.py             # End-to-end RecognitionPipeline & frame annotation
│   └── models/                 # MiniFASNetV2.onnx & MiniFASNetV1SE.onnx
├── templates/
│   └── index.html              # Browser camera UI for Flask web mode
├── test/
│   ├── test_recognition.py     # Paired recognition + liveness live test
│   └── test_webcam.py          # OpenCV VideoCapture preview
└── device_state.sqlite3        # Generated local synchronized gallery and event queue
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

Both pairing values are required. Existing `known_faces` images and old NPZ files are ignored by recognition. If the device has previously synchronized, it can continue matching against its saved gallery while offline; a device with no synced gallery cannot identify registered students.

---

## Usage (`main.py`)

| Mode | Command | Description |
| :--- | :--- | :--- |
| **Tkinter GUI** (default) | `python main.py --mode gui` | Split-screen desktop/kiosk app with Minimize/Maximize/Close buttons |
| **Flask Web Camera** | `python main.py --mode web` | Starts Flask server on port `5000` (add `--https` for phone browser camera over LAN) |
| **OpenCV Camera Test** | `python main.py --mode camera` | Opens plain OpenCV `VideoCapture` window |

### Run the paired GUI

```powershell
.\.venv\Scripts\python.exe main.py --mode gui
```
