# Raspberry Pi Setup & Deployment Guide

This guide explains how to upload the Attendance System to a Raspberry Pi (Raspberry Pi OS 64-bit recommended), test the USB webcam with `mplayer`, install dependencies, and run `main.py`.

---

## 1. Upload the Project from Windows to Raspberry Pi

Do **not** copy `.venv/` (Windows binaries will not run on Raspberry Pi). Copy only the project source, `known_faces/`, `recognition/models/`, and `requirements.txt`.

From Windows PowerShell:

```powershell
# Create target folder on Raspberry Pi and copy project files
ssh pi@<RASPBERRY_PI_IP> "mkdir -p ~/AttendanceSystem"

scp -r `
  main.py app.py run_gui.py attendance_client.py device_client.py requirements.txt .env.example `
  camera gui recognition templates test known_faces `
  pi@<RASPBERRY_PI_IP>:~/AttendanceSystem/
```

*(If you use Git instead, clone the repo on the Raspberry Pi and copy `recognition/models/*.onnx` and `known_faces/` if they are not tracked.)*

---

## 2. Test the USB Webcam with `mplayer` on Raspberry Pi

Before running Python, verify that your USB webcam is detected at `/dev/video0` using `mplayer`:

```bash
ls /dev/video*
mplayer tv:// -tv driver=v4l2:device=/dev/video0:width=640:height=480
```

> **Important:** Linux V4L2 allows only **one** application at a time to read `/dev/video0`. Press **`q`** to close `mplayer` before launching `main.py`, otherwise OpenCV will report that the camera is busy.

---

## 3. Install System Packages on Raspberry Pi

```bash
sudo apt update
sudo apt install -y \
  python3-pip python3-venv python3-tk \
  libgl1 libglib2.0-0 libgomp1 \
  build-essential cmake
```

- `python3-tk` is required for the Tkinter GUI (`--mode gui`).
- `libgl1` and `libglib2.0-0` are required by OpenCV.

---

## 4. Create Virtual Environment & Install Python Requirements

```bash
cd ~/AttendanceSystem
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

> **Tip for Raspberry Pi:** If `insightface` fails to compile `cython` extensions on ARM, install `cython` first (`pip install cython numpy`) and then re-run `pip install -r requirements.txt`.

---

## 5. Run the Project (`main.py`)

Make sure the virtual environment is active (`source .venv/bin/activate`):

For the central Live Trace backend, create a camera device in the web portal's
Devices tab, copy `.env.example` to `.env`, and set `LIVETRACE_BACKEND_URL` to the
reachable backend address and `LIVETRACE_DEVICE_TOKEN` to the pairing token.
Open a lesson for the camera's assigned class. The Pi automatically synchronizes
the gallery and lesson, matches locally, and submits queued attendance events.
The local `device_state.sqlite3` file must remain on the Pi across restarts.

- **Launch the Tkinter Split-Screen GUI (Default):**
  ```bash
  python main.py
  # or explicitly:
  python main.py --mode gui --camera 0
  ```
  Use the top-right **—** (Minimize), **□** (Maximize/Restore), and **✕** (Close) buttons with mouse or touchscreen—no keyboard required.

- **Launch the Flask Web Server (for Phone / Remote Browser Camera):**
  ```bash
  python main.py --mode web --host 0.0.0.0 --port 5000 --https
  ```

- **Run Accuracy & Liveness Evaluation on `known_faces/`:**
  ```bash
  python main.py --mode eval
  ```

- **Open Plain OpenCV Camera Preview:**
  ```bash
  python main.py --mode camera --camera 0
  ```
