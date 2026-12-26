import os
import threading
from datetime import datetime
from pathlib import Path
from typing import Optional

import requests


def load_env_file(env_path: str = ".env") -> None:
    """Load key=value pairs from .env into os.environ (uses python-dotenv if available)."""
    path = Path(env_path)
    if not path.exists():
        return

    try:
        from dotenv import load_dotenv

        load_dotenv(dotenv_path=path, override=False)
        return
    except ImportError:
        pass

    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


load_env_file()


def get_attendance_api_url() -> str:
    """Return the configured attendance endpoint URL from .env / environment."""
    load_env_file()
    return os.getenv("ATTENDANCE_API_URL", "").strip()


def _post_attendance(url: str, payload: dict, timeout: float) -> None:
    try:
        resp = requests.post(url, json=payload, timeout=timeout)
        if resp.ok:
            print(f"[API] Sent attendance -> {url} ({resp.status_code}): {payload}")
        else:
            print(f"[API] Failed ({resp.status_code}) -> {url}: {resp.text}")
    except requests.RequestException as exc:
        print(f"[API] Request error sending to {url}: {exc}")


def send_attendance(
    student_name: str,
    detected_at: Optional[str] = None,
    async_send: bool = True,
) -> bool:
    """
    Send a detected student's name and timestamp to ATTENDANCE_API_URL from .env.
    """
    url = get_attendance_api_url()
    if not url:
        return False

    timestamp = detected_at or datetime.now().isoformat(timespec="seconds")
    payload = {
        "student_name": student_name,
        "detected_at": timestamp,
    }
    timeout = float(os.getenv("ATTENDANCE_API_TIMEOUT", "5"))

    if async_send:
        threading.Thread(
            target=_post_attendance,
            args=(url, payload, timeout),
            daemon=True,
        ).start()
    else:
        _post_attendance(url, payload, timeout)

    return True
