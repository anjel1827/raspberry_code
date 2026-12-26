import csv
import os
import threading
from datetime import datetime
from typing import List, Optional

from fastapi import FastAPI, Query
from pydantic import BaseModel, Field

app = FastAPI(title="Attendance System API", version="1.0.0")

RECORDS_CSV = os.getenv("ATTENDANCE_RECORDS_CSV", "attendance_api_records.csv")
_csv_lock = threading.Lock()


class AttendanceRequest(BaseModel):
    student_name: str = Field(..., min_length=1, description="Detected student name")
    detected_at: datetime = Field(
        default_factory=datetime.now,
        description="ISO timestamp when the student was detected",
    )


def _ensure_csv() -> None:
    if not os.path.exists(RECORDS_CSV):
        with open(RECORDS_CSV, "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(["student_name", "date", "detected_at"])


def _read_records() -> List[dict]:
    _ensure_csv()
    with open(RECORDS_CSV, "r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


@app.get("/api/health")
def health():
    return {"status": "ok"}


@app.post("/api/attendance")
def record_attendance(payload: AttendanceRequest):
    """
    Record attendance for a detected student if they do not already have
    an entry for the same calendar date.
    """
    student = payload.student_name.strip()
    date_str = payload.detected_at.date().isoformat()
    timestamp_str = payload.detected_at.isoformat(timespec="seconds")

    with _csv_lock:
        existing = _read_records()
        already_present = any(
            row["student_name"] == student and row["date"] == date_str
            for row in existing
        )
        if already_present:
            return {
                "status": "already_recorded",
                "student_name": student,
                "date": date_str,
            }

        with open(RECORDS_CSV, "a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow([student, date_str, timestamp_str])

    return {
        "status": "recorded",
        "student_name": student,
        "date": date_str,
        "detected_at": timestamp_str,
    }


@app.get("/api/attendance")
def list_attendance(date: Optional[str] = Query(default=None, description="YYYY-MM-DD")):
    with _csv_lock:
        rows = _read_records()
    if date:
        rows = [r for r in rows if r["date"] == date]
    return {"count": len(rows), "records": rows}
