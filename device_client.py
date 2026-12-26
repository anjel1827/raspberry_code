"""Synchronize a paired camera and durably send locally matched attendance."""
import hashlib
import json
import os
import sqlite3
import threading
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import numpy as np
import requests

from attendance_client import load_env_file


class DeviceClient:
    def __init__(self, base_url, token, state_path, interval=10, timeout=5, session=None):
        self.base_url = base_url.rstrip('/')
        self.token = token
        self.interval = interval
        self.timeout = timeout
        self.session = session or requests.Session()
        self.state_path = Path(state_path)
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        self.stop_event = threading.Event()
        self.thread = None
        self.applied_version = None
        identity = hashlib.sha256(f'{self.base_url}\n{token}'.encode()).hexdigest()
        with self.database() as db:
            db.executescript('''
                CREATE TABLE IF NOT EXISTS state (key TEXT PRIMARY KEY, value TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS events (
                    event_id TEXT PRIMARY KEY, lesson_id INTEGER NOT NULL,
                    student_id TEXT NOT NULL, detected_at TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'pending', error TEXT,
                    UNIQUE(lesson_id, student_id)
                );
            ''')
            old = self.get_state(db, 'identity')
            if old is not None and old != identity:
                raise RuntimeError('Device state belongs to a different pairing. Use a new DEVICE_STATE_PATH.')
            self.set_state(db, 'identity', identity)

    @classmethod
    def from_env(cls):
        load_env_file()
        url = os.getenv('LIVETRACE_BACKEND_URL', '').strip()
        token = os.getenv('LIVETRACE_DEVICE_TOKEN', '').strip()
        if not url and not token:
            return None
        if not url or not token:
            raise RuntimeError('Set both LIVETRACE_BACKEND_URL and LIVETRACE_DEVICE_TOKEN.')
        return cls(url, token, os.getenv('DEVICE_STATE_PATH', 'device_state.sqlite3'),
                   float(os.getenv('DEVICE_SYNC_INTERVAL', '10')),
                   float(os.getenv('ATTENDANCE_API_TIMEOUT', '5')))

    @contextmanager
    def database(self):
        db = sqlite3.connect(self.state_path)
        db.row_factory = sqlite3.Row
        try:
            with db:
                yield db
        finally:
            db.close()

    @staticmethod
    def get_state(db, key):
        row = db.execute('SELECT value FROM state WHERE key=?', (key,)).fetchone()
        return json.loads(row['value']) if row else None

    @staticmethod
    def set_state(db, key, value):
        db.execute('INSERT OR REPLACE INTO state VALUES(?,?)', (key, json.dumps(value)))

    def request(self, method, path, **kwargs):
        response = self.session.request(method, self.base_url + '/api/device/' + path,
                                        headers={'Authorization': 'Bearer ' + self.token},
                                        timeout=self.timeout, **kwargs)
        response.raise_for_status()
        return response.json()

    @staticmethod
    def gallery(snapshot):
        if snapshot['model'] != 'buffalo_sc' or snapshot['dimensions'] != 512:
            raise ValueError('Incompatible embedding model or dimensions.')
        vectors, ids, names = [], [], {}
        for student in snapshot['students']:
            student_id = student['student_id']
            names[student_id] = student['name']
            for embedding in student['embeddings']:
                vector = np.asarray(embedding, dtype=np.float32)
                if vector.shape != (512,) or not np.isfinite(vector).all() or not np.linalg.norm(vector):
                    raise ValueError('Invalid face template.')
                vectors.append(vector)
                ids.append(student_id)
        return np.asarray(vectors, dtype=np.float32).reshape(-1, 512), ids, names

    def apply_cached_gallery(self, pipeline):
        with self.database() as db:
            snapshot = self.get_state(db, 'snapshot')
        if snapshot is None:
            pipeline.set_remote_gallery(np.empty((0, 512), dtype=np.float32), [], {})
            self.applied_version = None
        elif snapshot['version'] != self.applied_version:
            pipeline.set_remote_gallery(*self.gallery(snapshot))
            self.applied_version = snapshot['version']

    def sync_embeddings(self, pipeline):
        with self.database() as db:
            snapshot = self.get_state(db, 'snapshot')
        params = {'version': snapshot['version']} if snapshot else {}
        response = self.request('GET', 'embeddings', params=params)
        if response['changed']:
            self.gallery(response)  # Validate before replacing the durable snapshot.
            snapshot = response
            with self.database() as db:
                self.set_state(db, 'snapshot', snapshot)
        elif snapshot is None or response['version'] != snapshot['version']:
            raise ValueError('Unexpected unchanged snapshot response.')
        self.apply_cached_gallery(pipeline)
        with self.database() as db:
            acknowledged = self.get_state(db, 'acknowledged')
        if acknowledged != snapshot['version']:
            self.request('POST', 'sync/ack', json={'version': snapshot['version']})
            with self.database() as db:
                self.set_state(db, 'acknowledged', snapshot['version'])

    def sync_lesson(self):
        lesson = self.request('GET', 'lesson')['lesson']
        with self.database() as db:
            self.set_state(db, 'lesson', lesson)

    def queue_match(self, result, detected_at=None):
        """Only the local liveness and match result can create an event."""
        if not result.liveness.is_live or not result.match.matched or not result.match.student_id:
            return False
        timestamp = detected_at or datetime.now(timezone.utc)
        with self.database() as db:
            db.execute('BEGIN IMMEDIATE')
            lesson = self.get_state(db, 'lesson')
            snapshot = self.get_state(db, 'snapshot')
            if not lesson or not snapshot or not any(s['student_id'] == result.match.student_id for s in snapshot['students']):
                return False
            return bool(db.execute('''INSERT OR IGNORE INTO events(event_id,lesson_id,student_id,detected_at)
                VALUES(?,?,?,?)''', (str(uuid4()), lesson['id'], result.match.student_id, timestamp.isoformat())).rowcount)

    def flush_events(self):
        with self.database() as db:
            pending = db.execute("SELECT event_id,lesson_id,student_id,detected_at FROM events WHERE status='pending' ORDER BY rowid").fetchall()
        for event in pending:
            try:
                receipt = self.request('POST', 'attendance', json=dict(event))
                if not receipt.get('accepted'):
                    raise ValueError('Attendance was not acknowledged.')
                status, error = 'sent', None
            except requests.HTTPError as exc:
                code = exc.response.status_code
                if code in (401, 403, 408, 429) or code >= 500:
                    raise
                status, error = 'rejected', f'HTTP {code}'
                print(f'[Device] Attendance rejected: {event["event_id"]} ({code})')
            with self.database() as db:
                db.execute('UPDATE events SET status=?,error=? WHERE event_id=?', (status, error, event['event_id']))

    def poll(self, pipeline):
        # Flush queued events before changing the cached lesson, and isolate recoverable sync failures.
        for operation in (self.flush_events, lambda: self.sync_embeddings(pipeline), self.sync_lesson):
            try:
                operation()
            except requests.HTTPError as exc:
                if exc.response.status_code in (401, 403):
                    with self.database() as db:
                        for key in ('snapshot', 'lesson', 'acknowledged'):
                            self.set_state(db, key, None)
                    self.apply_cached_gallery(pipeline)
                    print('[Device] Pairing rejected. Check the device token.')
                    return
                print(f'[Device] Backend HTTP {exc.response.status_code}; will retry.')
            except (requests.RequestException, ValueError, KeyError) as exc:
                print(f'[Device] Sync unavailable: {type(exc).__name__}; will retry.')

    def start(self, pipeline):
        self.apply_cached_gallery(pipeline)
        def worker():
            while not self.stop_event.is_set():
                self.poll(pipeline)
                self.stop_event.wait(self.interval)
        self.thread = threading.Thread(target=worker, daemon=True)
        self.thread.start()

    def stop(self):
        self.stop_event.set()
