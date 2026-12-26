"""Exercise the real Backend APIs and local matching without a physical camera.

Run with LIVETRACE_BACKEND_DIR set to the backend repository path.
"""
import importlib.util
import os
import socket
import sys
import tempfile
import threading
import time
import types
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import patch

import numpy as np
import requests
import uvicorn

from device_client import DeviceClient

# Only the hardware/model inference is simulated; the pipeline's matching is real.
insightface = types.ModuleType('insightface')
insightface_app = types.ModuleType('insightface.app')
insightface_app.FaceAnalysis = object
with patch.dict(sys.modules, {'insightface': insightface, 'insightface.app': insightface_app,
                              'onnxruntime': types.ModuleType('onnxruntime')}):
    from recognition.pipeline import RecognitionPipeline
    from recognition.liveness import LivenessResult


class DeviceIntegrationTest(unittest.TestCase):
    def test_pairing_is_required_and_local_gallery_is_disabled(self):
        with patch.dict(os.environ, {'LIVETRACE_BACKEND_URL':'','LIVETRACE_DEVICE_TOKEN':''}):
            with self.assertRaisesRegex(RuntimeError, 'Pair this device first'):
                DeviceClient.from_env()
        pipeline = RecognitionPipeline()
        pipeline.engine.load_model = lambda: None
        pipeline.liveness.load_models = lambda: None
        with self.assertRaisesRegex(RuntimeError, 'Standalone recognition has been removed'):
            pipeline.initialize(remote=False)
        pipeline.initialize()
        face = types.SimpleNamespace(bbox=np.array([0,0,10,10]),det_score=.99)
        pipeline.engine.detect_faces = lambda _: [face]
        pipeline.engine.extract_embedding = lambda _: np.ones(512, dtype=np.float32)
        pipeline.liveness.predict = lambda *_: LivenessResult(True,.99,'Real')
        self.assertFalse(pipeline.process_frame(np.zeros((10,10,3),dtype=np.uint8))[0].match.matched)

    def test_sync_recognition_offline_delivery_and_removal(self):
        backend_dir = Path(os.getenv('LIVETRACE_BACKEND_DIR', Path(__file__).resolve().parent.parent / 'live_attendance_ai'))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with patch.dict(os.environ, {'LIVETRACE_DB': str(root / 'backend.db'),
                                         'LIVETRACE_ADMIN_PASSWORD': 'test-only-password',
                                         'LIVETRACE_ADMIN_EMAIL': 'admin',
                                         'LIVETRACE_SCHOOL_TIMEZONE': 'Africa/Cairo',
                                         'LIVETRACE_LEGACY_TIMEZONE': 'UTC'}):
                spec = importlib.util.spec_from_file_location('integration_backend', backend_dir / 'api.py')
                backend = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(backend)

            token = 'p' * 43
            first = np.zeros(512, dtype=np.float32)
            first[0] = 1
            second = np.roll(first, 1)
            unknown = np.roll(first, 2)
            now = datetime.now(timezone.utc)
            with backend.database() as db:
                db.executemany('INSERT INTO students VALUES(?,?,?,?,?,1)', [
                    ('s1','Same name','A',None,now.date().isoformat()),
                    ('s2','Same name','A',None,now.date().isoformat()),
                    ('other','Other class','B',None,now.date().isoformat()),
                ])
                db.executemany('INSERT INTO vectors VALUES(?,?)', [('s1',first.tobytes()),('s2',second.tobytes()),('other',unknown.tobytes())])
                db.execute('INSERT INTO camera_devices(name,grade,secret_hash) VALUES(?,?,?)', ('Pi','A',backend.token_hash(token)))
                db.execute('INSERT INTO lessons(id,title,grade,teacher,opened) VALUES(1,?,?,?,?)', ('Math','A','teacher',(now-timedelta(minutes=5)).isoformat()))
                db.executemany('INSERT INTO lesson_roster(lesson,student) VALUES(1,?)', [('s1',),('s2',)])

            listener = socket.socket()
            listener.bind(('127.0.0.1',0))
            url = f'http://127.0.0.1:{listener.getsockname()[1]}'
            server = uvicorn.Server(uvicorn.Config(backend.app, log_level='error'))
            thread = threading.Thread(target=server.run, kwargs={'sockets':[listener]}, daemon=True)
            thread.start()
            try:
                deadline = time.monotonic()+10
                while not server.started and time.monotonic()<deadline:
                    time.sleep(.05)
                self.assertTrue(server.started, 'Backend did not start')
                pipeline = RecognitionPipeline()
                pipeline.engine.load_model = lambda: None
                pipeline.liveness.load_models = lambda: None
                pipeline.initialize()
                device = DeviceClient(url,token,root/'device.db')
                device.poll(pipeline)
                with backend.database() as db:
                    self.assertIsNotNone(db.execute('SELECT synced_version FROM camera_devices').fetchone()[0])

                def recognize(vector, live=True):
                    face = types.SimpleNamespace(bbox=np.array([0,0,10,10]),det_score=.99)
                    pipeline.engine.detect_faces = lambda _: [face]
                    pipeline.engine.extract_embedding = lambda _: vector
                    pipeline.liveness.predict = lambda *_: LivenessResult(live,.99,'Real' if live else 'Spoof')
                    return pipeline.process_frame(np.zeros((10,10,3), dtype=np.uint8))[0]

                match = recognize(first)
                self.assertEqual(match.match.student_id,'s1')
                self.assertEqual(match.match.name,'Same name')
                self.assertEqual(recognize(second).match.student_id,'s2')
                self.assertFalse(device.queue_match(recognize(unknown)))
                self.assertFalse(device.queue_match(recognize(first,live=False)))
                self.assertTrue(device.queue_match(match))
                self.assertFalse(device.queue_match(match))
                with patch.object(device.session,'request',side_effect=requests.ConnectionError('offline')):
                    device.poll(pipeline)
                    self.assertTrue(device.queue_match(recognize(second)))
                with device.database() as db:
                    self.assertEqual(db.execute("SELECT count(*) FROM events WHERE status='pending'").fetchone()[0],2)

                # A fresh process can resume matching and queued delivery from disk.
                restarted = DeviceClient(url,token,root/'device.db')
                restarted.apply_cached_gallery(pipeline)
                self.assertTrue(recognize(first).match.matched)
                with restarted.database() as db:
                    event = dict(db.execute('SELECT event_id,lesson_id,student_id,detected_at FROM events ORDER BY rowid LIMIT 1').fetchone())
                self.assertEqual(datetime.fromisoformat(event['detected_at']).utcoffset(), timedelta(0))
                # Simulate a lost HTTP response after the backend committed the event.
                self.assertTrue(restarted.request('POST','attendance',json=event)['accepted'])
                with backend.database() as db:
                    db.execute('UPDATE lessons SET closed=? WHERE id=1', (datetime.now(timezone.utc).isoformat(),))
                restarted.poll(pipeline)
                with restarted.database() as db:
                    self.assertEqual(db.execute("SELECT count(*) FROM events WHERE status='sent'").fetchone()[0],2)
                with backend.database() as db:
                    self.assertEqual(db.execute('SELECT count(*) FROM device_attendance_events').fetchone()[0],2)
                    self.assertEqual(db.execute('SELECT count(*) FROM lesson_roster WHERE arrived IS NOT NULL').fetchone()[0],2)
                    db.execute('UPDATE students SET active=0 WHERE id=?', ('s1',))
                    db.execute('UPDATE students SET name=? WHERE id=?', ('Renamed','s2'))
                restarted.poll(pipeline)
                self.assertFalse(recognize(first).match.matched)
                self.assertEqual(recognize(second).match.name,'Renamed')
                self.assertFalse(restarted.queue_match(recognize(second)))
                with backend.database() as db:
                    db.execute('UPDATE camera_devices SET revoked=1')
                restarted.poll(pipeline)
                self.assertFalse(recognize(second).match.matched)
            finally:
                server.should_exit = True
                thread.join(timeout=10)
                listener.close()


if __name__ == '__main__':
    unittest.main()
