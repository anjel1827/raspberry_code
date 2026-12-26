import platform
import time
import cv2


class Webcam:

    def __init__(self, camera_id=0, width=640, height=480):
        self.camera_id = camera_id
        self.width = width
        self.height = height
        self.camera = None

    def _try_open(self, backend):
        cap = cv2.VideoCapture(self.camera_id, backend)
        if not cap.isOpened():
            cap.release()
            return None

        # Only set resolution if it differs from the camera's default;
        # unnecessary set() calls on Windows DirectShow can stall frame reads.
        cur_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        cur_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if (cur_w, cur_h) != (self.width, self.height):
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)

        # Warm up and verify the backend actually delivers a frame
        for _ in range(20):
            ok, frame = cap.read()
            if ok and frame is not None:
                return cap
            time.sleep(0.05)

        cap.release()
        return None

    def start(self):
        if platform.system() == "Windows":
            backends = (cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY)
        else:
            # Linux / Raspberry Pi uses Video4Linux2 (V4L2)
            backends = (cv2.CAP_V4L2, cv2.CAP_ANY)

        for backend in backends:
            cap = self._try_open(backend)
            if cap is not None:
                self.camera = cap
                print("Webcam started successfully")
                return

        raise RuntimeError(
            f"Cannot open or read frames from webcam (camera_id={self.camera_id})"
        )

    def read(self):
        if self.camera is None:
            return None

        success, frame = self.camera.read()
        if not success or frame is None:
            return None

        if frame.shape[1] != self.width or frame.shape[0] != self.height:
            frame = cv2.resize(frame, (self.width, self.height))

        return frame

    def stop(self):
        if self.camera is not None:
            self.camera.release()
            self.camera = None
