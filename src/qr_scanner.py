"""Simple QR scanner worker for BIOPAY's desktop-only payment demo."""
from __future__ import annotations

import threading
import time

import cv2


class QRScannerWorker(threading.Thread):
    def __init__(self, camera_index: int = 0, mirror: bool = True):
        super().__init__(name="BIOPAY-QR-Scanner", daemon=True)
        self.camera_index = camera_index
        self.mirror = mirror
        self.stop_event = threading.Event()
        self._lock = threading.Lock()
        self._snapshot = {
            "frame": None,
            "payload": None,
            "message": "Opening camera for QR scanning...",
            "terminal": False,
            "error": None,
        }

    def get_snapshot(self):
        with self._lock:
            return dict(self._snapshot)

    def _publish(self, **values):
        with self._lock:
            self._snapshot.update(values)

    def cancel(self):
        self.stop_event.set()

    def run(self):
        camera = None
        try:
            camera = cv2.VideoCapture(self.camera_index)
            if not camera.isOpened():
                raise RuntimeError("Could not open the webcam for QR scanning.")
            detector = cv2.QRCodeDetector()
            while not self.stop_event.is_set():
                success, frame = camera.read()
                if not success or frame is None:
                    raise RuntimeError("Could not read a frame from the webcam.")
                if self.mirror:
                    frame = cv2.flip(frame, 1)
                payload, points, _ = detector.detectAndDecode(frame)
                display = frame.copy()
                cv2.putText(display, "BIOPAY | SCAN A BIOPAY QR", (18, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (80, 255, 170), 2, cv2.LINE_AA)
                cv2.putText(display, "Hold the QR code inside the camera view", (18, 60),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.52, (245, 245, 245), 1, cv2.LINE_AA)
                if points is not None:
                    pts = points.astype(int).reshape(-1, 2)
                    for i in range(len(pts)):
                        cv2.line(display, tuple(pts[i]), tuple(pts[(i + 1) % len(pts)]),
                                 (80, 255, 170), 2, cv2.LINE_AA)
                if payload:
                    cv2.putText(display, "QR CODE DETECTED", (18, 95),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (80, 255, 170), 2, cv2.LINE_AA)
                    self._publish(frame=display, payload=payload,
                                  message="QR code detected.", terminal=True)
                    return
                self._publish(frame=display, message="Scanning for a BIOPAY QR code...")
                time.sleep(0.015)
        except Exception as error:
            self._publish(message=str(error), error=str(error), terminal=True)
        finally:
            if camera is not None:
                camera.release()
            if self.stop_event.is_set():
                self._publish(message="QR scanning cancelled.", terminal=True)
