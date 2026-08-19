"""One-owner webcam service shared by preview and analysis.

Only the background thread calls ``VideoCapture.read``.  Preview requests and
the analysis pipeline receive copies of the latest frame, so two components
never race to open or consume ``/dev/video0``.
"""

from __future__ import annotations

import threading
import time
import platform
from collections.abc import Iterator
from typing import Any


class BufferedCamera:
    """Keep the newest webcam frame and expose fresh-frame sampling."""

    def __init__(
        self,
        *,
        source: int | str,
        width: int,
        height: int,
        fps: int,
        jpeg_quality: int,
        cv2_module: Any | None = None,
    ) -> None:
        self.source = source
        self.width = width
        self.height = height
        self.fps = fps
        self.jpeg_quality = jpeg_quality
        self._cv2 = cv2_module
        self._condition = threading.Condition()
        self._state_lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._capture: Any | None = None
        self._frame: Any | None = None
        self._sequence = 0
        self._updated_monotonic = 0.0
        self._opened = False
        self._error = "camera_not_started"

    def _opencv(self) -> Any:
        if self._cv2 is None:
            import cv2  # type: ignore[import-not-found]

            self._cv2 = cv2
        return self._cv2

    def start(self) -> None:
        with self._state_lock:
            if self._thread is not None and self._thread.is_alive():
                return
            self._stop.clear()
            self._thread = threading.Thread(
                target=self._capture_loop,
                name="cosmetic-camera",
                daemon=True,
            )
            self._thread.start()

    def _open_capture(self) -> Any:
        cv2 = self._opencv()
        source: int | str = self.source
        if isinstance(source, str):
            source = source.strip()
            if source.startswith("gst:"):
                capture = cv2.VideoCapture(source[4:], cv2.CAP_GSTREAMER)
                return capture
            if source.isdigit():
                source = int(source)

        if isinstance(source, int):
            system = platform.system().lower()
            if system == "windows":
                preferences = (
                    getattr(cv2, "CAP_DSHOW", None),
                    getattr(cv2, "CAP_MSMF", None),
                )
            elif system == "darwin":
                preferences = (getattr(cv2, "CAP_AVFOUNDATION", None),)
            else:
                preferences = (getattr(cv2, "CAP_V4L2", None),)
            capture = None
            for preference in (*preferences, None):
                candidate = (
                    cv2.VideoCapture(source)
                    if preference is None
                    else cv2.VideoCapture(source, preference)
                )
                if candidate.isOpened():
                    capture = candidate
                    break
                candidate.release()
            if capture is None:
                capture = cv2.VideoCapture(source)
        else:
            # File/URL sources should use OpenCV's automatic backend selection.
            capture = cv2.VideoCapture(source)
        if capture.isOpened():
            capture.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            capture.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
            capture.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
            capture.set(cv2.CAP_PROP_FPS, self.fps)
            capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        return capture

    def _set_state(self, opened: bool, error: str | None) -> None:
        with self._state_lock:
            self._opened = opened
            self._error = error

    def _capture_loop(self) -> None:
        while not self._stop.is_set():
            capture = self._open_capture()
            self._capture = capture
            if not capture.isOpened():
                self._set_state(False, "camera_open_failed")
                capture.release()
                self._stop.wait(2.0)
                continue
            self._set_state(True, None)
            failed_reads = 0
            while not self._stop.is_set():
                ok, frame = capture.read()
                if self._stop.is_set():
                    break
                if not ok or frame is None:
                    failed_reads += 1
                    if failed_reads >= 20:
                        self._set_state(False, "camera_read_failed")
                        break
                    self._stop.wait(0.05)
                    continue
                failed_reads = 0
                with self._condition:
                    self._frame = frame.copy()
                    self._sequence += 1
                    self._updated_monotonic = time.monotonic()
                    self._condition.notify_all()
            capture.release()
            self._capture = None
            if not self._stop.is_set():
                self._stop.wait(1.0)
        self._set_state(False, "camera_stopped")

    def stop(self) -> None:
        self._stop.set()
        with self._condition:
            self._condition.notify_all()
        thread = self._thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=2.0)
        if thread is not None and thread.is_alive():
            # Keep the reference so a caller cannot start a second owner while
            # the first one is still leaving a native OpenCV read call.
            self._set_state(False, "camera_stop_timeout")
            with self._condition:
                self._frame = None
                self._updated_monotonic = 0.0
                self._condition.notify_all()
            return
        self._thread = None
        with self._condition:
            self._frame = None
            self._updated_monotonic = 0.0
            self._condition.notify_all()

    def status(self) -> dict[str, object]:
        with self._state_lock:
            opened = self._opened
            error = self._error
        with self._condition:
            age = (
                time.monotonic() - self._updated_monotonic
                if self._updated_monotonic
                else None
            )
            has_fresh_frame = self._frame is not None and age is not None and age < 3.0
        return {
            "opened": opened,
            "has_fresh_frame": has_fresh_frame,
            "error": error,
        }

    def snapshot(self) -> Any | None:
        with self._condition:
            return None if self._frame is None else self._frame.copy()

    def jpeg(self) -> bytes | None:
        frame = self.snapshot()
        if frame is None:
            return None
        cv2 = self._opencv()
        ok, encoded = cv2.imencode(
            ".jpg",
            frame,
            [cv2.IMWRITE_JPEG_QUALITY, self.jpeg_quality],
        )
        return encoded.tobytes() if ok else None

    def mjpeg(self, *, interval_seconds: float = 0.05) -> Iterator[bytes]:
        while not self._stop.is_set():
            payload = self.jpeg()
            if payload is not None:
                yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + payload + b"\r\n"
            self._stop.wait(interval_seconds)

    def fresh_frames(
        self,
        count: int,
        *,
        interval_seconds: float,
        timeout_seconds: float,
    ) -> tuple[Any, ...]:
        """Return distinct frames captured after this call began."""

        deadline = time.monotonic() + timeout_seconds
        frames: list[Any] = []
        with self._condition:
            last_sequence = self._sequence
        while len(frames) < count:
            with self._condition:
                while self._sequence <= last_sequence and not self._stop.is_set():
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise TimeoutError("camera did not provide enough fresh frames")
                    self._condition.wait(timeout=remaining)
                if self._stop.is_set() or self._frame is None:
                    raise RuntimeError("camera stopped during capture")
                frames.append(self._frame.copy())
                last_sequence = self._sequence
            if len(frames) < count and interval_seconds > 0:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError("camera capture timed out")
                self._stop.wait(min(interval_seconds, remaining))
        return tuple(frames)
