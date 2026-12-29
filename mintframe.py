import argparse
import sys
import time
import threading
from collections import deque

import cv2
import mss
import numpy as np
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QImage, QPixmap, QShortcut, QKeySequence
from PySide6.QtWidgets import (
    QApplication, QComboBox, QHBoxLayout, QLabel, QMainWindow,
    QPushButton, QVBoxLayout, QWidget, QMessageBox, QCheckBox
)

PROCESS_WIDTHS = [320, 480, 640]

_GRID_CACHE = {}


def _get_grid(sh, sw):
    key = (sh, sw)
    grid = _GRID_CACHE.get(key)
    if grid is None:
        yy, xx = np.mgrid[0:sh, 0:sw].astype(np.float32)
        grid = (xx, yy)
        _GRID_CACHE[key] = grid
    return grid


def frame_to_pixmap(frame):
    if not frame.flags["C_CONTIGUOUS"]:
        frame = np.ascontiguousarray(frame)
    h, w, ch = frame.shape
    if ch == 3:
        fmt = QImage.Format.Format_BGR888
    elif ch == 4:
        fmt = QImage.Format.Format_ARGB32
    else:
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb.shape
        image = QImage(rgb.data, w, h, ch * w, QImage.Format.Format_RGB888).copy()
        return QPixmap.fromImage(image)
    image = QImage(frame.data, w, h, ch * w, fmt)
    return QPixmap.fromImage(image)


def make_intermediate_frames(a, b, multiplier=2, processing_width=480):
    if a is None or b is None or a.shape != b.shape or multiplier <= 1:
        return []

    h, w = a.shape[:2]
    scale = min(1.0, processing_width / max(w, h))
    sw, sh = max(2, int(w * scale)), max(2, int(h * scale))

    if scale < 1:
        aa = cv2.resize(a, (sw, sh), interpolation=cv2.INTER_AREA)
        bb = cv2.resize(b, (sw, sh), interpolation=cv2.INTER_AREA)
    else:
        aa, bb = a, b

    ga = cv2.cvtColor(aa, cv2.COLOR_BGR2GRAY)
    gb = cv2.cvtColor(bb, cv2.COLOR_BGR2GRAY)

    flow = cv2.calcOpticalFlowFarneback(
        ga, gb, None, 0.5, 2, 11, 1, 5, 1.1, 0
    )

    xx, yy = _get_grid(sh, sw)
    result = []
    for i in range(1, multiplier):
        t = i / multiplier
        map_x = xx - flow[..., 0] * t
        map_y = yy - flow[..., 1] * t
        warped_a = cv2.remap(
            aa, map_x, map_y, cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE
        )
        mid = cv2.addWeighted(warped_a, 1.0 - t, bb, t, 0)
        if scale < 1:
            mid = cv2.resize(mid, (w, h), interpolation=cv2.INTER_LINEAR)
        result.append(mid)
    return result


class MintFrame(QMainWindow):
    def __init__(self, outnow=False):
        super().__init__()
        self.setWindowTitle("MintFrame 0.6.0 — Frame Multiplier")
        self.resize(1000, 700)

        self.running = False
        self.stop_event = threading.Event()
        self.lock = threading.Lock()
        self.pair_cond = threading.Condition(self.lock)

        self.latest_frame = None
        self.latest_sequence = 0
        self.processed_sequence = 0

        self.pair_queue = deque(maxlen=2)
        self.frame_queue = deque(maxlen=8)

        self.capture_times = deque(maxlen=40)
        self.flow_times = deque(maxlen=30)
        self.preview_times = deque(maxlen=40)
        self.last_capture_time = None
        self.last_preview_time = None
        self._last_stats_time = 0.0

        self.capture_fps = 0.0
        self.flow_pairs_per_sec = 0.0
        self.preview_fps = 0.0
        self.unique_source_count = 0
        self.generated_count = 0
        self.flow_errors = 0
        self.last_displayed_sequence = -1

        self.monitors = []
        self.selected_monitor = None
        self.multiplier = 1
        self.processing_width = 320
        self.generate_enabled = True

        self.compact_mode = False
        self.saved_geometry = None
        self.preview_visible = True

        self.stats_interval = 1.0 if outnow else 5.0

        self.capture_thread = None
        self.flow_thread = None

        root = QWidget()
        root_layout = QVBoxLayout(root)
        root_layout.setContentsMargins(6, 6, 6, 6)
        root_layout.setSpacing(4)

        self.ui_container = QWidget()
        ui_layout = QVBoxLayout(self.ui_container)
        ui_layout.setContentsMargins(0, 0, 0, 0)
        ui_layout.setSpacing(6)

        title = QLabel("MintFrame")
        title.setStyleSheet("font-size: 27px; font-weight: 700;")
        ui_layout.addWidget(title)

        subtitle = QLabel(
            "0.6.0 · compact preview mode · periodic stats to stdout"
        )
        subtitle.setStyleSheet("color: #888;")
        ui_layout.addWidget(subtitle)

        controls = QHBoxLayout()
        controls.addWidget(QLabel("Display:"))
        self.monitor_box = QComboBox()
        controls.addWidget(self.monitor_box, 2)

        controls.addWidget(QLabel("Multiplier:"))
        self.multiplier_box = QComboBox()
        self.multiplier_box.addItems([
            "×1 — Original", "×2 — 1 generated",
            "×3 — 2 generated", "×4 — 3 generated"
        ])
        self.multiplier_box.setCurrentIndex(1)
        controls.addWidget(self.multiplier_box, 3)

        controls.addWidget(QLabel("Flow resolution:"))
        self.resolution_box = QComboBox()
        self.resolution_box.addItems([
            "320 px — fastest", "480 px — balanced", "640 px — slower"
        ])
        self.resolution_box.setCurrentIndex(0)
        controls.addWidget(self.resolution_box, 2)

        self.start_button = QPushButton("Start capture")
        self.start_button.clicked.connect(self.toggle_capture)
        controls.addWidget(self.start_button)
        ui_layout.addLayout(controls)

        bottom = QHBoxLayout()
        self.stats = QLabel("Capture: -- FPS   Flow: N/A   Preview: -- FPS")
        bottom.addWidget(self.stats)
        bottom.addStretch()
        self.show_generated = QCheckBox("Generate intermediate frames")
        self.show_generated.setChecked(True)
        bottom.addWidget(self.show_generated)
        ui_layout.addLayout(bottom)

        self.compact_checkbox = QCheckBox(
            "Compact preview instead of minimize"
        )
        self.compact_checkbox.setChecked(True)
        self.compact_checkbox.setToolTip(
            "When this window is on the captured display, hide the UI and "
            "show only the preview in a small corner window instead of "
            "minimizing. Some self-capture is inevitable — move the window "
            "to another display for clean output."
        )
        ui_layout.addWidget(self.compact_checkbox)

        self.status = QLabel(
            "Stats print to stdout every 5 s (or every 1 s with -outnow). "
            "Press Esc to stop capture."
        )
        self.status.setWordWrap(True)
        self.status.setStyleSheet("color: #b88b45;")
        ui_layout.addWidget(self.status)

        root_layout.addWidget(self.ui_container)

        self.preview = QLabel("Preview will appear here")
        self.preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.preview.setMinimumSize(160, 90)
        self.preview.setStyleSheet(
            "background: #15191f; color: #aab; border: 1px solid #333;"
        )
        root_layout.addWidget(self.preview, 1)

        self.setCentralWidget(root)

        self.display_timer = QTimer(self)
        self.display_timer.timeout.connect(self.present_frame)
        self.display_timer.setTimerType(Qt.TimerType.PreciseTimer)
        self.display_timer.setInterval(8)

        self.stop_shortcut = QShortcut(QKeySequence(Qt.Key.Key_Escape), self)
        self.stop_shortcut.activated.connect(self.stop_capture)
        self.stop_shortcut.setEnabled(False)

        self.refresh_monitors()

        self.stats_thread = threading.Thread(
            target=self._stats_loop, daemon=True, name="stats"
        )
        self.stats_thread.start()

    def refresh_monitors(self):
        try:
            with mss.mss() as sct:
                self.monitors = list(sct.monitors[1:])
            self.monitor_box.clear()
            for i, mon in enumerate(self.monitors, 1):
                self.monitor_box.addItem(
                    f"Display {i} — {mon['width']}×{mon['height']}"
                )
            if not self.monitors:
                self.monitor_box.addItem("No displays found")
        except Exception as exc:
            QMessageBox.critical(self, "Screen capture unavailable", str(exc))

    def _is_window_on_monitor(self, mon_idx):
        screens = QApplication.screens()
        win_screen = self.screen()
        if win_screen is None or not screens:
            return False
        try:
            if screens.index(win_screen) == mon_idx:
                return True
        except ValueError:
            pass
        if mon_idx >= len(self.monitors):
            return False
        mon = self.monitors[mon_idx]
        center = self.frameGeometry().center()
        return (
            mon["left"] <= center.x() < mon["left"] + mon["width"]
            and mon["top"] <= center.y() < mon["top"] + mon["height"]
        )

    def _enter_compact_mode(self):
        self.saved_geometry = self.saveGeometry()
        self.ui_container.setVisible(False)
        self.compact_mode = True
        self.preview_visible = True
        self.resize(480, 270)
        win_screen = self.screen()
        if win_screen is not None:
            sg = win_screen.geometry()
            self.move(sg.x() + 20, sg.y() + 20)
        else:
            self.move(20, 20)
        print(
            "[MintFrame] compact preview mode: UI hidden, small window in "
            "top-left corner. Some self-capture is inevitable — move the "
            "window to another display for clean output. Press Esc to stop.",
            flush=True,
        )

    def _exit_compact_mode(self):
        self.ui_container.setVisible(True)
        self.compact_mode = False
        if self.saved_geometry is not None:
            self.restoreGeometry(self.saved_geometry)
            self.saved_geometry = None

    def _stats_loop(self):
        while True:
            time.sleep(self.stats_interval)
            if self.running:
                self._print_stats()

    def _print_stats(self, tag=""):
        ts = time.strftime("%H:%M:%S")
        flow_text = (
            f"{self.flow_pairs_per_sec:.1f} pairs/s"
            if self.multiplier > 1 and self.generate_enabled
            else "N/A"
        )
        err = f" | errors={self.flow_errors}" if self.flow_errors else ""
        prefix = f"[MintFrame {tag}]" if tag else "[MintFrame]"
        print(
            f"{prefix} {ts} | capture {self.capture_fps:.1f} FPS"
            f" | flow {flow_text}"
            f" | preview {self.preview_fps:.1f} FPS"
            f" | unique {self.unique_source_count}"
            f" | generated {self.generated_count}"
            f"{err}",
            flush=True,
        )

    def _set_controls_enabled(self, enabled):
        self.monitor_box.setEnabled(enabled)
        self.multiplier_box.setEnabled(enabled)
        self.resolution_box.setEnabled(enabled)
        self.show_generated.setEnabled(enabled)
        self.compact_checkbox.setEnabled(enabled)

    def toggle_capture(self):
        if self.running:
            self.stop_capture()
        else:
            self.start_capture()

    def start_capture(self):
        if not self.monitors:
            self.refresh_monitors()
        if not self.monitors:
            return

        mon_idx = self.monitor_box.currentIndex()
        self.selected_monitor = dict(self.monitors[mon_idx])
        self.multiplier = self.multiplier_box.currentIndex() + 1
        self.processing_width = PROCESS_WIDTHS[self.resolution_box.currentIndex()]
        self.generate_enabled = self.show_generated.isChecked()
        self.stop_event.clear()

        self.preview_visible = True
        compact_requested = self.compact_checkbox.isChecked()

        if self._is_window_on_monitor(mon_idx):
            if compact_requested:
                self._enter_compact_mode()
                self_capture_label = "compact preview (UI hidden, corner window)"
            else:
                self.showMinimized()
                deadline = time.perf_counter() + 0.3
                while time.perf_counter() < deadline:
                    QApplication.processEvents()
                    if self.isMinimized():
                        break
                    time.sleep(0.01)
                if not self.isMinimized():
                    print(
                        "[MintFrame] minimize failed — falling back to "
                        "compact preview mode.",
                        flush=True,
                    )
                    self._enter_compact_mode()
                    self_capture_label = "compact preview (minimize failed)"
                else:
                    self.preview_visible = False
                    self_capture_label = "minimized"
        else:
            self_capture_label = "window on another display"

        with self.lock:
            self.latest_frame = None
            self.latest_sequence = 0
            self.processed_sequence = 0
            self.pair_queue.clear()
            self.frame_queue = deque(maxlen=max(8, self.multiplier * 2 + 2))

        self.capture_times.clear()
        self.flow_times.clear()
        self.preview_times.clear()
        self.last_capture_time = None
        self.last_preview_time = None
        self._last_stats_time = 0.0
        self.capture_fps = 0.0
        self.flow_pairs_per_sec = 0.0
        self.preview_fps = 0.0
        self.unique_source_count = 0
        self.generated_count = 0
        self.flow_errors = 0
        self.last_displayed_sequence = -1

        self.running = True
        self._set_controls_enabled(False)
        self.stop_shortcut.setEnabled(True)

        self.capture_thread = threading.Thread(
            target=self.capture_loop, daemon=True, name="capture"
        )
        self.capture_thread.start()

        if self.multiplier > 1 and self.generate_enabled:
            self.flow_thread = threading.Thread(
                target=self.flow_loop, daemon=True, name="flow"
            )
            self.flow_thread.start()
            flow_label = f"×{self.multiplier} generation enabled"
        else:
            self.flow_thread = None
            flow_label = "×1 original-only mode; optical flow disabled"

        self.display_timer.start()
        self.start_button.setText("Stop capture")

        if not self.compact_mode:
            self.status.setText(
                f"Running — {flow_label}; {self_capture_label}. "
                f"Stats print every {self.stats_interval:.0f}s. "
                f"Press Esc to stop."
            )

        print(
            f"[MintFrame] started — display {mon_idx + 1}, "
            f"multiplier ×{self.multiplier}, "
            f"flow {'on' if self.flow_thread else 'off'}, "
            f"self-capture: {self_capture_label}, "
            f"stats every {self.stats_interval:.0f}s. Press Esc to stop.",
            flush=True,
        )

    def stop_capture(self):
        if not self.running:
            return
        self.running = False
        self.stop_event.set()
        self.display_timer.stop()
        self.stop_shortcut.setEnabled(False)
        with self.pair_cond:
            self.pair_cond.notify_all()
        for thread in (self.capture_thread, self.flow_thread):
            if thread is not None and thread.is_alive():
                thread.join(timeout=1.5)
        self.capture_thread = None
        self.flow_thread = None

        if self.compact_mode:
            self._exit_compact_mode()
        elif not self.preview_visible:
            self.showNormal()
            self.preview_visible = True
            self.preview.clear()
            self.preview.setText("Preview will appear here")

        self._set_controls_enabled(True)
        self.start_button.setText("Start capture")
        self._print_stats("stop")
        if not self.compact_mode:
            self.status.setText("Stopped.")

    def capture_loop(self):
        try:
            with mss.mss() as sct:
                while not self.stop_event.is_set():
                    started = time.perf_counter()
                    shot = np.asarray(sct.grab(self.selected_monitor))
                    frame = cv2.cvtColor(shot, cv2.COLOR_BGRA2BGR)

                    h, w = frame.shape[:2]
                    if w > 1280:
                        nh = max(2, int(h * 1280 / w))
                        frame = cv2.resize(
                            frame, (1280, nh), interpolation=cv2.INTER_AREA
                        )

                    with self.lock:
                        prev = self.latest_frame
                        self.latest_frame = frame
                        self.latest_sequence += 1
                        seq = self.latest_sequence

                        if self.multiplier == 1 or not self.generate_enabled:
                            self.frame_queue.append((frame, seq, False))
                        elif prev is not None:
                            self.pair_queue.append((prev, frame, seq))
                            self.pair_cond.notify_all()

                    now = time.perf_counter()
                    if self.last_capture_time is not None:
                        self.capture_times.append(now - self.last_capture_time)
                        self.capture_fps = 1.0 / (
                            sum(self.capture_times) / len(self.capture_times)
                        )
                    self.last_capture_time = now

                    elapsed = time.perf_counter() - started
                    if elapsed < 0.002:
                        time.sleep(0.002 - elapsed)
        except Exception as exc:
            self.stop_event.set()
            self.running = False
            QTimer.singleShot(0, lambda msg=str(exc): self.capture_failed(msg))

    def capture_failed(self, message):
        self.display_timer.stop()
        self.running = False
        self.stop_event.set()
        self.stop_shortcut.setEnabled(False)
        with self.pair_cond:
            self.pair_cond.notify_all()
        for thread in (self.capture_thread, self.flow_thread):
            if thread is not None and thread.is_alive():
                thread.join(timeout=1.5)
        self.capture_thread = None
        self.flow_thread = None
        if self.compact_mode:
            self._exit_compact_mode()
        self._set_controls_enabled(True)
        self.start_button.setText("Start capture")
        QMessageBox.warning(
            self, "Capture error",
            message + "\n\nOn Linux Wayland, MSS direct capture may be blocked. "
            "A PipeWire + XDG Desktop Portal backend is still required."
        )

    def flow_loop(self):
        while not self.stop_event.is_set():
            with self.pair_cond:
                while not self.pair_queue and not self.stop_event.is_set():
                    self.pair_cond.wait(timeout=0.1)
                if self.stop_event.is_set():
                    return
                a, b, seq = self.pair_queue.popleft()

            started = time.perf_counter()
            try:
                generated = make_intermediate_frames(
                    a, b, self.multiplier, self.processing_width
                )
            except Exception:
                generated = []
                with self.lock:
                    self.flow_errors += 1
            elapsed = max(0.0001, time.perf_counter() - started)

            with self.lock:
                if seq > self.processed_sequence:
                    for image in generated:
                        self.frame_queue.append((image, seq, True))
                    self.frame_queue.append((b, seq, False))
                    self.processed_sequence = seq

            self.flow_times.append(elapsed)
            self.flow_pairs_per_sec = 1.0 / (
                sum(self.flow_times) / len(self.flow_times)
            )

    def present_frame(self):
        with self.lock:
            item = self.frame_queue.popleft() if self.frame_queue else None

        if item is None:
            self._maybe_update_stats()
            return

        frame, source_seq, is_generated = item

        if self.preview_visible:
            pixmap = frame_to_pixmap(frame)
            self.preview.setPixmap(
                pixmap.scaled(
                    self.preview.size(),
                    Qt.AspectRatioMode.KeepAspectRatio,
                    Qt.TransformationMode.FastTransformation
                )
            )

        if source_seq != self.last_displayed_sequence:
            self.unique_source_count += 1
            self.last_displayed_sequence = source_seq
        if is_generated:
            self.generated_count += 1

        now = time.perf_counter()
        if self.last_preview_time is not None:
            self.preview_times.append(now - self.last_preview_time)
            self.preview_fps = 1.0 / (
                sum(self.preview_times) / len(self.preview_times)
            )
        self.last_preview_time = now
        self._maybe_update_stats()

    def _maybe_update_stats(self):
        now = time.perf_counter()
        if now - self._last_stats_time >= 0.25:
            self.update_stats()
            self._last_stats_time = now

    def update_stats(self):
        flow_text = (
            f"{self.flow_pairs_per_sec:.1f} pairs/s"
            if self.multiplier > 1 and self.generate_enabled
            else "N/A (disabled)"
        )
        err_text = f"   Errors: {self.flow_errors}" if self.flow_errors else ""
        self.stats.setText(
            f"Capture: {self.capture_fps:.1f} FPS   "
            f"Flow: {flow_text}   "
            f"Preview: {self.preview_fps:.1f} FPS   "
            f"Unique: {self.unique_source_count}   "
            f"Generated: {self.generated_count}{err_text}"
        )

    def closeEvent(self, event):
        self.stop_capture()
        event.accept()


if __name__ == "__main__":
    cv2.setUseOptimized(True)
    cv2.setNumThreads(2)

    parser = argparse.ArgumentParser(
        description="MintFrame — frame multiplier with optical-flow interpolation."
    )
    parser.add_argument(
        "-outnow",
        action="store_true",
        help="Print per-frame statistics to stdout every second instead of every 5."
    )
    args, remaining = parser.parse_known_args()

    app = QApplication([sys.argv[0]] + remaining)
    window = MintFrame(outnow=args.outnow)
    window.show()
    sys.exit(app.exec())
