"""Video frame markers, operations and post-limiter commands on one time base."""
import csv
from datetime import datetime, timedelta
from queue import Empty, Full, Queue
import time

from static_translation import AXES
from swarm_control import static_overlay_plan, z_scale


VIDEO_FPS = 30.0
COLUMNS = (
    "kind", "event", "frame_index", "video_s", "elapsed_s", "local_time", "output",
    "mode", "shape", "direction", "frequency_hz", "amplitude", "bias",
    "cp1", "cp2", "cp3", "cp1_limited", "cp2_limited", "cp3_limited",
    "ellipse_ratio", "axis_deg", "angle_deg", "translation", "overlay", "pulse_coil",
    "pulse", "maximum", "delta", "ramp_up_s", "ramp_down_s", "target_hz", "write_hz",
    "a0", "a1", "a2", "a3", "a4", "a5", "error", "rotation_drive", "text_overlay",
    "static_overlay_pct", "static_overlay_direction", "full_cycle_scale",
    "z_enabled", "z_direction", "z_pct", "z_scale",
)


class RecordingLog:
    """The command thread never formats CSV or waits for storage."""

    def __init__(self, path):
        self._queue = Queue(maxsize=4096)
        self._overflow = False
        self.frame_index = -1
        self.path = path
        self._file = open(path, "x", encoding="utf-8-sig", newline="")
        try:
            self._csv = csv.writer(self._file)
            self._csv.writerow(COLUMNS)
            self._file.flush()
        except Exception:
            self._file.close()
            raise

    def capture(self, event, motion, currents, rate, connected, error, *, text_overlay=None):
        # Called in order, under the same lock as serial writes and parameter updates.
        now = time.perf_counter()
        if event == "record_start":
            self._t0 = now
            self._wall = datetime.now().astimezone()
        if event == "frame":
            self.frame_index += 1
        try:
            self._queue.put_nowait((event, self.frame_index, now - self._t0,
                                    motion, currents, rate, connected, error, text_overlay))
        except Full:
            self._overflow = True

    def flush(self):
        # Only the GUI timer and final close drain the queue, outside the control lock.
        while True:
            try:
                event, frame, elapsed, m, values, rate, connected, error, text_overlay = self._queue.get_nowait()
            except Empty:
                break
            output = "error" if error else ("serial" if connected else "preview")
            kind = event if event in ("frame", "command", "preview") else "operation"
            wall = self._wall + timedelta(seconds=elapsed)
            direction = "CW" if m.clockwise else "CCW"
            if m.mode == "static_translate":
                direction = AXES[m.angle]
            static_overlay = ("", "", "")
            z_fields = ("", "", "", "")
            if m.mode in ("rotate", "paper"):
                z_fields = (int(m.z.enabled), "+Z" if m.z.upward else "-Z",
                            m.z.percent, z_scale(m))
            if m.mode == "rotate_static":
                static_overlay = (m.static_overlay_pct, AXES[m.angle],
                                  static_overlay_plan(m).scale)
            self._csv.writerow((
                kind, event, frame, f"{frame / VIDEO_FPS:.6f}" if frame >= 0 else "",
                f"{elapsed:.6f}", wall.isoformat(timespec="milliseconds"), output,
                m.mode, m.shape, direction, m.frequency, m.amplitude, 0,  # legacy bias column
                *m.gains, *m.effective_gains(), m.ratio, m.axis, m.angle, m.translation,
                m.overlay, m.coil, m.pulse, m.maximum, m.delta, m.ramp_up, m.ramp_down,
                round(1 / m.period, 3), round(rate, 2),
                *(("",) * 6 if error else values), error or "",
                "paper_cp" if m.mode == "paper" else
                "xy_bipolar_static" if m.mode == "rotate_static" else
                "xy_bipolar" if m.mode in ("rotate", "rotate_translate") else "",
                int(text_overlay) if text_overlay is not None else "",
                *static_overlay, *z_fields,
            ))
        self._file.flush()
        if self._overflow:
            raise OSError("录像日志缓冲区已满，有记录缺失")

    def close(self):
        try:
            self.flush()
        finally:
            self._file.close()
