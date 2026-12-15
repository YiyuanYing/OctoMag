"""Six-channel command generation and serial timing, independent of Qt."""
from dataclasses import dataclass, replace
import math
import threading
import time

import numpy as np


# Top view, physical coils 1..6 in serial order a0..a5.
ANGLES = (150, 210, 270, 330, 30, 90)
DIRECTIONS = tuple((math.cos(math.radians(a)), math.sin(math.radians(a))) for a in ANGLES)
ZERO = (0,) * 6
BAUD_RATE = 115200
CMD_MAX = 99
DEFAULT_LIMIT = 50
MAX_DELTA = 9
DEFAULT_PERIOD = 0.033
FRAME_BYTES = 43
# Opposite coils, in the paper's CP1, CP2, CP3 order.
COIL_PAIRS = ((0, 3), (2, 5), (4, 1))
UNIT_GAINS = (1.0, 1.0, 1.0)

# Rows a0..a5: B(0) in mT for +1 A in each coil, exported from the reference
# DipoleSolver.from_json().field_at(zeros(3), eye(6)[i]) * 1000.
# N30LM_six_coils_180dipoles.json, model coordinates, not camera coordinates.
CENTER_MT_PER_A = np.array([
    [ 8.176534536, -4.720826269, -6.676265341],
    [-0.000095398,  9.441503908, -6.676259470],
    [-8.176629933, -4.720881347, -6.676109557],
    [-8.176718141,  4.720720264,  6.676115427],
    [ 0.000088208, -9.441499757,  6.676265341],
    [ 8.176622744,  4.720885498,  6.676115427],
])
ROTATION_MODES = ("rotate", "rotate_translate")
# Enforce opposing AC commands on a0/a3, a1/a4, a2/a5. Invert the three
# differential responses once for [cos(phi), sin(phi), 0], then normalize
# by a single constant over the whole turn. No phase-dependent rescaling.
_PAIR_RESPONSE = (CENTER_MT_PER_A[:3] - CENTER_MT_PER_A[3:]).T
_XY_COEFF = np.linalg.solve(_PAIR_RESPONSE, np.eye(3)[:, :2])
_XY_WEIGHTS = (_XY_COEFF / np.linalg.norm(_XY_COEFF, axis=1).max()).tolist()


@dataclass(frozen=True)
class Motion:
    mode: str = "idle"
    frequency: float = 1.0
    clockwise: bool = False
    amplitude: int = 30
    ratio: float = 1.0  # minor / major
    axis: float = 0.0
    translation: int = 30
    angle: float = 0.0
    overlay: int = 10  # percentage of AC redistributed within each pair
    pulse: int = 30
    coil: int = 0
    maximum: int = DEFAULT_LIMIT
    delta: int = MAX_DELTA
    ramp_up: float = 0.0
    ramp_down: float = 0.0
    period: float = DEFAULT_PERIOD
    shape: str = "xy_bipolar"
    gains: tuple = UNIT_GAINS

    @property
    def steering_pct(self):
        if self.mode != "rotate_translate":
            return 0
        return min(99, max(0, self.overlay))

    @property
    def pair_limit(self):
        # Reserve headroom before rotation, so steering never clips a sine peak.
        return max(0, self.maximum * 100 // (100 + self.steering_pct))

    @property
    def peak(self):
        return max(0, min(self.amplitude // 2, self.pair_limit))

    def effective_gains(self):
        """Cap each pair's AC amplitude independently."""
        if self.shape != "HeRMF":
            return UNIT_GAINS
        if not self.peak:
            return (0.0,) * 3
        limit = self.pair_limit / self.peak
        return tuple(min(limit, max(0, g)) for g in self.gains)


def rotation_vector(phase, ratio, axis):
    # Compress perpendicular to the major axis in a fixed lab frame. At
    # ratio=1 the axis has no effect, including during live mode changes.
    a = math.radians(axis)
    u = math.cos(phase - a)
    v = ratio * math.sin(phase - a)
    return (u * math.cos(a) - v * math.sin(a),
            u * math.sin(a) + v * math.cos(a))


def xy_currents(m, phase):
    """Signed, zero-mean rotation in the reference model's XY plane."""
    if m.shape not in ("xy_bipolar", "ellipse", "HeRMF"):
        raise ValueError(f"Unsupported rotation shape: {m.shape}")
    peak = m.peak
    if not peak:
        return ZERO
    if m.shape == "ellipse" and m.ratio != 1:
        x, y = rotation_vector(phase, m.ratio, m.axis)
    else:
        x, y = math.cos(phase), math.sin(phase)
    raw = [peak * (a*x + b*y) for a, b in _XY_WEIGHTS]
    ac = [round(v) for v in raw]
    # Balance before changing gains. Rebalancing afterwards would undo the
    # requested asymmetry and leak a CP change into the other two pairs.
    residual = sum(ac)
    if residual:
        i = min(range(3), key=lambda j: (raw[j] - ac[j]) * residual)
        ac[i] -= residual
    if m.shape == "HeRMF":
        for pair, gain in zip(COIL_PAIRS, m.effective_gains()):
            i = min(pair)  # CP1, CP2, CP3 correspond to rows 0, 2, 1.
            if gain != 1:
                ac[i] = round(raw[i] * gain)

    if not m.steering_pct:
        return tuple(ac) + tuple(-v for v in ac)

    # The first three coils pull opposite to their XY field directions.
    # Add the same AC term to both members: (v+d, -v+d). This keeps the
    # differential field, biases the gradient and introduces no DC current.
    phi = math.radians(m.angle)
    dx, dy = math.cos(phi), math.sin(phi)
    steer = []
    for v, (a, b) in zip(ac, _XY_WEIGHTS):
        d = round(-v * (m.steering_pct / 100) * (a*dx + b*dy))
        # At high percentages, rounding must not silence the weaker coil.
        bound = max(0, abs(v) - 1)
        steer.append(max(-bound, min(bound, d)))
    return (tuple(v + d for v, d in zip(ac, steer))
            + tuple(-v + d for v, d in zip(ac, steer)))


def limit_step(previous, target, maximum, delta, scale=1.0):
    """Clamp positive and negative ramps, including a live limit reduction."""
    return tuple(max(-maximum, min(maximum, last + delta, max(last - delta, round(v * scale))))
                 for last, v in zip(previous, target))


def target_currents(m, phase):
    if m.mode == "pulse":
        return tuple(min(m.pulse, m.maximum) if i == m.coil else 0 for i in range(6))
    if m.mode in ROTATION_MODES:
        return xy_currents(m, phase)
    if m.mode != "translate":
        return ZERO

    # Standalone translation retains its existing three-coil mapping.
    peak = min(m.translation, m.maximum)
    if peak <= 0:
        return ZERO
    indices = (0, 2, 4)
    phi = math.radians(m.angle)
    x, y = math.cos(phi), math.sin(phi)
    projections = [x * dx + y * dy for dx, dy in DIRECTIONS]
    low = min(projections[i] for i in indices)
    span = max(projections[i] for i in indices) - low
    return tuple(round(peak * (p - low) / span) if i in indices else 0
                 for i, p in enumerate(projections))


def encode(currents):
    """Fixed STM32 format used by magnetic_dipole_pid.build_command, including zero."""
    if len(currents) != 6:
        raise ValueError("Expected six channels a0 through a5")
    values = [max(-CMD_MAX, min(CMD_MAX, int(round(v)))) for v in currents]
    frame = (",".join(f"a{i}:{v:+03d}" for i, v in enumerate(values)) + "\r\n").encode("ascii")
    if len(frame) != FRAME_BYTES:
        raise ValueError("Invalid STM32 frame length")
    return frame


class Controller:
    """One periodic writer. All writes, including stop and disconnect, share a lock."""

    def __init__(self):
        self._lock = threading.Lock()
        self._active = threading.Event()
        self._closed = False
        self._port = None
        self._error = None
        self._motion = Motion()
        self._last = ZERO
        self._rate = 0.0
        self._recorder = None
        self._thread = threading.Thread(target=self._run, name="swarm-serial", daemon=True)
        self._thread.start()

    def status(self):
        with self._lock:
            return self._motion.mode, self._last, self._rate, self._port is not None, self._error

    def _event(self, event):
        # Only enqueue immutable snapshots while holding the controller lock.
        if self._recorder is not None:
            self._recorder.capture(event, self._motion, self._last, self._rate,
                                   self._port is not None, self._error)

    def begin_recording(self, recorder):
        with self._lock:
            self._recorder = recorder
            self._event("record_start")

    def video_frame(self):
        with self._lock:
            self._event("frame")
            return self._motion, self._error

    def end_recording(self):
        with self._lock:
            self._event("record_stop")
            self._recorder = None

    def connect(self, port):
        with self._lock:
            self._stop()
            self._disconnect()
            self._port = port
            self._error = None
            self._event("connect")
            self._write(ZERO)

    def disconnect(self):
        with self._lock:
            self._stop()
            self._disconnect()
            self._event("disconnect")

    def _disconnect(self):
        port, self._port = self._port, None
        if port is not None:
            try:
                port.close()
            except Exception as exc:
                self._error = f"串口关闭失败：{exc}"

    def set_motion(self, m, *, start=False, event="settings"):
        with self._lock:
            if self._closed or self._error:
                return
            # Keep telemetry identical to wire values even for non-GUI callers.
            m = replace(m, maximum=max(0, min(m.maximum, CMD_MAX)),
                        delta=max(1, min(m.delta, MAX_DELTA)))
            if start:
                now = time.perf_counter()
                self._start = self._previous = self._rate_start = now
                self._count = self._rate = self._phase = 0
                self._active.set()
            elif self._motion.mode == "ramp_stop":
                # Keep the original stop deadline and honor a lowered ceiling.
                if m.maximum < self._motion.maximum:
                    self._motion = replace(self._motion, maximum=m.maximum)
                    self._event(event)
                return
            elif self._motion.mode != m.mode:
                # A delayed widget change must never restart stopped output.
                return
            elif self._motion == m and event == "settings":
                return
            elif self._motion.shape != m.shape:
                event = "shape_change"
            elif self._motion.gains != m.gains and event == "settings":
                event = "gain_change"
            self._motion = m
            self._event("start" if start else event)

    def stop(self, *, immediate=True, event="stop"):
        with self._lock:
            m = self._motion
            self._event(event)
            if not immediate and m.mode not in ("idle", "ramp_stop") and m.ramp_down > 0:
                self._start = time.perf_counter()
                self._ramp_from = self._last
                self._motion = replace(m, mode="ramp_stop")
                self._event("ramp_stop")
            else:
                self._stop()

    def _stop(self):
        self._motion = replace(self._motion, mode="idle")
        self._active.clear()
        self._rate = 0.0
        self._write(ZERO)

    def _write(self, currents):
        if self._port is not None:
            frame = encode(currents)
            try:
                if self._port.write(frame) != len(frame):
                    raise IOError("串口写入不完整")
            except Exception as exc:
                self._error = f"写入失败：{exc}。无法确认归零，请检查驱动器"
                self._disconnect()
                self._active.clear()
                self._event("serial_error")
                self._motion = replace(self._motion, mode="idle")
                self._rate = 0.0
                return
        self._last = currents
        self._event("command" if self._port is not None else "preview")

    def _tick(self, now):
        m = self._motion
        elapsed = now - self._start
        if m.mode == "ramp_stop":
            if elapsed >= m.ramp_down:
                self._stop()
                self._event("ramp_done")
                return
            currents = tuple(max(-m.maximum, min(m.maximum, round(v * (1 - elapsed / m.ramp_down))))
                             for v in self._ramp_from)
        else:
            sign = -1 if m.clockwise else 1
            step = sign * math.tau * m.frequency * (now - self._previous)
            self._phase = (self._phase + step) % math.tau
            self._previous = now
            target = target_currents(m, self._phase)
            scale = elapsed / m.ramp_up if elapsed < m.ramp_up else 1.0
            currents = limit_step(self._last, target, m.maximum, m.delta, scale)
        self._write(currents)
        if self._port is not None:
            completed = time.perf_counter()
            self._count += 1
            if completed - self._rate_start >= 1:
                self._rate = self._count / (completed - self._rate_start)
                self._count = 0
                self._rate_start = completed

    def _run(self):
        while self._active.wait():
            deadline = time.perf_counter()
            while self._active.is_set():
                with self._lock:
                    if self._closed:
                        return
                    if not self._active.is_set():
                        break
                    period = self._motion.period
                    try:
                        self._tick(time.perf_counter())
                    except Exception as exc:
                        self._error = f"控制异常：{exc}"
                        self._event("control_error")
                        self._stop()
                        self._disconnect()
                # Absolute deadlines avoid accumulating write time. Skip missed
                # slots instead of queuing stale waveforms after a slow write.
                deadline += period
                now = time.perf_counter()
                if now >= deadline:
                    deadline += (1 + int((now - deadline) / period)) * period
                time.sleep(deadline - now)

    def close(self):
        with self._lock:
            self._event("close")
            self._stop()
            self._disconnect()
            self._closed = True
            self._active.set()
        self._thread.join()
