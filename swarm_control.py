"""Six-channel command generation and serial timing, independent of Qt."""
from dataclasses import dataclass, replace
from functools import lru_cache
import math
import threading
import time

import numpy as np

import paper_control
from paper_control import COIL_PAIRS, PAPER_SHAPES
import static_translation


ZERO = (0,) * 6
BAUD_RATE = 115200
CMD_MAX = 99
DEFAULT_LIMIT = 50
MAX_DELTA = 9
DEFAULT_PERIOD = 0.033
FRAME_BYTES = 43
# A single lost frame must not be the only opportunity to request zero.
# Stop after a finite burst so an idle link can still time out at the board.
STOP_FRAMES = 3
STOP_INTERVAL = 0.033
DRAIN_TIMEOUT = 0.050
BOARD_RESET = b"!OCTO:RESET\r\n"
BOOT_OFF = b"!OCTO:BOOT:SW:OFF\r\n"
RESET_TIMEOUT = 1.0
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
_XY_MAGNITUDES = tuple(math.hypot(a, b) for a, b in _XY_WEIGHTS) * 2
_PAPER_OFFSETS = paper_control.phase_offsets(_XY_WEIGHTS)

# Model-center derivatives dBz/dx and dBz/dy, in T/(m·A), for +1 A
# in both members of each opposite pair. Same model and order as above.
_PAIR_BZ_GRADIENT = np.array([
    [0.5008039389, -0.0000380457, -0.5008325333],
    [-0.2891853237, 0.5783156637, -0.2891379001],
])
_TRANSLATION_GRADIENT_COEFF = np.linalg.pinv(_PAIR_BZ_GRADIENT)
_TRANSLATION_BIAS = np.linalg.solve(_PAIR_RESPONSE, [0.0, 0.0, 1.0])
_TRANSLATION_BIAS /= np.linalg.norm(_TRANSLATION_BIAS)


@dataclass(frozen=True)
class ZCompensation:
    enabled: bool = True
    upward: bool = True
    percent: int = 0

    @property
    def signed_pct(self):
        pct = min(99, max(0, self.percent)) if self.enabled else 0
        return pct if self.upward else -pct

    def offset(self, v):
        # Keep both members bipolar even at small integer amplitudes.
        bound = max(0, abs(v) - 1)
        return max(-bound, min(bound, round(v * self.signed_pct / 100)))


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
    static_overlay_pct: int = 0
    z: ZCompensation = ZCompensation()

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
        if self.shape in PAPER_SHAPES:
            # The paper mode applies the ceiling once to the full CP triple.
            return max(0, self.amplitude // 2)
        return max(0, min(self.amplitude // 2, self.pair_limit))

    def effective_gains(self):
        """Legacy HeRMF caps individual pairs. Paper mode scales all three."""
        if self.shape in PAPER_SHAPES:
            return paper_control.effective_gains(self.peak, self.maximum, self.gains)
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


def translation_currents(m):
    """Static magnetization along +Z and signed in-plane pull at the model center."""
    strength = min(m.translation, m.maximum)
    if strength <= 0:
        return ZERO
    angle = math.radians(m.angle)
    gradient = _TRANSLATION_GRADIENT_COEFF @ [math.cos(angle), math.sin(angle)]
    gradient /= np.linalg.norm(gradient)
    # Split the command's L2 budget evenly between magnetization and gradient.
    # Only the common component reverses when the requested pull reverses.
    bias = _TRANSLATION_BIAS
    currents = np.concatenate((bias + gradient, -bias + gradient)) * (strength / 2)
    return tuple(round(value) for value in currents)


@dataclass(frozen=True)
class StaticOverlayPlan:
    dc: tuple
    rotation_peak: int
    raw_peak: float
    scale: float


@lru_cache(maxsize=128)
def static_overlay_plan(m):
    """For each channel the full-cycle peak is |DC| plus the AC magnitude."""
    ratio = m.static_overlay_pct / 100
    dc = tuple(value * ratio for value in static_translation.PRESETS[m.angle])
    rotation_peak = max(0, m.amplitude // 2)
    raw_peak = max(abs(offset) + rotation_peak * mag
                   for offset, mag in zip(dc, _XY_MAGNITUDES))
    scale = min(1.0, m.maximum / raw_peak) if raw_peak else 1.0
    return StaticOverlayPlan(dc, rotation_peak, raw_peak, scale)


def static_overlay_currents(m, phase):
    if not m.static_overlay_pct:
        # Preserve the exact circular output, including its balanced quantization.
        return xy_currents(m, phase)
    plan = static_overlay_plan(m)
    x, y = math.cos(phase), math.sin(phase)
    ac = tuple(plan.rotation_peak * (a*x + b*y) for a, b in _XY_WEIGHTS)
    ac += tuple(-value for value in ac)
    return tuple(round((oscillation + offset) * plan.scale)
                 for oscillation, offset in zip(ac, plan.dc))


@lru_cache(maxsize=128)
def z_scale(m):
    """One factor per revolution, applied after the original CP limits."""
    if m.mode not in ("rotate", "paper") or not m.z.signed_pct:
        return 1.0
    peak = round(m.peak * max(m.effective_gains()))
    if not peak:
        return 1.0
    # Find the largest integer v for which both |v ± d| fit, including rounding.
    limit = max(0, min(peak, m.maximum))
    while limit and limit + abs(m.z.offset(limit)) > m.maximum:
        limit -= 1
    return limit / peak


def apply_z(m, currents):
    if m.mode not in ("rotate", "paper") or not m.z.signed_pct:
        return currents
    scale = z_scale(m)
    # Always reference a0/a1/a2, including CP3 whose label lists a4 first.
    result = [0] * 6
    for i in range(3):
        v = round(currents[i] * scale)
        d = m.z.offset(v)
        result[i], result[i + 3] = v + d, -v + d
    return tuple(result)


def target_currents(m, phase):
    if m.mode == "rotate_static":
        return static_overlay_currents(m, phase)
    if m.mode == "static_translate":
        return static_translation.commands(m.angle, m.maximum)
    if m.mode == "paper":
        if m.shape not in PAPER_SHAPES:
            raise ValueError("Expected paper RMF or HeRMF")
        ac = paper_control.currents(phase, _PAPER_OFFSETS, m.peak, m.effective_gains())
        return apply_z(m, ac)
    if m.mode == "pulse":
        return tuple(min(m.pulse, m.maximum) if i == m.coil else 0 for i in range(6))
    if m.mode in ROTATION_MODES:
        return apply_z(m, xy_currents(m, phase))
    if m.mode == "translate":
        return translation_currents(m)
    return ZERO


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
        self._reset_deadline = None
        self._reset_reply = b""
        self._latched = False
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

    @property
    def latched(self):
        with self._lock:
            return self._latched

    def stop_and_reset_board(self):
        """One explicit board reset, never triggered by an ordinary zero frame."""
        with self._lock:
            if self._closed or self._reset_deadline is not None:
                return False
            self._latched = True
            self._event("board_reset_requested")
            self._stop()
            if self._port is None or self._error:
                return False
            try:
                # Discard old echo data and any stale boot banner.
                self._port.reset_input_buffer()
                if self._port.write(BOARD_RESET) != len(BOARD_RESET):
                    raise IOError("复位指令写入不完整")
                self._reset_reply = b""
                self._reset_deadline = time.perf_counter() + RESET_TIMEOUT
                self._event("board_reset_sent")
                return True
            except Exception as exc:
                self._reset_failed(exc)
                return False

    def _reset_failed(self, exc):
        self._reset_deadline = None
        self._error = f"STM32 复位未确认：{exc}。输出未知，请独立断电"
        self._event("board_reset_failed")
        self._disconnect()

    def poll_board_reset(self):
        """Read only queued bytes. The regular GUI timer calls this while locked out."""
        with self._lock:
            if self._reset_deadline is None:
                return None
            try:
                size = min(512, self._port.in_waiting)
                if size:
                    self._reset_reply += self._port.read(size)
                    if BOOT_OFF in self._reset_reply:
                        self._reset_deadline = None
                        self._event("board_boot_off")
                        # The new firmware requires a zero handshake after boot.
                        self._write(ZERO)
                        return "booted"
                    self._reset_reply = self._reset_reply[-len(BOOT_OFF):]
                if time.perf_counter() >= self._reset_deadline:
                    raise TimeoutError("未收到重启回执，请核对固件和串口")
                return "waiting"
            except Exception as exc:
                self._reset_failed(exc)
                return "failed"

    def reset_stop(self):
        """Clear only the host interlock. Never start a motion or clear an I/O fault."""
        with self._lock:
            if (self._closed or self._error or self._reset_deadline is not None
                    or self._motion.mode != "idle" or not self._latched):
                return False
            self._latched = False
            self._event("stop_reset")
            return True

    def _event(self, event, *, error=None, text_overlay=None):
        # Only enqueue immutable snapshots while holding the controller lock.
        if self._recorder is not None:
            self._recorder.capture(event, self._motion, self._last, self._rate,
                                   self._port is not None, error or self._error, text_overlay=text_overlay)

    def begin_recording(self, recorder):
        with self._lock:
            self._recorder = recorder
            self._event("record_start")

    def video_frame(self, *, text_overlay=True):
        with self._lock:
            self._event("frame", text_overlay=text_overlay)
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
            try:
                self._write(ZERO)
            except Exception as exc:
                self._stop(fault=str(exc) or type(exc).__name__)

    def disconnect(self):
        with self._lock:
            self._stop()
            self._disconnect()
            self._event("disconnect")

    def _disconnect(self):
        if self._reset_deadline is not None:
            self._event("board_reset_interrupted")
            self._reset_deadline = None
        port, self._port = self._port, None
        if port is not None:
            try:
                port.close()
            except Exception as exc:
                self._error = f"串口关闭失败：{exc}"

    def set_motion(self, m, *, start=False, event="settings"):
        with self._lock:
            if self._closed or self._error or self._latched:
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
            elif self._motion.shape != m.shape and event == "settings":
                event = "shape_change"
            elif self._motion.gains != m.gains and event == "settings":
                event = "gain_change"
            elif self._motion.z != m.z and event == "settings":
                event = "z_change"
            self._motion = m
            self._event("start" if start else event)

    def stop(self, *, immediate=True, event="stop"):
        with self._lock:
            if event == "emergency_stop":
                self._latched = True
                immediate = True
            m = self._motion
            self._event(event)
            if not immediate and m.mode not in ("idle", "ramp_stop") and m.ramp_down > 0:
                self._start = time.perf_counter()
                self._ramp_from = self._last
                self._motion = replace(m, mode="ramp_stop")
                self._event("ramp_stop")
            else:
                self._stop()

    def _stop(self, *, fault=None):
        """Called with the writer lock held. No pending motion survives this point."""
        self._active.clear()
        self._motion = replace(self._motion, mode="idle")
        self._rate = 0.0
        if fault:
            self._latched = True
            self._event("serial_error", error=fault)
        if self._port is None:
            if not fault and not self._error:
                self._write(ZERO)  # offline preview only
        else:
            # First frame immediately, then separated retries even on a short
            # write. Do not purge a partially transmitted 43-byte command.
            for attempt in range(STOP_FRAMES):
                if attempt:
                    time.sleep(STOP_INTERVAL)
                try:
                    self._write(ZERO)
                except Exception as exc:
                    self._latched = True
                    fault = fault or str(exc) or type(exc).__name__
                    self._event("zero_write_error", error=str(exc) or type(exc).__name__)
            try:
                # pySerial.flush() on Windows can wait indefinitely. An empty
                # host queue is still NOT a board acknowledgement.
                deadline = time.perf_counter() + DRAIN_TIMEOUT
                while self._port.out_waiting:
                    if time.perf_counter() >= deadline:
                        raise TimeoutError("归零时主机发送队列未排空")
                    time.sleep(0.001)
            except Exception as exc:
                fault = fault or str(exc) or type(exc).__name__
                self._event("zero_drain_error", error=str(exc) or type(exc).__name__)
        if fault:
            self._latched = True
            self._error = f"控制故障：{fault}。输出未知，请独立断电"
            self._event("stop_fault")
            self._disconnect()
        elif self._port is not None:
            self._event("zero_sent_unconfirmed")

    def _write(self, currents):
        if self._port is not None:
            if any(currents):
                if self._latched:
                    raise RuntimeError("急停锁定，禁止非零指令")
                if self._port.out_waiting > FRAME_BYTES:
                    raise IOError("主机串口发送积压")
            frame = encode(currents)
            if self._port.write(frame) != len(frame):
                raise IOError("串口写入不完整")
        self._last = currents
        self._event("command" if self._port is not None else "preview")

    def _tick(self, now):
        m = self._motion
        elapsed = now - self._start
        if m.mode == "ramp_stop":
            if elapsed >= m.ramp_down:
                self._stop()
                if not self._error:
                    self._event("ramp_done")
                return
            currents = tuple(max(-m.maximum, min(m.maximum, round(v * (1 - elapsed / m.ramp_down))))
                             for v in self._ramp_from)
        else:
            if m.mode != "static_translate":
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
                        self._stop(fault=str(exc) or type(exc).__name__)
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
