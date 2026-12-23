"""Offline tests. No hardware, camera or live serial ports are opened."""
import csv
from dataclasses import replace
import math
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import time
import unittest
from unittest.mock import Mock, patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
import cv2
import numpy as np
from PySide6.QtWidgets import QApplication, QPushButton
from micro_swarm_manual_control_gui import MicroClusterManualControlGUI
from static_translation import PRESETS
from swarm_control import (BOARD_RESET, BOOT_OFF, CENTER_MT_PER_A, Motion, STOP_FRAMES, ZERO,
                           _PAIR_BZ_GRADIENT, encode, limit_step, rotation_vector,
                           static_overlay_plan, target_currents, ZCompensation, z_scale)


class FakePort:
    def __init__(self):
        self.frames = []
        self.closed = False
        self.short_write = False
        self.out_waiting = 0
        self.reply = b""

    @property
    def in_waiting(self):
        return len(self.reply)

    def reset_input_buffer(self):
        self.reply = b""

    def read(self, n):
        result, self.reply = self.reply[:n], self.reply[n:]
        return result

    def write(self, frame):
        if self.closed:
            raise OSError("port closed")
        self.frames.append(frame)
        return len(frame) - int(self.short_write)

    def close(self):
        self.closed = True


class WaveformTests(unittest.TestCase):
    def test_default_is_xy_bipolar(self):
        ac = Motion(mode="rotate")
        self.assertEqual(ac.shape, "xy_bipolar")
        for deg in range(360):
            a = math.radians(deg)
            cmd = np.array(target_currents(ac, a))
            self.assertTrue(np.all(cmd[:3] == -cmd[3:]))
            self.assertEqual(sum(cmd[:3]), 0)
            self.assertLessEqual(abs(cmd).max(), 15)
            b = cmd @ CENTER_MT_PER_A * (2 / 99)
            self.assertLess(abs(b[2]), 0.001)
            self.assertLess(np.linalg.norm(b[:2] - 8.583 * np.array([math.cos(a), math.sin(a)])), 0.45)

    def test_removed_shapes_do_not_drive(self):
        for shape in ("circle", "xy_offset", "unknown"):
            with self.assertRaises(ValueError):
                target_currents(Motion(mode="rotate", shape=shape), 0)

    def test_signed_limit_and_xy_extremes(self):
        self.assertEqual(limit_step((-30, 30), (-40, 40), 12, 9), (-12, 12))
        self.assertEqual(limit_step((-15, 15), (15, -15), 50, 9), (-6, 6))
        for shape in ("xy_bipolar", "ellipse", "HeRMF"):
            for maximum in (0, 1, 5, 20, 50, 99):
                for amplitude in (0, 1, 3, 30, 99):
                    m = Motion(mode="rotate", shape=shape, maximum=maximum,
                               amplitude=amplitude, ratio=0.35, axis=30, gains=(0, 0.8, 3))
                    for i in range(120):
                        u = target_currents(m, math.tau*i/120)
                        self.assertLessEqual(max(u), maximum)
                        self.assertGreaterEqual(min(u), -maximum)
                        self.assertEqual(u[:3], tuple(-v for v in u[3:]))

    def test_hermf_unity_equals_circle_and_ignores_ellipse(self):
        circular = Motion(mode="rotate")
        hermf = Motion(mode="rotate", shape="HeRMF", ratio=0.4, axis=67)
        for i in range(360):
            phase = math.radians(i)
            self.assertEqual(target_currents(circular, phase), target_currents(hermf, phase))

    def test_independent_pairs_preserve_phase_and_other_channels(self):
        for k, pair in enumerate(((0, 3), (2, 5), (4, 1))):
            gains = [1.0, 1.0, 1.0]
            gains[k] = 1.2
            m = Motion(mode="rotate", shape="HeRMF", gains=tuple(gains))
            for i in range(100):
                phase = math.tau * i / 100
                ref = target_currents(Motion(mode="rotate"), phase)
                out = target_currents(m, phase)
                for ch, value in enumerate(out):
                    if ch in pair:
                        self.assertAlmostEqual(value, 1.2 * ref[ch], delta=1.4)
                    else:
                        self.assertEqual(value, ref[ch])
                self.assertEqual(out[pair[0]], -out[pair[1]])

    def test_hermf_headroom(self):
        m = Motion(mode="rotate", shape="HeRMF", gains=(2, 0, 1))
        self.assertEqual(m.effective_gains(), (2, 0, 1))
        for i in range(100):
            values = target_currents(m, i / 10)
            self.assertEqual((values[2], values[5]), (0, 0))
            self.assertTrue(all(abs(v) <= 30 for v in values))
        m = replace(m, gains=(3, 2, 1), maximum=18)
        self.assertEqual(m.effective_gains(), (1.2, 1.2, 1))
        self.assertTrue(all(abs(v) <= 18 for i in range(100) for v in target_currents(m, i)))
        self.assertEqual(target_currents(replace(m, gains=(0, 0, 0)), 0), ZERO)

    def test_all_rotations_reversing_half_cycle_and_steering(self):
        for shape in ("xy_bipolar", "ellipse", "HeRMF"):
            pure = Motion(mode="rotate", shape=shape, ratio=0.45, axis=37,
                          gains=(1.5, 0.7, 1.0))
            for angle in (0, 90, 180, 270):
                combo = replace(pure, mode="rotate_translate", angle=angle, overlay=35)
                samples = []
                for i in range(180):
                    phase = math.radians(i)
                    base = target_currents(pure, phase)
                    self.assertEqual(target_currents(replace(combo, overlay=0), phase), base)
                    cmd = target_currents(combo, phase)
                    samples.append(cmd)
                    self.assertEqual(tuple(x-y for x, y in zip(cmd[:3], cmd[3:])),
                                     tuple(2*x for x in base[:3]))
                    for m in (pure, combo):
                        self.assertEqual(target_currents(m, phase + math.pi),
                                         tuple(-v for v in target_currents(m, phase)))
                self.assertTrue(any(sum(row[:3]) != -sum(row[3:]) for row in samples))
                self.assertEqual(target_currents(replace(combo, amplitude=0), 0), ZERO)

    def test_combined_limits(self):
        for maximum in (0, 1, 18, 50, 99):
            for pct in (0, 10, 75, 99):
                m = Motion(mode="rotate_translate", shape="HeRMF", gains=(0, 3, 1),
                           maximum=maximum, overlay=pct, amplitude=99, angle=90)
                for i in range(120):
                    cmd = target_currents(m, i / 10)
                    self.assertEqual((cmd[0], cmd[3]), (0, 0))
                    self.assertLessEqual(max(map(abs, cmd)), maximum)

    def test_frame(self):
        self.assertEqual(encode(ZERO), b"a0:+00,a1:+00,a2:+00,a3:+00,a4:+00,a5:+00\r\n")
        self.assertEqual(encode((30, -45, 60, -75, 90, -10)),
                         b"a0:+30,a1:-45,a2:+60,a3:-75,a4:+90,a5:-10\r\n")
        self.assertEqual(encode((0, 3, -2, 30, -100, 100)),
                         b"a0:+00,a1:+03,a2:-02,a3:+30,a4:-99,a5:+99\r\n")
        for size in (5, 7):
            with self.assertRaises(ValueError):
                encode([0]*size)

    def test_axis_and_ratio(self):
        for angle in (0, 30, 90, 135, 180):
            a = math.radians(angle)
            for phase in (a, a + math.pi / 2, a + math.pi):
                x, y = rotation_vector(phase, 1, angle)
                self.assertAlmostEqual(x, math.cos(phase))
                self.assertAlmostEqual(y, math.sin(phase))
                m = Motion(mode="rotate", shape="ellipse", ratio=0.6, axis=angle)
                currents = target_currents(m, phase)
                x, y, z = np.array(currents) @ CENTER_MT_PER_A * (2/99)
                self.assertLess(abs(z), 0.001)
                self.assertAlmostEqual(x * math.cos(a) + y * math.sin(a),
                                       8.583 * math.cos(phase - a), delta=0.45)
                self.assertAlmostEqual(y * math.cos(a) - x * math.sin(a),
                                       8.583 * 0.6 * math.sin(phase - a), delta=0.45)
                self.assertEqual(target_currents(replace(m, ratio=1), phase),
                                 target_currents(Motion(mode="rotate"), phase))

    def test_10hz_at_200_updates_per_second(self):
        for ratio in (1, 0.7):
            m = Motion(mode="rotate", shape="ellipse", frequency=10, period=0.005, ratio=ratio, axis=35)
            frames = [target_currents(m, i * math.tau * m.frequency * m.period) for i in range(21)]
            self.assertTrue(all(-15 <= v <= 15 for frame in frames for v in frame))
            self.assertLessEqual(max(abs(x-y) for a, b in zip(frames, frames[1:])
                                     for x, y in zip(a, b)), m.delta)

    def test_signed_translation_pull_reverses_with_fixed_bias(self):
        m = Motion(mode="translate", translation=30)
        for angle in range(0, 180, 15):
            forward = np.array(target_currents(replace(m, angle=angle), 0))
            reverse = np.array(target_currents(replace(m, angle=angle+180), 0))
            self.assertLess(min(forward), 0)
            self.assertGreater(max(forward), 0)
            self.assertTrue(np.array_equal(forward[:3] - forward[3:],
                                           reverse[:3] - reverse[3:]))
            self.assertTrue(np.array_equal(forward[:3] + forward[3:],
                                           -(reverse[:3] + reverse[3:])))
            gradient = _PAIR_BZ_GRADIENT @ ((forward[:3] + forward[3:]) / 2)
            theta = math.radians(angle)
            projected = gradient @ [math.cos(theta), math.sin(theta)]
            self.assertGreater(projected / np.linalg.norm(gradient), math.cos(math.radians(5)))
        self.assertEqual(target_currents(replace(m, translation=0), 0), ZERO)

    def test_other_modes_and_limits(self):
        self.assertEqual(target_currents(Motion(mode="pulse", coil=3, maximum=12), 0),
                         (0, 0, 0, 12, 0, 0))
        for mode in ("rotate", "rotate_translate", "translate"):
            m = Motion(mode=mode, amplitude=80, maximum=18)
            for i in range(90):
                self.assertTrue(all(abs(v) <= 18 for v in target_currents(m, i / 10)))


class StaticOverlayTests(unittest.TestCase):
    def test_zero_percent_matches_circular_rotation_and_reaches_99(self):
        base = Motion(mode="rotate", amplitude=198, maximum=99)
        overlay = replace(base, mode="rotate_static", angle=90)
        greatest = 0
        for degree in range(360):
            phase = math.radians(degree)
            result = target_currents(overlay, phase)
            self.assertEqual(result, target_currents(base, phase))
            greatest = max(greatest, max(map(abs, result)))
        self.assertEqual(greatest, 99)

    def test_full_cycle_scaling_preserves_static_and_rotating_components(self):
        for angle, preset in PRESETS.items():
            for maximum, amplitude, pct in ((50, 36, 100), (99, 198, 60), (99, 36, 25),
                                             (50, 0, 100), (0, 36, 100)):
                motion = Motion(mode="rotate_static", angle=angle, maximum=maximum,
                                amplitude=amplitude, static_overlay_pct=pct)
                plan = static_overlay_plan(motion)
                if angle == 90 and (maximum, amplitude, pct) == (50, 36, 100):
                    self.assertAlmostEqual(plan.raw_peak, 64, delta=0.001)
                    self.assertAlmostEqual(plan.scale, 50 / 64, delta=0.00001)
                midpoint = plan.scale * pct / 100 * np.array(preset)
                for degree in range(0, 180, 2):
                    phase = math.radians(degree)
                    a = np.array(target_currents(motion, phase))
                    b = np.array(target_currents(motion, phase + math.pi))
                    self.assertLessEqual(max(np.max(np.abs(a)), np.max(np.abs(b))), maximum)
                    np.testing.assert_allclose((a + b) / 2, midpoint, atol=0.5)


class PaperControlTests(unittest.TestCase):
    def test_paper_rotation_phase_and_bipolar_pairs(self):
        m = Motion(mode="paper", shape="paper_rmf", amplitude=36)
        for deg in range(360):
            phi = math.radians(deg)
            cmd = target_currents(m, phi)
            self.assertEqual(cmd[:3], tuple(-v for v in cmd[3:]))
            self.assertEqual(cmd, tuple(-v for v in target_currents(m, phi + math.pi)))
            # Check the local field direction independently of the drive phases.
            field = np.array(cmd) @ CENTER_MT_PER_A
            np.testing.assert_allclose(field / np.linalg.norm(field),
                                       (math.cos(phi), math.sin(phi), 0), atol=0.04)

    def test_paper_full_amplitude_respects_shared_channel_ceiling(self):
        m = Motion(mode="paper", shape="paper_rmf", amplitude=198, maximum=99)
        for limit in (50, 99):
            limited = replace(m, maximum=limit)
            phases = (math.radians(deg) for deg in range(360))
            self.assertEqual(max(abs(v) for phase in phases
                                 for v in target_currents(limited, phase)), limit)

    def test_paper_boost_targets_only_selected_pair(self):
        m = Motion(mode="paper", shape="paper_hermf", amplitude=36)
        for i, pair in enumerate(((0, 3), (2, 5), (4, 1))):
            for strength, peak in ((4, 24), (4.5, 27), (5, 30)):
                gains = tuple(strength / 3 if j == i else 1 for j in range(3))
                boosted = replace(m, gains=gains, angle=120, overlay=99, ratio=0.1)
                frames = [target_currents(boosted, math.radians(a)) for a in range(360)]
                self.assertEqual(np.max(np.abs(frames), axis=0).tolist(),
                                 [peak if j in pair else 18 for j in range(6)])
                for a, cmd in enumerate(frames):
                    base = target_currents(m, math.radians(a))
                    self.assertEqual(cmd[pair[0]], -cmd[pair[1]])
                    self.assertTrue(all(cmd[j] == base[j] for j in range(6) if j not in pair))

    def test_common_scaling_and_step_limit(self):
        m = Motion(mode="paper", shape="paper_hermf", amplitude=80, maximum=50,
                   gains=(1.5, 1, 1))
        np.testing.assert_allclose(m.effective_gains(), (1.25, 5/6, 5/6))
        for zero in (replace(m, maximum=0), replace(m, amplitude=1)):
            self.assertEqual(target_currents(zero, 0), ZERO)
        for maximum in (1, 17, 50, 99):
            motion = replace(m, maximum=maximum)
            previous = ZERO
            for i in range(100):
                t = target_currents(motion, i * 0.25)
                self.assertLessEqual(max(map(abs, t)), maximum)
                cmd = limit_step(previous, t, maximum, 9)
                self.assertTrue(all(abs(a-b) <= 9 for a, b in zip(previous, cmd)))
                previous = cmd


class ZCompensationTests(unittest.TestCase):
    def test_z_pair_orientation_and_original_waveforms(self):
        for mode, shape in (("rotate", "xy_bipolar"), ("rotate", "ellipse"),
                            ("rotate", "HeRMF"), ("paper", "paper_rmf"),
                            ("paper", "paper_hermf")):
            gains = (1, 1.3, 0.7) if "hermf" in shape.lower() else (1, 1, 1)
            base = Motion(mode=mode, shape=shape, amplitude=80, maximum=99,
                          ratio=0.6, axis=40, gains=gains)
            up = replace(base, z=ZCompensation(percent=20))
            down = replace(base, z=replace(up.z, upward=False))
            off = replace(base, z=replace(up.z, enabled=False))
            self.assertEqual(z_scale(up), 1)
            for angle in range(0, 360, 5):
                phase = math.radians(angle)
                original = target_currents(base, phase)
                self.assertEqual(target_currents(off, phase), original)
                a, b = target_currents(up, phase), target_currents(down, phase)
                for i, v in enumerate(original[:3]):
                    d = round(v * 0.2)
                    self.assertEqual((a[i], a[i+3]), (v+d, -v+d))
                    self.assertEqual((b[i], b[i+3]), (v-d, -v-d))

    def test_full_cycle_z_headroom_and_reversal(self):
        for mode, shape in (("rotate", "xy_bipolar"), ("rotate", "HeRMF"),
                            ("paper", "paper_hermf")):
            for maximum in (0, 1, 17, 50, 99):
                m = Motion(mode=mode, shape=shape, amplitude=198, maximum=maximum,
                           gains=(2, 0.8, 0), z=ZCompensation(percent=99))
                off = replace(m, z=ZCompensation())
                scale = z_scale(m)
                if maximum > 1:
                    self.assertLess(scale, 1)
                for angle in range(180):
                    phase = math.radians(angle)
                    ac = target_currents(off, phase)
                    out = target_currents(m, phase)
                    self.assertLessEqual(max(map(abs, out)), maximum)
                    for i in range(3):
                        self.assertEqual(out[i]-out[i+3], 2*round(ac[i]*scale))
                        self.assertTrue(out[i]*out[i+3] < 0 or out[i] == out[i+3] == 0)

    def test_z_isolated_from_other_modes(self):
        for mode in ("idle", "pulse", "translate", "static_translate", "rotate_static",
                     "rotate_translate", "ramp_stop"):
            base = Motion(mode=mode, static_overlay_pct=50, overlay=25)
            m = replace(base, z=ZCompensation(percent=55))
            self.assertEqual(z_scale(m), 1)
            self.assertEqual(target_currents(m, 0.5), target_currents(base, 0.5))


class InterfaceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        with patch("serial.tools.list_ports.comports", return_value=[]):
            self.w = MicroClusterManualControlGUI()
        self.addCleanup(self.w.close)
        self.w.port_combo.setCurrentText("COM_TEST")
        self.port = FakePort()
        with patch("serial.Serial", return_value=self.port):
            self.w.connect_serial()
        self.assertEqual(self.port.frames, [encode(ZERO)])

    def wait_for(self, condition):
        deadline = time.monotonic() + 1
        while not condition() and time.monotonic() < deadline:
            time.sleep(0.005)
        self.assertTrue(condition())

    def test_stm32_defaults_and_stop_frames(self):
        w = self.w
        self.assertEqual(w.rate_combo.currentData(), 0.033)
        self.assertEqual(w.max_current_spin.value(), 50)
        self.assertEqual(w.max_current_spin.maximum(), 99)
        self.assertEqual(w.max_delta_spin.maximum(), 9)
        zero = b"a0:+00,a1:+00,a2:+00,a3:+00,a4:+00,a5:+00\r\n"
        self.assertEqual(self.port.frames, [zero])
        w.start_pulse(3)
        self.wait_for(lambda: len(self.port.frames) >= 2)
        self.assertEqual(self.port.frames[1], b"a0:+00,a1:+00,a2:+00,a3:+09,a4:+00,a5:+00\r\n")
        w.emergency_stop()
        self.assertEqual(self.port.frames[-1], zero)
        self.assertTrue(w.controller.latched)
        w.reset_stop_button.click()
        w.set_rotate("CCW")
        self.wait_for(lambda: self.port.frames[-1] != zero)
        w.disconnect_serial()
        self.assertEqual(self.port.frames[-1], zero)
        self.assertTrue(all(len(frame) == 43 for frame in self.port.frames))

    def test_live_z_settings_log_and_stop(self):
        w = self.w
        path = self.start_video()
        for controls, start in ((w.rotation_z, w.set_rotate), (w.paper_z, w.set_paper)):
            self.assertEqual(controls.settings(), ZCompensation(percent=5))
            start("CW")
            start_time = w.controller._start
            controls.percent.setValue(25)
            self.assertEqual(w.controller._motion.z.signed_pct, 25)
            w.update_camera_frame()
            controls.direction.setCurrentIndex(1)
            self.assertEqual(w.controller._motion.z.signed_pct, -25)
            self.assertIn("Z -25%", w.get_recording_motion_text())
            w.update_camera_frame()
            controls.enable.click()
            self.assertEqual(w.controller._motion.z.signed_pct, 0)
            w.update_camera_frame()
            controls.enable.click()
            self.assertEqual(w.controller._motion.z.signed_pct, -25)
            self.assertEqual(w.controller._start, start_time)
            self.wait_for(lambda: self.port.frames[-1] != encode(ZERO))
            w.stop_all()
            self.assertEqual(self.port.frames[-STOP_FRAMES:], [encode(ZERO)] * STOP_FRAMES)
        w.set_rotate("CCW")
        before = w.controller._motion
        w.paper_z.percent.setValue(15)
        self.assertEqual(w.controller._motion, before)
        w.emergency_stop()
        count = len(self.port.frames)
        w.rotation_z.percent.setValue(40)
        w.set_paper("CCW")
        self.assertTrue(w.controller.latched)
        self.assertEqual(len(self.port.frames), count)
        self.assertEqual(self.port.frames[-STOP_FRAMES:], [encode(ZERO)] * STOP_FRAMES)
        w.stop_recording()
        with path.with_suffix(".csv").open(encoding="utf-8-sig") as f:
            rows = list(csv.DictReader(f))
        frames = [r for r in rows if r["kind"] == "frame"]
        self.assertEqual([(r["z_enabled"], r["z_direction"], r["z_pct"]) for r in frames],
                         [("1", "+Z", "25"), ("1", "-Z", "25"), ("0", "-Z", "25")] * 2)
        self.assertEqual(sum(r["event"] == "z_change" for r in rows), 8)
        self.assertTrue(all(r["z_scale"] == "1.0" for r in frames))

    def test_paper_tab_isolated_live_switch_and_interlock(self):
        w = self.w
        self.assertEqual(w.paper_amplitude.maximum(), 198)
        w.shape_combo.setCurrentIndex(w.shape_combo.findData("HeRMF"))
        w.gain_spins[1].setValue(1.6)
        w.move_overlay_spin.setValue(50)
        w.frequency_spin.setValue(2)
        w.paper_frequency.setValue(3)
        w.paper_pair.setCurrentIndex(2)
        w.apply_paper_preset(4.5)
        self.assertEqual(w.controller.status()[0], "idle")
        w.paper_cw.click()
        self.wait_for(lambda: self.port.frames[-1] != encode(ZERO))
        start = w.controller._start
        self.assertTrue(w.controller._motion.clockwise)
        self.assertEqual(w.controller._motion.gains, (1, 1, 1.5))
        self.assertEqual(w.controller._motion.overlay, 0)
        self.assertIn("3/3/4.5", w.get_recording_motion_text())
        w.paper_equal.click()
        self.assertEqual(w.controller._motion.shape, "paper_rmf")
        self.assertEqual(w.controller._start, start)
        w.apply_paper_preset(5)
        self.assertEqual(w.controller._start, start)
        self.assertEqual(w.controller._motion.frequency, 3)
        w.paper_cw.click()
        self.assertEqual(w.controller.status()[0], "idle")
        w.set_rotate_translate(90)
        legacy = w.controller._motion
        self.assertEqual(legacy.gains, (1, 1.6, 1))
        self.assertEqual((legacy.frequency, legacy.overlay), (2, 50))
        w.paper_equal.click()
        self.assertEqual(w.controller._motion, legacy)
        w.paper_ccw.click()
        w.emergency_stop()
        self.assertTrue(w.controller.latched)
        self.assertEqual(self.port.frames[-STOP_FRAMES:], [encode(ZERO)] * STOP_FRAMES)
        w.apply_paper_preset(4)
        w.set_paper("CW")
        self.assertEqual(w.controller.status()[0], "idle")

    def test_paper_recording_and_preset_atomicity(self):
        w = self.w
        path = self.start_video()
        w.paper_amplitude.setValue(80)
        w.paper_ccw.click()
        w.update_camera_frame()
        w.apply_paper_preset(4.5)
        self.assertIn("同比缩放", w.paper_note.text())
        w.update_camera_frame()
        w.paper_pair.setCurrentIndex(1)
        w.apply_paper_preset(4.5)
        w.update_camera_frame()
        w.stop_all()
        w.stop_recording()
        with path.with_suffix(".csv").open(encoding="utf-8-sig") as f:
            rows = list(csv.DictReader(f))
        frames = [r for r in rows if r["kind"] == "frame"]
        self.assertEqual([r["shape"] for r in frames], ["paper_rmf", "paper_hermf", "paper_hermf"])
        self.assertTrue(all(r["rotation_drive"] == "paper_cp" and r["overlay"] == "0"
                            for r in frames))
        presets = [r for r in rows if r["event"] == "paper_preset"]
        self.assertEqual([(r["cp1"], r["cp2"]) for r in presets], [("1.5", "1.0"), ("1.0", "1.5")])
        self.assertAlmostEqual(float(frames[1]["cp1_limited"]), 1.25)
        self.assertAlmostEqual(float(frames[1]["cp2_limited"]), 5/6)
        self.assertFalse(any(r["event"] == "gain_change" for r in rows))

    def test_static_translation_buttons_send_fixed_direction_and_stop(self):
        w = self.w
        i = w.motion_tabs.count() - 2
        self.assertEqual(w.motion_tabs.tabText(i - 1), "RMF")
        self.assertEqual(w.motion_tabs.tabText(i), "纯平动")
        buttons = {button.text(): button for button in w.motion_tabs.widget(i).findChildren(QPushButton)}
        self.assertEqual(self.port.frames, [encode(ZERO)])
        path = self.start_video()
        for label, preset in (("向右 +X", (-15, 13, 41, -40, -12, 16)),
                              ("向前 +Y", (27, -21, 27, 2, -46, 2)),
                              ("向后 −Y", (-2, 46, -2, -27, 21, -27)),
                              ("向左 −X", (42, 14, -14, 17, -11, -39))):
            frame = encode(preset)
            buttons[label].click()
            self.wait_for(lambda: self.port.frames[-2:] == [frame, frame])
            w.update_camera_frame()
        w.max_current_spin.setValue(21)
        limited = encode((21, 7, -7, 8, -6, -20))
        self.wait_for(lambda: self.port.frames[-2:] == [limited, limited])
        buttons["停止"].click()
        self.assertEqual(w.controller.status()[0], "idle")
        self.assertEqual(self.port.frames[-STOP_FRAMES:], [encode(ZERO)] * STOP_FRAMES)
        w.stop_recording()
        with path.with_suffix(".csv").open(encoding="utf-8-sig") as f:
            frames = [r for r in csv.DictReader(f) if r["kind"] == "frame"]
        self.assertEqual([r["direction"] for r in frames], ["+X", "+Y", "-Y", "-X"])
        self.assertTrue(all(r["mode"] == "static_translate" and r["frequency_hz"] == "0"
                            for r in frames))

    def test_static_overlay_live_settings_and_recording(self):
        w = self.w
        self.assertEqual(w.rotation_amplitude_spin.maximum(), 198)
        self.assertEqual(w.max_current_spin.maximum(), 99)
        tab = w.motion_tabs.count() - 1
        self.assertEqual(w.motion_tabs.tabText(tab), "旋转＋定向")
        buttons = {button.text(): button for button in w.motion_tabs.widget(tab).findChildren(QPushButton)}
        path = self.start_video()
        w.static_overlay_ratio.setValue(100)
        w.static_overlay_amplitude.setValue(36)
        buttons["向前 +Y"].click()
        self.wait_for(lambda: self.port.frames[-1] != encode(ZERO))
        started = w.controller._start
        self.assertIn("64.0 → 50.0", w.static_overlay_note.text())
        w.update_camera_frame()
        w.static_overlay_direction.setCurrentIndex(1)
        w.static_overlay_frequency.setValue(3.0)
        w.static_overlay_amplitude.setValue(44)
        w.static_overlay_ratio.setValue(0)
        buttons["向后 −Y"].click()
        self.assertEqual(w.controller._start, started)
        w.update_camera_frame()
        buttons["停止"].click()
        self.assertEqual(self.port.frames[-STOP_FRAMES:], [encode(ZERO)] * STOP_FRAMES)
        w.stop_recording()
        with path.with_suffix(".csv").open(encoding="utf-8-sig") as f:
            frames = [r for r in csv.DictReader(f) if r["kind"] == "frame"]
        a, b = frames
        self.assertEqual(a["static_overlay_direction"], "+Y")
        self.assertEqual(a["static_overlay_pct"], "100")
        self.assertAlmostEqual(float(a["full_cycle_scale"]), 50 / 64, delta=0.00001)
        self.assertEqual(b["static_overlay_direction"], "-Y")
        self.assertEqual(b["static_overlay_pct"], "0")
        self.assertEqual(b["direction"], "CW")
        self.assertEqual(float(b["frequency_hz"]), 3)
        self.assertEqual(b["amplitude"], "44")

    def test_emergency_latches_on_press_and_cannot_restart_by_reconnect(self):
        w = self.w
        w.ramp_enable_checkbox.setChecked(True)
        w.ramp_start_time_spin.setValue(0)
        w.ramp_stop_time_spin.setValue(10)
        w.set_rotate("CW")
        self.wait_for(lambda: self.port.frames[-1] != encode(ZERO))
        w.stop_all()
        self.assertEqual(w.controller.status()[0], "ramp_stop")
        w.emergency_stop_button.pressed.emit()
        self.assertTrue(w.controller.latched)
        self.assertFalse(w.motion_tabs.isEnabled())
        self.assertIn("未确认", w.output_notice.text())
        self.assertEqual(w.controller.status()[0], "idle")
        self.assertEqual(self.port.frames[-STOP_FRAMES:], [encode(ZERO)] * STOP_FRAMES)
        n = len(self.port.frames)
        w.controller.set_motion(Motion(mode="rotate"), start=True)
        w.set_translate(90)
        w.start_pulse(1)
        w.set_rotate_translate(0)
        w.set_rotate("CW")
        time.sleep(0.06)
        self.assertEqual(len(self.port.frames), n)
        w.disconnect_serial()
        other = FakePort()
        with patch("serial.Serial", return_value=other):
            w.connect_serial()
        self.assertTrue(w.controller.latched)
        w.set_rotate("CW")
        self.assertEqual(other.frames, [encode(ZERO)])
        w.reset_stop_button.click()
        self.assertTrue(w.motion_tabs.isEnabled())
        self.assertEqual(w.controller.status()[0], "idle")
        self.assertEqual(other.frames, [encode(ZERO)])

    def test_stop_retries_after_unreported_lost_zero_at_200_hz(self):
        w = self.w
        w.rate_combo.setCurrentIndex(w.rate_combo.findText("200 Hz"))
        w.frequency_spin.setValue(2.5)
        w.rotation_amplitude_spin.setValue(99)
        delivered = []
        dropped = []
        def receive(frame):
            if frame == encode(ZERO) and not dropped:
                dropped.append(frame)
            else:
                delivered.append(frame)
            return len(frame)
        self.port.write = receive
        w.set_rotate("CCW")
        self.wait_for(lambda: len(delivered) >= 10)
        w.stop_all()
        self.assertFalse(w.controller.latched)
        self.assertEqual(len(dropped), 1)
        self.assertEqual(delivered[-(STOP_FRAMES-1):], [encode(ZERO)] * (STOP_FRAMES-1))
        self.assertIn("未确认", w.output_notice.text())
        n = len(delivered)
        time.sleep(0.08)
        self.assertEqual(len(delivered), n)

    def test_ignored_zero_commands_cannot_be_reported_as_verified(self):
        # Host write succeeds, but simulated board holds its last nonzero frame.
        held = []
        def ignore_zero(frame):
            if frame != encode(ZERO):
                held.append(frame)
            return len(frame)
        self.port.write = ignore_zero
        self.w.set_rotate("CW")
        self.wait_for(lambda: bool(held))
        self.w.emergency_stop()
        self.assertNotEqual(held[-1], encode(ZERO))
        self.assertEqual(self.w.controller.status()[1], ZERO)
        self.assertIn("未确认断流", self.w.output_notice.text())
        self.assertTrue(self.w.controller.latched)

    def test_timeout_while_moving_tries_zero_before_close(self):
        writes = []
        def timeout(frame):
            self.assertFalse(self.port.closed)
            writes.append(frame)
            if frame != encode(ZERO):
                raise TimeoutError("write timed out")
            return len(frame)
        self.port.write = timeout
        self.w.start_pulse(2)
        self.wait_for(lambda: self.port.closed)
        self.assertNotEqual(writes[0], encode(ZERO))
        self.assertEqual(writes[1:], [encode(ZERO)] * STOP_FRAMES)
        self.assertTrue(self.w.controller.latched)
        self.assertIn("timed out", self.w.controller.status()[-1])

    def test_zero_short_write_retries_and_keeps_fault(self):
        w = self.w
        w.set_rotate("CW")
        self.wait_for(lambda: self.port.frames[-1] != encode(ZERO))
        write = self.port.write
        zeros = []
        def partial(frame):
            result = write(frame)
            if frame == encode(ZERO):
                zeros.append(frame)
                if len(zeros) == 1:
                    return 4
            return result
        self.port.write = partial
        w.emergency_stop()
        self.assertEqual(len(zeros), STOP_FRAMES)
        self.assertTrue(self.port.closed)
        self.assertIn("未知", w.output_notice.text())
        self.assertTrue(w.controller.latched)
        self.assertFalse(w.controller.reset_stop())

    def test_stuck_queue_gives_bounded_fault_and_zero_only(self):
        self.port.out_waiting = 100
        self.w.set_rotate("CW")
        self.wait_for(lambda: self.port.closed)
        self.assertEqual(self.port.frames, [encode(ZERO)] * (STOP_FRAMES + 1))
        self.assertTrue(self.w.controller.latched)
        self.assertIn("积压", self.w.controller.status()[-1])

    def test_explicit_board_reset_waits_for_new_banner_and_stays_locked(self):
        w = self.w
        path = self.start_video()
        w.set_rotate("CW")
        self.wait_for(lambda: self.port.frames[-1] != encode(ZERO))
        self.port.reply = BOOT_OFF
        w.board_reset_button.click()
        self.assertEqual(self.port.frames[-(STOP_FRAMES+1):],
                         [encode(ZERO)] * STOP_FRAMES + [b"!OCTO:RESET\r\n"])
        self.assertIn("等待", w.output_notice.text())
        self.assertFalse(w.controller.reset_stop())
        w.board_reset_button.click()
        w.set_rotate("CCW")
        self.assertEqual(self.port.frames.count(BOARD_RESET), 1)
        self.port.reply = b"000000000000!OCTO:BOOT:"
        w.refresh_output()
        self.assertFalse(w.reset_stop_button.isEnabled())
        self.port.reply = b"SW:OFF\r\n"
        w.refresh_output()
        self.assertTrue(w.reset_stop_button.isEnabled())
        self.assertTrue(w.controller.latched)
        self.assertEqual(self.port.frames[-1], encode(ZERO))
        w.reset_stop()
        self.assertEqual(w.controller.status()[0], "idle")
        w.stop_recording()
        with path.with_suffix(".csv").open(encoding="utf-8-sig") as f:
            events = [r["event"] for r in csv.DictReader(f)]
        self.assertEqual(events.count("board_reset_sent"), 1)
        self.assertIn("board_boot_off", events)

    def test_reset_without_firmware_response_fails_closed(self):
        w = self.w
        with patch("swarm_control.RESET_TIMEOUT", 0):
            w.board_reset_button.click()
        self.assertTrue(self.port.closed)
        self.assertTrue(w.controller.latched)
        self.assertFalse(w.controller.reset_stop())
        self.assertIn("未收到重启回执", w.controller.status()[-1])
        self.assertEqual(self.port.frames.count(BOARD_RESET), 1)

    def test_zero_and_emergency_do_not_reset_the_board(self):
        w = self.w
        w.stop_all()
        w.emergency_stop()
        self.assertNotIn(BOARD_RESET, self.port.frames)
        self.assertTrue(all(f == encode(ZERO) for f in self.port.frames))

    def test_gui_blocked_and_live_ellipse(self):
        w = self.w
        w.set_rotate("CCW")
        # Without Qt event processing, command writes must continue.
        self.wait_for(lambda: len(self.port.frames) >= 8)
        w.shape_combo.setCurrentIndex(1)
        w.ratio_spin.setValue(0.5)
        w.axis_spin.setValue(90)
        self.assertIn("b/a=0.50", w.get_recording_motion_text())
        self.assertTrue(w.axis_spin.isEnabled())
        w.set_rotate("CW")
        self.assertIn("顺时针", w.get_recording_motion_text())
        w.emergency_stop_button.click()
        self.assertEqual(self.port.frames[-1], encode(ZERO))
        n = len(self.port.frames)
        w.frequency_spin.setValue(10)
        time.sleep(0.04)
        self.assertEqual(len(self.port.frames), n)

    def test_model_xy_signed_wire_ramp_and_log(self):
        w = self.w
        self.assertEqual([w.shape_combo.itemData(i) for i in range(w.shape_combo.count())],
                         ["xy_bipolar", "ellipse", "HeRMF"])
        self.assertFalse(hasattr(w, "bias_current_spin"))
        w.rate_combo.setCurrentIndex(w.rate_combo.findText("100 Hz"))
        w.frequency_spin.setValue(8)
        self.assertIn("12.5", w.xy_note.text())
        w.ramp_enable_checkbox.setChecked(True)
        w.ramp_start_time_spin.setValue(0)
        w.ramp_stop_time_spin.setValue(0.05)
        path = self.start_video()
        w.set_rotate("CCW")
        self.wait_for(lambda: b":-" in self.port.frames[-1])
        w.update_camera_frame()
        self.assertIn("XY双极", w.get_recording_motion_text())
        w.stop_all()
        self.wait_for(lambda: w.controller.status()[0] == "idle")
        self.assertEqual(self.port.frames[-1], encode(ZERO))
        w.stop_recording()
        with path.with_suffix(".csv").open(encoding="utf-8-sig") as f:
            rows = [r for r in csv.DictReader(f) if r["event"] == "command"]
        self.assertTrue(any(min(int(r[f"a{i}"]) for i in range(6)) < 0 for r in rows))
        self.assertTrue(all(r["shape"] == "xy_bipolar" and r["bias"] == "0" for r in rows))
        w.shape_combo.setCurrentIndex(w.shape_combo.findData("ellipse"))
        w.frequency_spin.setValue(20)
        self.assertIn("受限", w.xy_note.text())
        w.rate_combo.setCurrentIndex(0)
        self.assertIn("混叠", w.xy_note.text())

    def test_signed_wire_in_every_shape_and_combined_log(self):
        w = self.w
        w.rate_combo.setCurrentIndex(w.rate_combo.findText("200 Hz"))
        path = self.start_video()
        for mode in ("rotate", "rotate_translate"):
            for shape in ("xy_bipolar", "ellipse", "HeRMF"):
                w.shape_combo.setCurrentIndex(w.shape_combo.findData(shape))
                w.start_motion(mode)
                self.wait_for(lambda: b":-" in self.port.frames[-1])
                self.assertIn("XY双极", w.get_recording_motion_text())
                w.update_camera_frame()
                w.emergency_stop()
                self.assertEqual(self.port.frames[-1], encode(ZERO))
                w.reset_stop()
        w.stop_recording()
        with path.with_suffix(".csv").open(encoding="utf-8-sig") as f:
            rows = [r for r in csv.DictReader(f) if r["kind"] == "command" and r["mode"] != "idle"]
        self.assertEqual(len({(r["shape"], r["mode"]) for r in rows}), 6)
        for row in rows:
            self.assertEqual(row["bias"], "0")
            self.assertEqual(row["rotation_drive"], "xy_bipolar")
            u = [int(row[f"a{i}"]) for i in range(6)]
            self.assertLess(min(u), 0)
            self.assertGreater(max(u), 0)

    def test_ramp_and_pulse_stop(self):
        w = self.w
        w.ramp_enable_checkbox.setChecked(True)
        w.ramp_start_time_spin.setValue(0.02)
        w.ramp_stop_time_spin.setValue(0.05)
        w.set_translate(90)
        self.wait_for(lambda: self.port.frames[-1] != encode(ZERO))
        w.stop_all()
        self.wait_for(lambda: w.controller.status()[0] == "idle")
        self.assertEqual(self.port.frames[-1], encode(ZERO))
        w.start_pulse(2)
        self.wait_for(lambda: self.port.frames[-1] != encode(ZERO))
        w.stop_pulse()
        self.assertEqual(self.port.frames[-1], encode(ZERO))

    def test_disconnect_and_reconnect_stay_idle(self):
        w = self.w
        w.set_rotate_translate(90)
        self.wait_for(lambda: self.port.frames[-1] != encode(ZERO))
        w.disconnect_serial()
        self.assertTrue(self.port.closed)
        self.assertEqual(self.port.frames[-STOP_FRAMES:], [encode(ZERO)] * STOP_FRAMES)
        new = FakePort()
        with patch("serial.Serial", return_value=new):
            w.connect_serial()
        time.sleep(0.04)
        self.assertEqual(new.frames, [encode(ZERO)])
        w.set_rotate("CW")
        self.wait_for(lambda: new.frames[-1] != encode(ZERO))
        w.close()
        self.assertTrue(new.closed)
        self.assertEqual(new.frames[-STOP_FRAMES:], [encode(ZERO)] * STOP_FRAMES)

    def test_short_write_halts_output(self):
        self.port.short_write = True
        self.w.set_rotate("CW")
        self.wait_for(lambda: self.port.closed)
        self.w.refresh_output()
        self.assertEqual(self.w.motion_mode, "idle")
        self.assertIn("未知", self.w.rate_label.text())
        self.assertEqual(self.port.frames[-STOP_FRAMES:], [encode(ZERO)] * STOP_FRAMES)
        self.assertTrue(self.w.controller.latched)
        self.w.set_rotate("CCW")
        self.assertEqual(self.w.motion_mode, "idle")

    def start_video(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        frame = np.zeros((360, 640, 3), dtype=np.uint8)
        self.w.cap = Mock()
        self.w.cap.read.return_value = (True, frame)
        with patch("micro_swarm_manual_control_gui.datetime") as date:
            date.now.return_value.strftime.return_value = str(Path(tmp.name) / "session.avi")
            self.w.start_recording()
        self.addCleanup(self.w.stop_recording)
        self.assertTrue(self.w.recording, self.w.log_lines)
        return Path(self.w.video_filename)

    def test_camera_requests_720p30_and_handles_other_input_sizes(self):
        w = self.w
        with patch("cv2.VideoCapture") as camera:
            w.open_camera()
            capture = camera.return_value
            capture.set.assert_any_call(cv2.CAP_PROP_FRAME_WIDTH, 1280)
            capture.set.assert_any_call(cv2.CAP_PROP_FRAME_HEIGHT, 720)
            capture.set.assert_any_call(cv2.CAP_PROP_FPS, 30)
            w.close_camera()

        path = self.start_video()
        for height, width in [(1080, 1920), (720, 1280), (480, 640)]:
            w.cap.read.return_value = (True, np.full((height, width, 3), 210, np.uint8))
            w.update_camera_frame()
        w.stop_recording()
        video = cv2.VideoCapture(str(path))
        try:
            self.assertEqual(video.get(cv2.CAP_PROP_FPS), 30)
            for padded in (False, False, True):
                ok, frame = video.read()
                self.assertTrue(ok)
                self.assertEqual(frame.shape[:2], (720, 1280))
                self.assertGreater(frame[360, 640].mean(), 180)
                self.assertEqual(frame[360, 20].mean() < 20, padded)
            self.assertFalse(video.read()[0])
        finally:
            video.release()

    def test_toggle_recording_text_keeps_frames_and_csv(self):
        w = self.w
        self.assertTrue(w.record_overlay_checkbox.isChecked())
        w.record_overlay_checkbox.setChecked(False)
        path = self.start_video()
        w.cap.read.return_value = (True, np.zeros((720, 1280, 3), np.uint8))
        w.paper_ccw.click()
        with patch.object(w, "draw_recording_motion_overlay",
                          wraps=w.draw_recording_motion_overlay) as draw:
            for enabled in (False, True, False):
                w.record_overlay_checkbox.setChecked(enabled)
                w.update_camera_frame()
            self.assertEqual(draw.call_count, 1)
        self.assertEqual(w.controller.status()[0], "paper")
        w.stop_recording()
        with path.with_suffix(".csv").open(encoding="utf-8-sig") as f:
            frames = [r for r in csv.DictReader(f) if r["kind"] == "frame"]
        self.assertEqual([r["frame_index"] for r in frames], ["0", "1", "2"])
        self.assertEqual([r["text_overlay"] for r in frames], ["0", "1", "0"])
        self.assertTrue(all(r["mode"] == "paper" for r in frames))
        video = cv2.VideoCapture(str(path))
        try:
            for visible in (False, True, False):
                ok, frame = video.read()
                self.assertTrue(ok)
                self.assertEqual(bool(frame.max() > 100), visible)
            self.assertFalse(video.read()[0])
        finally:
            video.release()

    def test_video_frame_matching_and_operation_history(self):
        w = self.w
        path = self.start_video()
        first = len(self.port.frames)
        w.update_camera_frame()
        w.frequency_spin.setValue(8)
        w.set_rotate("CCW")
        self.wait_for(lambda: len(self.port.frames) >= first + 5)
        w.update_camera_frame()
        w.shape_combo.setCurrentIndex(1)
        w.ratio_spin.setValue(0.63)
        w.update_camera_frame()
        w.shape_combo.setCurrentIndex(2)
        w.max_current_spin.setValue(20)
        w.gain_spins[0].setValue(1.5)
        w.gain_spins[1].setValue(0.8)
        self.assertIn("1.333/0.800/1.000", w.get_recording_motion_text())
        w.update_camera_frame()
        w.reset_gains_button.click()
        w.update_camera_frame()
        w.shape_combo.setCurrentIndex(1)
        self.assertEqual(w.ratio_spin.value(), 0.63)
        w.emergency_stop_button.click()
        w.update_camera_frame()
        w.stop_recording()
        with path.with_suffix(".csv").open(encoding="utf-8-sig", newline="") as f:
            rows = list(csv.DictReader(f))
        events = [r["event"] for r in rows]
        self.assertEqual(events[0], "record_start")
        self.assertEqual(events[-1], "record_stop")
        self.assertIn("emergency_stop", events)
        self.assertIn("zero_sent_unconfirmed", events)
        tail = rows[events.index("emergency_stop")+1:]
        after = [r for r in tail if r["event"] == "command"]
        self.assertEqual(len(after), STOP_FRAMES)
        self.assertTrue(all(int(r[f"a{i}"]) == 0 for r in after for i in range(6)))
        self.assertEqual(events.count("reset_gains"), 1)
        self.assertEqual(events.count("gain_change"), 2)
        self.assertEqual(events.count("shape_change"), 3)
        times = [float(r["elapsed_s"]) for r in rows]
        self.assertEqual(times, sorted(times))
        commands = [encode(tuple(int(r[f"a{i}"]) for i in range(6)))
                    for r in rows if r["event"] == "command"]
        self.assertEqual(commands, self.port.frames[first:])
        frames = [r for r in rows if r["event"] == "frame"]
        video = cv2.VideoCapture(str(path))
        try:
            self.assertTrue(video.isOpened())
            for i, row in enumerate(frames):
                self.assertTrue(video.read()[0])
                self.assertEqual(int(row["frame_index"]), i)
                self.assertAlmostEqual(float(row["video_s"]), i / video.get(cv2.CAP_PROP_FPS), places=5)
            self.assertFalse(video.read()[0])
        finally:
            video.release()
        self.assertEqual(len(frames), 6)
        self.assertEqual(frames[2]["ellipse_ratio"], "0.63")
        self.assertEqual(frames[3]["shape"], "HeRMF")
        self.assertEqual(frames[3]["cp1"], "1.5")
        self.assertAlmostEqual(float(frames[3]["cp1_limited"]), 4/3)
        self.assertEqual(frames[4]["cp1"], "1.0")
        self.assertEqual(frames[5]["mode"], "idle")

    def test_recording_preview_and_camera_shutdown(self):
        self.w.disconnect_serial()
        self.w.set_rotate("CW")
        path = self.start_video()
        self.w.update_camera_frame()
        self.w.close_camera()
        self.assertFalse(self.w.recording)
        with path.with_suffix(".csv").open(encoding="utf-8-sig") as f:
            rows = list(csv.DictReader(f))
        self.assertTrue(all(r["output"] == "preview" for r in rows))
        self.assertEqual(rows[0]["direction"], "CW")
        self.assertEqual(rows[-1]["event"], "record_stop")

    def test_log_failure_closes_video_without_stopping_control(self):
        self.w.set_rotate("CW")
        self.start_video()
        with patch.object(self.w.video_log, "flush", side_effect=OSError("disk full")):
            self.w.refresh_output()
        self.assertFalse(self.w.recording)
        self.assertIsNone(self.w.video_writer)
        self.assertEqual(self.w.controller.status()[0], "rotate")
        self.assertIn("disk full", self.w.log_lines[-1])


if __name__ == "__main__":
    unittest.main()
