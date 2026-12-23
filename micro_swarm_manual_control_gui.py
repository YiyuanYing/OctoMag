from dataclasses import replace
from datetime import datetime
from pathlib import Path
import math
import sys
import time

import cv2
import numpy as np
import serial
import serial.tools.list_ports
from PySide6.QtCore import QSignalBlocker, Qt, QTimer
from PySide6.QtGui import QColor, QFont, QImage, QPainter, QPixmap
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QPushButton,
    QSpinBox,
    QSizePolicy,
    QTextEdit,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)


import paper_control
from static_translation import AXES
from recording_log import RecordingLog, VIDEO_FPS
from swarm_control import (
    BAUD_RATE, CMD_MAX, COIL_PAIRS, DEFAULT_LIMIT, DEFAULT_PERIOD, FRAME_BYTES,
    MAX_DELTA, ROTATION_MODES, UNIT_GAINS, Controller, Motion, encode, static_overlay_plan,
    ZCompensation, z_scale,
)


VIDEO_SIZE = (1280, 720)  # OpenCV uses (width, height).


def fit_recording_frame(frame):
    """Keep the whole field of view and the original aspect ratio."""
    height, width = frame.shape[:2]
    if (width, height) == VIDEO_SIZE:
        return frame
    target_width, target_height = VIDEO_SIZE
    scale = min(target_width / width, target_height / height)
    size = (max(1, round(width * scale)), max(1, round(height * scale)))
    method = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
    resized = cv2.resize(frame, size, interpolation=method)
    if size == VIDEO_SIZE:
        return resized
    dx, dy = target_width - size[0], target_height - size[1]
    return cv2.copyMakeBorder(resized, dy // 2, dy - dy // 2,
                              dx // 2, dx - dx // 2, cv2.BORDER_CONSTANT)


class ZControls(QWidget):
    """Page-local settings. Only the active rotation page feeds the writer."""

    def __init__(self):
        super().__init__()
        row = QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0)
        self.enable = QCheckBox("Z 轴减重补偿")
        self.enable.setChecked(True)
        self.direction = QComboBox()
        self.direction.addItem("向上 +Z", True)
        self.direction.addItem("向下 −Z", False)
        self.percent = QSpinBox()
        self.percent.setRange(0, 99)
        self.percent.setSuffix(" %")
        self.percent.setValue(5)
        self.percent.setKeyboardTracking(False)
        for control in (self.enable, self.direction, self.percent):
            row.addWidget(control)
        self.setToolTip("模型方向需实测。百分比表示线圈对内调幅，不能直接换算成抵消的重量。"
                        "0% 或关闭恢复原波形。运行中可调整，输入数字后按回车生效。")
        self.enable.toggled.connect(self.direction.setEnabled)
        self.enable.toggled.connect(self.percent.setEnabled)

    def settings(self):
        return ZCompensation(self.enable.isChecked(), self.direction.currentData(),
                             self.percent.value())

    def summary(self):
        z = self.settings()
        return f"Z {z.signed_pct:+d}%" if z.enabled else "Z 关"


class MicroClusterManualControlGUI(QMainWindow):
    """六线圈微纳集群手动控制 GUI。"""

    def __init__(self):
        super().__init__()
        self.setWindowTitle("梯度线圈仪控制-微纳集群")

        self.controller = Controller()
        self.last_error = None
        self.cap = None

        # 控制状态。
        self.motion_mode = "idle"
        self.rotate_direction = "CCW"
        self.paper_direction = "CCW"
        self.static_angle_deg = 0
        self.static_overlay_angle_deg = 0
        self.translation_angle_deg = 0
        self.rotate_translate_angle_deg = 0
        self.pulse_coil_index = 0

        # 摄像头截图与录像状态。
        self.latest_frame = None
        self.recording = False
        self.video_writer = None
        self.video_filename = None
        self.video_log = None

        # 串口实时命令日志节流。
        self.last_command_log_time = 0.0

        self.current_labels = []
        self.log_lines = []

        self.build_ui()
        self.resize(1160, 860)
        self.refresh_ports()

        # Widgets are read only on the GUI thread. The worker receives immutable snapshots.
        for spin in self.findChildren(QSpinBox) + self.findChildren(QDoubleSpinBox):
            if spin is not self.camera_index_spin:
                spin.valueChanged.connect(self.sync_motion)
        self.ramp_enable_checkbox.toggled.connect(self.sync_motion)
        self.rate_combo.currentIndexChanged.connect(self.sync_motion)
        self.shape_combo.currentIndexChanged.connect(self.sync_motion)
        self.shape_combo.currentIndexChanged.connect(self.log_shape_change)
        self.static_overlay_direction.currentIndexChanged.connect(self.sync_motion)
        for controls in (self.rotation_z, self.paper_z):
            controls.enable.toggled.connect(self.sync_motion)
            controls.direction.currentIndexChanged.connect(self.sync_motion)
        self.sync_motion()
        self.monitor_timer = QTimer(self)
        self.monitor_timer.timeout.connect(self.refresh_output)
        self.monitor_timer.start(50)

        self.camera_timer = QTimer(self)
        self.camera_timer.timeout.connect(self.update_camera_frame)

    def build_ui(self):
        """构建主界面布局。"""
        central = QWidget()
        self.setCentralWidget(central)

        main_layout = QHBoxLayout(central)
        main_layout.setSpacing(12)

        left_layout = QVBoxLayout()
        left_layout.setSpacing(10)
        left_layout.addWidget(self.build_serial_ui())
        left_layout.addWidget(self.build_emergency_ui())
        self.board_reset_button = QPushButton("停止并复位 STM32")
        self.board_reset_button.setEnabled(False)
        self.board_reset_button.setToolTip("需新版固件。先锁定并请求归零，再发送一次系统复位请求，复位后不自动启动")
        self.board_reset_button.clicked.connect(self.stop_and_reset_board)
        left_layout.addWidget(self.board_reset_button)
        self.motion_tabs = tabs = QTabWidget()
        tabs.addTab(self.build_rotation_ui(), "旋转")
        movement = QWidget()
        movement_layout = QVBoxLayout(movement)
        movement_layout.addWidget(self.build_translation_ui())
        movement_layout.addWidget(self.build_combined_ui())
        movement_layout.addStretch()
        tabs.addTab(movement, "平动与组合")
        tabs.addTab(self.build_pulse_ui(), "点动")
        tabs.addTab(self.build_paper_ui(), "RMF")
        tabs.addTab(self.build_static_translation_ui(), "纯平动")
        tabs.addTab(self.build_static_overlay_ui(), "旋转＋定向")
        left_layout.addWidget(tabs)
        left_layout.addWidget(self.build_smooth_ui())
        left_layout.addStretch(1)

        right_layout = QVBoxLayout()
        right_layout.setSpacing(10)
        right_layout.addWidget(self.build_camera_ui(), 3)
        right_layout.addWidget(self.build_monitor_ui(), 1)

        main_layout.addLayout(left_layout, 0)
        main_layout.addLayout(right_layout, 1)

    def build_serial_ui(self):
        """串口连接区。"""
        group = QGroupBox("串口连接区 · STM32 43 字节")
        layout = QGridLayout(group)

        self.port_combo = QComboBox()
        self.port_combo.setEditable(True)
        self.port_combo.setMinimumWidth(140)
        self.port_combo.lineEdit().setPlaceholderText("选择驱动板串口")

        refresh_button = QPushButton("刷新串口")
        connect_button = QPushButton("连接串口")
        disconnect_button = QPushButton("断开串口")
        self.serial_status_label = QLabel("未连接")

        refresh_button.clicked.connect(self.refresh_ports)
        connect_button.clicked.connect(self.connect_serial)
        disconnect_button.clicked.connect(self.disconnect_serial)

        layout.addWidget(QLabel("串口"), 0, 0)
        layout.addWidget(self.port_combo, 0, 1)
        layout.addWidget(refresh_button, 0, 2)
        layout.addWidget(connect_button, 1, 0)
        layout.addWidget(disconnect_button, 1, 1)
        layout.addWidget(self.serial_status_label, 1, 2)
        self.rate_combo = QComboBox()
        for label, period in [("30 Hz · 33 ms", DEFAULT_PERIOD), ("33.3 Hz", 0.03),
                              ("100 Hz", 0.01), ("200 Hz", 0.005)]:
            self.rate_combo.addItem(label, period)
        self.rate_label = QLabel("仅预览")
        self.rate_label.setToolTip("最近约 1 秒成功写入主机串口的帧率，不代表下位机执行频率")
        layout.addWidget(QLabel("发送目标"), 2, 0)
        layout.addWidget(self.rate_combo, 2, 1)
        layout.addWidget(self.rate_label, 2, 2)

        return group

    def build_emergency_ui(self):
        """急停按钮区，放在左侧靠上位置方便快速点击。"""
        self.emergency_stop_button = QPushButton("软件急停 / STOP")
        self.emergency_stop_button.setMinimumHeight(52)
        self.emergency_stop_button.setStyleSheet(
            "background-color: red; color: white; font-weight: bold; font-size: 16px;"
        )
        self.emergency_stop_button.setToolTip("按下即锁定并请求六路归零。无法切断驱动电源")
        self.emergency_stop_button.pressed.connect(self.emergency_stop)
        return self.emergency_stop_button

    def build_camera_ui(self):
        """小尺寸摄像头预览区。"""
        group = QGroupBox("摄像头预览区")
        layout = QVBoxLayout(group)

        self.camera_label = QLabel()
        self.camera_label.setMinimumSize(480, 220)
        self.camera_label.setMaximumSize(720, 540)
        self.camera_label.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Ignored)
        self.camera_label.setAlignment(Qt.AlignCenter)
        self.camera_label.setText("相机未打开")
        self.camera_label.setStyleSheet("background-color: black; color: white; border: 1px solid gray;")

        controls = QHBoxLayout()
        self.camera_index_spin = QSpinBox()
        self.camera_index_spin.setRange(0, 20)
        self.camera_index_spin.setValue(0)

        open_button = QPushButton("打开相机")
        close_button = QPushButton("关闭相机")
        snapshot_button = QPushButton("保存截图")
        start_record_button = QPushButton("开始录像")
        stop_record_button = QPushButton("停止录像")
        self.record_overlay_checkbox = QCheckBox("录像叠字")
        self.record_overlay_checkbox.setChecked(True)
        self.record_overlay_checkbox.setToolTip("可在录像中切换。关闭后从下一帧起不绘制任何文字，CSV 仍同步记录")
        self.camera_status_label = QLabel("相机：未打开")

        open_button.clicked.connect(self.open_camera)
        close_button.clicked.connect(self.close_camera)
        snapshot_button.clicked.connect(self.save_snapshot)
        start_record_button.clicked.connect(self.start_recording)
        stop_record_button.clicked.connect(self.stop_recording)

        controls.addWidget(QLabel("index"))
        controls.addWidget(self.camera_index_spin)
        controls.addWidget(open_button)
        controls.addWidget(close_button)

        record_controls = QHBoxLayout()
        record_controls.addWidget(snapshot_button)
        record_controls.addWidget(start_record_button)
        record_controls.addWidget(stop_record_button)
        record_controls.addWidget(self.record_overlay_checkbox)

        preview = QHBoxLayout()
        preview.addStretch()
        preview.addWidget(self.camera_label, 1)
        preview.addStretch()
        layout.addLayout(preview, 1)
        layout.addLayout(controls)
        layout.addLayout(record_controls)
        layout.addWidget(self.camera_status_label)

        return group

    def build_translation_ui(self):
        """平动控制区。"""
        group = QGroupBox("平动控制区")
        layout = QGridLayout(group)

        self.translation_current_spin = QSpinBox()
        self.translation_current_spin.setRange(0, CMD_MAX)
        self.translation_current_spin.setValue(30)
        self.translation_current_spin.setToolTip(
            "六路指令的分配强度。模型中心用固定方向的磁化场和可反向的水平梯度产生牵引，"
            "画面方向需用样品实测核对。"
        )

        forward_button = QPushButton("前进")
        backward_button = QPushButton("后退")
        left_button = QPushButton("左移")
        right_button = QPushButton("右移")
        stop_button = QPushButton("停止")

        forward_button.clicked.connect(lambda: self.set_translate(90))
        backward_button.clicked.connect(lambda: self.set_translate(270))
        left_button.clicked.connect(lambda: self.set_translate(180))
        right_button.clicked.connect(lambda: self.set_translate(0))
        stop_button.clicked.connect(self.stop_all)

        layout.addWidget(QLabel("平动强度"), 0, 0)
        layout.addWidget(self.translation_current_spin, 0, 1, 1, 3)
        layout.addWidget(forward_button, 1, 1)
        layout.addWidget(left_button, 2, 0)
        layout.addWidget(stop_button, 2, 1)
        layout.addWidget(right_button, 2, 2)
        layout.addWidget(backward_button, 3, 1)

        return group

    def build_rotation_ui(self):
        """旋转控制区。"""
        group = QGroupBox("旋转控制区")
        layout = QGridLayout(group)

        cw_button = QPushButton("顺时针旋转")
        ccw_button = QPushButton("逆时针旋转")
        stop_button = QPushButton("停止旋转")

        cw_button.clicked.connect(lambda: self.set_rotate("CW"))
        ccw_button.clicked.connect(lambda: self.set_rotate("CCW"))
        stop_button.clicked.connect(self.stop_all)

        self.frequency_spin = QDoubleSpinBox()
        self.frequency_spin.setRange(0.01, 20.0)
        self.frequency_spin.setDecimals(2)
        self.frequency_spin.setSingleStep(0.1)
        self.frequency_spin.setValue(1.0)
        self.frequency_spin.setSuffix(" Hz")

        self.rotation_amplitude_spin = QSpinBox()
        self.rotation_amplitude_spin.setRange(0, 2 * CMD_MAX)
        self.rotation_amplitude_spin.setValue(30)

        self.max_current_spin = QSpinBox()
        self.max_current_spin.setRange(0, CMD_MAX)
        self.max_current_spin.setValue(DEFAULT_LIMIT)

        self.max_delta_spin = QSpinBox()
        self.max_delta_spin.setRange(1, MAX_DELTA)
        self.max_delta_spin.setValue(MAX_DELTA)
        self.max_delta_spin.setToolTip("每个发送周期允许的最大指令变化量。提高发送频率会加快允许的爬升速率")

        layout.addWidget(cw_button, 0, 0)
        layout.addWidget(ccw_button, 0, 1)
        layout.addWidget(stop_button, 0, 2)
        layout.addWidget(QLabel("频率"), 1, 0)
        layout.addWidget(self.frequency_spin, 1, 1, 1, 2)
        layout.addWidget(QLabel("峰峰值"), 2, 0)
        layout.addWidget(self.rotation_amplitude_spin, 2, 1, 1, 2)
        layout.addWidget(QLabel("最大绝对指令"), 3, 0)
        layout.addWidget(self.max_current_spin, 3, 1, 1, 2)
        layout.addWidget(QLabel("每帧最大变化"), 4, 0)
        layout.addWidget(self.max_delta_spin, 4, 1, 1, 2)

        self.shape_combo = QComboBox()
        self.shape_combo.addItem("圆形 ±", "xy_bipolar")
        self.shape_combo.addItem("椭圆形 ±", "ellipse")
        self.shape_combo.addItem("HeRMF ± · 三对增益", "HeRMF")
        self.shape_combo.setToolTip("所有旋转均按模型配相，使用正负指令。组合平动也沿用所选模式")
        self.ratio_spin = QDoubleSpinBox()
        self.ratio_spin.setRange(0.10, 1.00)
        self.ratio_spin.setSingleStep(0.05)
        self.ratio_spin.setValue(0.70)
        self.ratio_spin.setToolTip("作用于旋转场指令，1.00 为圆形。集群外形需实测")
        self.axis_spin = QDoubleSpinBox()
        self.axis_spin.setRange(0, 180)
        self.axis_spin.setDecimals(1)
        self.axis_spin.setSingleStep(5)
        self.axis_spin.setSuffix("°")
        self.axis_spin.setToolTip("0° 沿 +X，90° 沿 +Y。长轴每 180° 重复")
        layout.addWidget(QLabel("旋转模式"), 5, 0)
        layout.addWidget(self.shape_combo, 5, 1, 1, 2)
        self.ellipse_panel = QWidget()
        ellipse = QGridLayout(self.ellipse_panel)
        ellipse.setContentsMargins(0, 0, 0, 0)
        ellipse.addWidget(QLabel("短轴 / 长轴"), 0, 0)
        ellipse.addWidget(self.ratio_spin, 0, 1)
        ellipse.addWidget(QLabel("长轴方向"), 1, 0)
        ellipse.addWidget(self.axis_spin, 1, 1)
        layout.addWidget(self.ellipse_panel, 6, 0, 1, 3)

        self.gain_panel = QWidget()
        gains = QGridLayout(self.gain_panel)
        gains.setContentsMargins(0, 0, 0, 0)
        self.gain_spins = []
        for i, (a, b) in enumerate(COIL_PAIRS):
            spin = QDoubleSpinBox()
            spin.setDecimals(3)
            spin.setRange(0.0, 3.0)
            spin.setValue(1.0)
            spin.setSingleStep(0.05)
            spin.setKeyboardTracking(False)
            spin.setToolTip("0 倍时该对目标归零，其余两对保持原增益")
            self.gain_spins.append(spin)
            gains.addWidget(QLabel(f"CP{i+1}  a{a}/a{b}"), 0, i)
            gains.addWidget(spin, 1, i)
        self.reset_gains_button = QPushButton("恢复等幅")
        self.reset_gains_button.clicked.connect(self.reset_gains)
        self.gain_note = QLabel()
        self.gain_note.setToolTip("按指令上下限对每对线圈单独限幅，每帧变化限制仍会影响输出")
        gains.addWidget(self.reset_gains_button, 2, 0)
        gains.addWidget(self.gain_note, 2, 1, 1, 2)
        layout.addWidget(self.gain_panel, 7, 0, 1, 3)
        self.xy_note = QLabel()
        self.xy_note.setWordWrap(True)
        self.xy_note.setMinimumWidth(260)
        self.rotation_z = ZControls()
        layout.addWidget(self.rotation_z, 8, 0, 1, 3)
        layout.addWidget(self.xy_note, 9, 0, 1, 3)

        return group

    def build_paper_ui(self):
        group = QGroupBox("RMF / HeRMF · 整对调幅")
        layout = QGridLayout(group)
        self.paper_cw = QPushButton("顺时针旋转")
        self.paper_ccw = QPushButton("逆时针旋转")
        stop = QPushButton("停止")
        self.paper_cw.clicked.connect(lambda: self.set_paper("CW"))
        self.paper_ccw.clicked.connect(lambda: self.set_paper("CCW"))
        stop.clicked.connect(self.stop_all)
        for col, button in enumerate((self.paper_cw, self.paper_ccw, stop)):
            layout.addWidget(button, 0, col)

        self.paper_frequency = QDoubleSpinBox()
        self.paper_frequency.setRange(0.01, 20.0)
        self.paper_frequency.setSingleStep(0.1)
        self.paper_frequency.setValue(1.0)
        self.paper_frequency.setSuffix(" Hz")
        self.paper_amplitude = QSpinBox()
        self.paper_amplitude.setRange(0, 2 * CMD_MAX)
        self.paper_amplitude.setValue(30)
        self.paper_amplitude.setToolTip("比例为 3 时的峰峰值，单位为串口指令。单路上限在“旋转”页设置")
        layout.addWidget(QLabel("频率"), 1, 0)
        layout.addWidget(self.paper_frequency, 1, 1, 1, 2)
        layout.addWidget(QLabel("基准峰峰值"), 2, 0)
        layout.addWidget(self.paper_amplitude, 2, 1, 1, 2)

        self.paper_equal = QPushButton("纯旋转 3:3:3")
        self.paper_equal.clicked.connect(lambda: self.apply_paper_preset(paper_control.REFERENCE))
        self.paper_pair = QComboBox()
        self.paper_spins = []
        for i, (a, b) in enumerate(COIL_PAIRS):
            self.paper_pair.addItem(f"增强 CP{i+1}")
            spin = QDoubleSpinBox()
            spin.setRange(0.1, 9.0)
            spin.setSingleStep(0.1)
            spin.setValue(paper_control.REFERENCE)
            spin.setKeyboardTracking(False)
            spin.setToolTip("相对幅值，3 为基准。运行时修改会立即生效")
            self.paper_spins.append(spin)
            layout.addWidget(QLabel(f"CP{i+1}  a{a}/a{b}"), 5, i)
            layout.addWidget(spin, 6, i)
        self.paper_pair.setToolTip("选择预设要增强的线圈对，再点击下方比例按钮")
        layout.addWidget(self.paper_equal, 3, 0)
        layout.addWidget(self.paper_pair, 3, 1, 1, 2)
        for col, strength in enumerate(paper_control.BOOSTS):
            button = QPushButton(f"增强至 {strength:g}")
            button.setToolTip("只增强所选线圈对，其他两对恢复为 3。运行中立即生效")
            button.clicked.connect(lambda checked=False, s=strength: self.apply_paper_preset(s))
            layout.addWidget(button, 4, col)
        self.paper_note = QLabel()
        self.paper_note.setWordWrap(True)
        self.paper_note.setMinimumWidth(270)
        self.paper_z = ZControls()
        layout.addWidget(self.paper_z, 7, 0, 1, 3)
        layout.addWidget(self.paper_note, 8, 0, 1, 3)
        hint = QLabel("CP 数值为比例，非安培。牵引方向取决于位置。\n上限和每帧变化沿用“旋转”页。")
        hint.setWordWrap(True)
        layout.addWidget(hint, 9, 0, 1, 3)
        return group

    def add_motion_direction_buttons(self, layout, select_direction):
        directions = (
            ("向前 +Y", 90, 0, 1),
            ("向左 −X", 180, 1, 0),
            ("向右 +X", 0, 1, 2),
            ("向后 −Y", 270, 2, 1),
        )
        for label, angle, row, col in directions:
            button = QPushButton(label)
            button.clicked.connect(lambda checked=False, a=angle: select_direction(a))
            layout.addWidget(button, row, col)
        stop = QPushButton("停止")
        stop.clicked.connect(self.stop_all)
        layout.addWidget(stop, 1, 1)

    def build_static_translation_ui(self):
        group = QGroupBox("纯平动")
        layout = QGridLayout(group)
        self.add_motion_direction_buttons(layout, self.set_static_translate)
        hint = QLabel("方向以磁台模型坐标为准。点击方向后持续发送，点击停止结束。")
        hint.setWordWrap(True)
        layout.addWidget(hint, 3, 0, 1, 3)
        return group

    def build_static_overlay_ui(self):
        group = QGroupBox("圆形旋转与定向平动")
        layout = QGridLayout(group)
        self.add_motion_direction_buttons(layout, self.set_static_overlay)

        self.static_overlay_direction = QComboBox()
        self.static_overlay_direction.addItem("逆时针", False)
        self.static_overlay_direction.addItem("顺时针", True)
        self.static_overlay_frequency = QDoubleSpinBox()
        self.static_overlay_frequency.setRange(0.01, 20.0)
        self.static_overlay_frequency.setSingleStep(0.1)
        self.static_overlay_frequency.setValue(1.0)
        self.static_overlay_frequency.setSuffix(" Hz")
        self.static_overlay_amplitude = QSpinBox()
        self.static_overlay_amplitude.setRange(0, 2 * CMD_MAX)
        self.static_overlay_amplitude.setValue(30)
        self.static_overlay_ratio = QSpinBox()
        self.static_overlay_ratio.setRange(0, 100)
        self.static_overlay_ratio.setSuffix(" %")
        self.static_overlay_ratio.setToolTip("0% 为纯圆形旋转，100% 叠加所选方向的整组纯平动预设")
        for row, (label, widget) in enumerate((
                ("旋向", self.static_overlay_direction),
                ("频率", self.static_overlay_frequency),
                ("旋转峰峰值", self.static_overlay_amplitude),
                ("平动叠加比例", self.static_overlay_ratio)), start=3):
            layout.addWidget(QLabel(label), row, 0)
            layout.addWidget(widget, row, 1, 1, 2)
        self.static_overlay_note = QLabel()
        self.static_overlay_note.setWordWrap(True)
        layout.addWidget(self.static_overlay_note, 7, 0, 1, 3)
        hint = QLabel("点方向启动。0% 为纯旋转。单路上限和每帧变化量在“旋转”页设置。")
        hint.setWordWrap(True)
        layout.addWidget(hint, 8, 0, 1, 3)
        return group

    def build_smooth_ui(self):
        """平滑控制区：缓启动与缓停止。"""
        group = QGroupBox("平滑控制区")
        layout = QGridLayout(group)

        self.ramp_enable_checkbox = QCheckBox("启用缓启动/缓停止")

        self.ramp_start_time_spin = QDoubleSpinBox()
        self.ramp_start_time_spin.setRange(0.0, 10.0)
        self.ramp_start_time_spin.setDecimals(2)
        self.ramp_start_time_spin.setSingleStep(0.1)
        self.ramp_start_time_spin.setValue(1.0)
        self.ramp_start_time_spin.setSuffix(" s")

        self.ramp_stop_time_spin = QDoubleSpinBox()
        self.ramp_stop_time_spin.setRange(0.0, 10.0)
        self.ramp_stop_time_spin.setDecimals(2)
        self.ramp_stop_time_spin.setSingleStep(0.1)
        self.ramp_stop_time_spin.setValue(0.5)
        self.ramp_stop_time_spin.setSuffix(" s")

        layout.addWidget(self.ramp_enable_checkbox, 0, 0, 1, 2)
        layout.addWidget(QLabel("缓启动时间"), 1, 0)
        layout.addWidget(self.ramp_start_time_spin, 1, 1)
        layout.addWidget(QLabel("缓停止时间"), 2, 0)
        layout.addWidget(self.ramp_stop_time_spin, 2, 1)

        return group

    def build_combined_ui(self):
        """组合控制区。"""
        group = QGroupBox("组合控制区")
        layout = QGridLayout(group)

        forward_button = QPushButton("旋转 + 前进")
        backward_button = QPushButton("旋转 + 后退")
        left_button = QPushButton("旋转 + 左移")
        right_button = QPushButton("旋转 + 右移")

        forward_button.clicked.connect(lambda: self.set_rotate_translate(90))
        backward_button.clicked.connect(lambda: self.set_rotate_translate(270))
        left_button.clicked.connect(lambda: self.set_rotate_translate(180))
        right_button.clicked.connect(lambda: self.set_rotate_translate(0))

        self.move_overlay_spin = QSpinBox()
        self.move_overlay_spin.setRange(0, 99)
        self.move_overlay_spin.setValue(10)
        self.move_overlay_spin.setSuffix(" %")
        self.move_overlay_spin.setToolTip("在每对线圈内重新分配交流幅值。0% 等同纯旋转，实际移动方向需实测")

        layout.addWidget(forward_button, 0, 0)
        layout.addWidget(backward_button, 0, 1)
        layout.addWidget(left_button, 1, 0)
        layout.addWidget(right_button, 1, 1)
        layout.addWidget(QLabel("平动调幅比例"), 2, 0)
        layout.addWidget(self.move_overlay_spin, 2, 1)
        self.combined_note = QLabel()
        self.combined_note.setWordWrap(True)
        layout.addWidget(self.combined_note, 3, 0, 1, 2)

        return group

    def build_pulse_ui(self):
        """单线圈点动测试区。"""
        group = QGroupBox("单线圈点动测试区")
        layout = QGridLayout(group)

        self.pulse_current_spin = QSpinBox()
        self.pulse_current_spin.setRange(0, CMD_MAX)
        self.pulse_current_spin.setValue(30)

        layout.addWidget(QLabel("点动电流"), 0, 0)
        layout.addWidget(self.pulse_current_spin, 0, 1, 1, 2)

        for i in range(6):
            button = QPushButton(f"a{i} 点动")
            button.pressed.connect(lambda idx=i: self.start_pulse(idx))
            button.released.connect(self.stop_pulse)
            layout.addWidget(button, 1 + i // 3, i % 3)

        return group

    def build_monitor_ui(self):
        """实时监控区。"""
        group = QGroupBox("实时监控区")
        layout = QVBoxLayout(group)

        status_layout = QGridLayout()
        self.output_notice = QLabel("六路数值为主机指令，未测量线圈电流")
        self.output_notice.setWordWrap(True)
        self.reset_stop_button = QPushButton("解除软件锁定")
        self.reset_stop_button.setToolTip("先排除驱动故障并独立确认安全。解除锁定不会启动输出")
        self.reset_stop_button.clicked.connect(self.reset_stop)
        self.reset_stop_button.hide()
        self.mode_status_label = QLabel("当前模式：停止 / Idle")
        self.direction_status_label = QLabel("方向：-")
        self.frequency_status_label = QLabel("频率：-")
        self.record_status_label = QLabel("录像：未开始")
        self.ramp_status_label = QLabel("缓启动/缓停止：关闭")

        status_layout.addWidget(self.mode_status_label, 0, 0)
        status_layout.addWidget(self.direction_status_label, 0, 1)
        status_layout.addWidget(self.frequency_status_label, 1, 0)
        status_layout.addWidget(self.record_status_label, 1, 1)
        status_layout.addWidget(self.ramp_status_label, 2, 0, 1, 2)

        current_layout = QGridLayout()
        for i in range(6):
            label = QLabel(f"a{i}: 00")
            label.setMinimumWidth(70)
            self.current_labels.append(label)
            current_layout.addWidget(label, i // 3, i % 3)

        self.verbose_command_log_checkbox = QCheckBox("显示实时串口命令")

        self.log_edit = QTextEdit()
        self.log_edit.setReadOnly(True)
        self.log_edit.setMinimumHeight(65)

        layout.addLayout(status_layout)
        notice_layout = QHBoxLayout()
        notice_layout.addWidget(self.output_notice, 1)
        notice_layout.addWidget(self.reset_stop_button)
        layout.addLayout(notice_layout)
        layout.addLayout(current_layout)
        layout.addWidget(self.verbose_command_log_checkbox)
        layout.addWidget(QLabel("输出日志"))
        layout.addWidget(self.log_edit, 1)

        return group

    def refresh_ports(self):
        """刷新串口列表，同时保留手动输入的 COM 号。"""
        try:
            current_text = self.port_combo.currentText().strip()
            ports = [port.device for port in serial.tools.list_ports.comports()]

            self.port_combo.blockSignals(True)
            self.port_combo.clear()
            if current_text and current_text not in ports:
                self.port_combo.addItem(current_text)
            for port in ports:
                self.port_combo.addItem(port)
            self.port_combo.setCurrentText(current_text)
            self.port_combo.blockSignals(False)

            self.log(f"串口列表已刷新：{', '.join(ports) if ports else '未发现串口'}")
        except Exception as exc:
            self.log(f"刷新串口失败：{exc}")

    def connect_serial(self):
        """重新连接前先停止，连接后保持零输出。"""
        port = self.port_combo.currentText().strip()
        if not port:
            self.log("请选择实际驱动板串口")
            return
        self.disconnect_serial()
        try:
            device = serial.Serial(port=port, baudrate=BAUD_RATE, timeout=0.1, write_timeout=0.05)
            self.controller.connect(device)
            self.last_error = None
            if self.controller.status()[-1]:
                self.refresh_output()
                return
            self.serial_status_label.setText(f"已打开 {port}")
            self.log(f"串口已打开：{port}，{BAUD_RATE} baud，STM32 {FRAME_BYTES} 字节。指令回显不代表实测电流")
            self.refresh_output()
        except Exception as exc:
            self.log(f"串口连接失败：{port}, {exc}")

    def disconnect_serial(self):
        self.controller.disconnect()
        self.serial_status_label.setText("未连接")
        self.refresh_output()

    def open_camera(self):
        """打开摄像头，失败时仅写日志。"""
        index = self.camera_index_spin.value()
        try:
            self.close_camera(silent=True)
            self.cap = cv2.VideoCapture(index)
            if not self.cap or not self.cap.isOpened():
                self.cap = None
                self.camera_status_label.setText("相机：打开失败")
                self.camera_label.setText("相机打开失败")
                self.log(f"相机打开失败：index={index}")
                return

            # Some drivers ignore these requests. Check the actual image at recording time.
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, VIDEO_SIZE[0])
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, VIDEO_SIZE[1])
            self.cap.set(cv2.CAP_PROP_FPS, VIDEO_FPS)
            self.camera_timer.setTimerType(Qt.PreciseTimer)
            self.camera_timer.start(round(1000 / VIDEO_FPS))
            self.camera_status_label.setText(f"相机：已打开 index={index} · 录像 720p / 30 FPS")
            self.log(f"相机已打开：index={index}，请求采集 1280×720 / 30 FPS")
        except Exception as exc:
            self.cap = None
            self.camera_status_label.setText("相机：打开失败")
            self.camera_label.setText("相机打开失败")
            self.log(f"相机打开异常：index={index}, {exc}")

    def close_camera(self, silent=False):
        """关闭摄像头并释放资源。"""
        try:
            was_open = bool(self.cap and self.cap.isOpened())
            if self.recording:
                self.stop_recording()
            self.camera_timer.stop()
            if self.cap and self.cap.isOpened():
                self.cap.release()
            self.cap = None
            self.latest_frame = None
            self.camera_label.clear()
            self.camera_label.setText("相机未打开")
            self.camera_status_label.setText("相机：未打开")
            if was_open and not silent:
                self.log("相机已关闭")
        except Exception as exc:
            self.log(f"关闭相机失败：{exc}")

    def update_camera_frame(self):
        """读取并显示一帧摄像头画面。"""
        try:
            if not self.cap or not self.cap.isOpened():
                return

            ret, frame = self.cap.read()
            if not ret:
                return

            if self.recording:
                try:
                    overlay = self.record_overlay_checkbox.isChecked()
                    motion, error = self.controller.video_frame(text_overlay=overlay)
                    if motion.mode != self.motion_mode:
                        self.motion_mode = motion.mode
                        self.update_mode_display()
                    video_frame = fit_recording_frame(frame)
                    if overlay:
                        prefix = f"#{self.video_log.frame_index}  "
                        if error:
                            prefix += "串口故障  "
                        elif z_scale(motion) < 1:
                            prefix += "限幅  "
                        elif motion.mode == "paper" or (motion.mode in ROTATION_MODES and motion.shape == "HeRMF"):
                            if motion.effective_gains() != motion.gains:
                                prefix += "限幅  "
                        elif motion.mode == "rotate_static" and static_overlay_plan(motion).scale < 1:
                            prefix += "限幅  "
                        video_frame = self.draw_recording_motion_overlay(video_frame, prefix)
                    self.video_writer.write(video_frame)
                except Exception as exc:
                    self.log(f"写入录像失败：{exc}")
                    self.stop_recording()
            self.latest_frame = frame.copy()

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            h, w, ch = rgb.shape
            qimg = QImage(rgb.data, w, h, ch * w, QImage.Format_RGB888)
            pixmap = QPixmap.fromImage(qimg)
            pixmap = pixmap.scaled(
                self.camera_label.size(),
                Qt.KeepAspectRatio,
                Qt.SmoothTransformation,
            )
            self.camera_label.setPixmap(pixmap)
        except Exception as exc:
            self.log(f"相机刷新失败：{exc}")

    def save_snapshot(self):
        """保存当前摄像头画面为 PNG。"""
        try:
            if not self.cap or not self.cap.isOpened():
                self.log("保存截图失败：相机未打开")
                return
            if self.latest_frame is None:
                self.log("保存截图失败：没有可用画面")
                return

            filename = f"snapshot_{time.strftime('%Y%m%d_%H%M%S')}.png"
            if cv2.imwrite(filename, self.latest_frame):
                self.log(f"保存截图：{filename}")
            else:
                self.log(f"保存截图失败：{filename}")
        except Exception as exc:
            self.log(f"保存截图异常：{exc}")

    def start_recording(self):
        """Open a matched AVI/CSV pair before accepting any frames."""
        if self.recording:
            self.log(f"录像已在进行：{self.video_filename}")
            return
        if not self.cap or not self.cap.isOpened():
            self.log("开始录像失败：相机未打开")
            return
        try:
            if self.latest_frame is None:
                ret, frame = self.cap.read()
                if not ret:
                    raise RuntimeError("没有可用画面")
                self.latest_frame = frame.copy()

            height, width = self.latest_frame.shape[:2]
            self.log(f"相机输入 {width}×{height}，录像 1280×720 / 30 FPS")
            filename = Path(datetime.now().strftime("video_%Y%m%d_%H%M%S_%f.avi")).resolve()
            if filename.exists():
                raise FileExistsError(filename)
            self.video_log = RecordingLog(filename.with_suffix(".csv"))
            self.video_filename = str(filename)
            self.video_writer = cv2.VideoWriter(
                str(filename), cv2.VideoWriter_fourcc(*"XVID"), VIDEO_FPS, VIDEO_SIZE
            )
            if not self.video_writer.isOpened():
                raise RuntimeError("无法打开视频文件")
            self.controller.begin_recording(self.video_log)
            self.recording = True
            self.log(f"录像与操作日志：{filename} / {self.video_log.path.name}")
            self.update_mode_display()
        except Exception as exc:
            self.stop_recording()
            self.log(f"开始录像失败：{exc}")

    def stop_recording(self):
        """Detach the log before draining the last batch and closing both files."""
        if self.recording:
            self.controller.end_recording()
        self.recording = False
        writer, log = self.video_writer, self.video_log
        self.video_writer = self.video_log = self.video_filename = None
        if writer is not None:
            try:
                writer.release()
            except Exception as exc:
                self.log(f"录像关闭失败：{exc}")
        if log is not None:
            try:
                log.close()
                self.log(f"日志已关闭：{log.path.name}，视频帧数 {log.frame_index + 1}")
            except Exception as exc:
                self.log(f"录像日志不完整：{exc}")
        self.update_mode_display()

    def reset_gains(self):
        # Publish only the final triple, even while the field is rotating.
        for spin in self.gain_spins:
            with QSignalBlocker(spin):
                spin.setValue(1.0)
        self.sync_motion(event="reset_gains")

    def apply_paper_preset(self, strength):
        ratios = paper_control.preset(self.paper_pair.currentIndex(), strength)
        for spin, value in zip(self.paper_spins, ratios):
            with QSignalBlocker(spin):
                spin.setValue(value)
        # Publish the triple atomically, with no restart or phase reset.
        self.sync_motion(event="paper_preset" if self.motion_mode == "paper" else "settings")

    def paper_motion(self, common):
        ratios = tuple(s.value() for s in self.paper_spins)
        equal = len(set(ratios)) == 1
        m = Motion(
            mode="paper", shape="paper_rmf" if equal else "paper_hermf",
            gains=tuple(r / paper_control.REFERENCE for r in ratios),
            frequency=self.paper_frequency.value(), amplitude=self.paper_amplitude.value(),
            clockwise=self.paper_direction == "CW", overlay=0, translation=0,
            maximum=common.maximum, delta=common.delta, period=common.period,
            ramp_up=common.ramp_up, ramp_down=common.ramp_down,
            z=self.paper_z.settings(),
        )
        effective = m.effective_gains()
        scale = z_scale(m)
        peaks = tuple(m.peak * g * scale for g in effective)
        samples = 1 / (m.frequency * m.period)
        self.paper_label = "RMF 纯旋转" if equal else "HeRMF 旋转 + 梯度"
        self.paper_ratio_text = "/".join(f"{r:g}" for r in ratios)
        note = f"{self.paper_label} · {samples:.1f} 帧/圈\n"
        if not max(peaks):
            note += "有效峰值为 0"
        else:
            note += ("同比缩放后" if effective != m.gains or scale < 1 else "目标") + "旋转峰值 "
            note += " / ".join(f"{v:.1f}" for v in peaks)
            if scale < 1:
                note += f" · Z 缩放 {scale:.1%}"
            if samples <= 2:
                note += "\n采样混叠，旋转方向无法保证"
            else:
                step = 2 * max(peaks) * (1 + abs(m.z.signed_pct) / 100) * math.sin(math.pi / samples)
                note += f"\n理论最大帧差 {step:.2f} / 上限 {m.delta}"
                if step > m.delta:
                    note += " · 可能限速"
        self.paper_note.setText(note)
        return m

    def static_overlay_motion(self, common):
        motion = replace(common, mode="rotate_static", shape="xy_bipolar",
                         frequency=self.static_overlay_frequency.value(),
                         clockwise=self.static_overlay_direction.currentData(),
                         amplitude=self.static_overlay_amplitude.value(),
                         static_overlay_pct=self.static_overlay_ratio.value(),
                         angle=self.static_overlay_angle_deg, overlay=0, translation=0,
                         gains=UNIT_GAINS, ratio=1.0, axis=0)
        plan = static_overlay_plan(motion)
        samples = 1 / (motion.frequency * motion.period)
        note = (f"{AXES[motion.angle]} · 整圈峰值 {plan.raw_peak:.1f} → "
                f"{plan.raw_peak * plan.scale:.1f} · {samples:.1f} 帧/圈")
        rotation_peak = plan.rotation_peak * plan.scale
        if plan.scale < 1:
            note += f"\n六路按 {plan.scale:.1%} 缩放"
        if rotation_peak and samples <= 2:
            note += "\n采样混叠，旋转方向无法保证"
        elif 2 * rotation_peak * math.sin(math.pi / samples) > motion.delta:
            note += "\n每帧变化可能受限，波形会失真"
        self.static_overlay_note.setText(note)
        return motion

    def sync_motion(self, *args, start=False, event="settings"):
        shape = self.shape_combo.currentData()
        ellipse = shape == "ellipse"
        hermf = shape == "HeRMF"
        self.ellipse_panel.setVisible(ellipse)
        self.gain_panel.setVisible(hermf)
        self.ratio_spin.setEnabled(ellipse)
        self.axis_spin.setEnabled(ellipse)
        smooth = self.is_ramp_enabled()
        motion = Motion(
            shape=shape,
            gains=tuple(s.value() for s in self.gain_spins) if hermf else UNIT_GAINS,
            mode=self.motion_mode, frequency=self.frequency_spin.value(),
            clockwise=self.rotate_direction == "CW",
            amplitude=self.rotation_amplitude_spin.value(),
            ratio=self.ratio_spin.value() if ellipse else 1.0,
            axis=self.axis_spin.value() if ellipse else 0.0,
            translation=self.translation_current_spin.value(),
            angle=self.translation_angle_deg if self.motion_mode == "translate" else self.rotate_translate_angle_deg,
            overlay=self.move_overlay_spin.value(), pulse=self.pulse_current_spin.value(),
            coil=self.pulse_coil_index, maximum=self.max_current_spin.value(),
            delta=self.max_delta_spin.value(), period=self.rate_combo.currentData(),
            ramp_up=self.ramp_start_time_spin.value() if smooth else 0.0,
            ramp_down=self.ramp_stop_time_spin.value() if smooth else 0.0,
            z=self.rotation_z.settings() if self.motion_mode == "rotate" else ZCompensation(),
        )
        effective = motion.effective_gains()
        peak = round(motion.peak * max(effective))
        peak += round(peak * (motion.steering_pct / 100))
        preview = (motion if motion.mode == "rotate_translate" else
                   replace(motion, mode="rotate", z=self.rotation_z.settings()))
        scale = z_scale(preview)
        peak = round(peak * scale)
        peak += abs(preview.z.offset(peak))
        samples = 1 / (motion.frequency * motion.period)
        note = f"双极上限 ±{peak} · 约 {samples:.1f} 帧/圈"
        if scale < 1:
            note += f" · Z 缩放 {scale:.1%}"
        if not peak:
            note += "\n有效峰值为 0"
        elif samples <= 2:
            note += "\n采样混叠，旋转方向无法保证"
        elif 2 * peak * math.sin(math.pi / samples) > motion.delta:
            note += "\n每帧变化量可能受限，波形会失真"
        elif hermf and len(set(effective)) > 1:
            note += "\n不等增益可能产生垂直场分量"
        self.xy_note.setText(note)
        combined = f"{self.shape_combo.currentText()}  ·  {motion.frequency:g} Hz  ·  峰峰值 {motion.amplitude}"
        if motion.mode == "rotate_translate":
            combined += "\n" + note
        self.combined_note.setText(combined)
        if hermf:
            limited = effective != motion.gains
            self.gain_note.setText("限幅 " + " / ".join(f"{g:.3f}" for g in effective)
                                   if limited else "双极交流 · 0 倍关闭该对")
            self.gain_note.setStyleSheet("color: #e58625; font-weight: bold" if limited else "")
            self.display_gains = effective
        paper = self.paper_motion(motion)
        static_overlay = self.static_overlay_motion(motion)
        if self.motion_mode == "paper":
            motion = paper
        elif self.motion_mode == "rotate_static":
            motion = static_overlay
        elif self.motion_mode == "static_translate":
            motion = replace(motion, shape="static_field_gradient", angle=self.static_angle_deg,
                             frequency=0, clockwise=False, amplitude=0, translation=0, overlay=0,
                             gains=UNIT_GAINS, ratio=1.0, axis=0)
        self.controller.set_motion(motion, start=start, event=event)
        self.update_mode_display()

    def log_shape_change(self, index):
        if self.motion_mode in ROTATION_MODES:
            self.log(self.get_recording_motion_text())

    def start_motion(self, mode):
        if self.controller.latched:
            self.log("软件急停锁定中，启动已拒绝")
            return
        self.motion_mode = mode
        self.sync_motion(start=True)
        self.refresh_output()
        self.log(self.get_recording_motion_text())

    def set_translate(self, angle_deg):
        if self.motion_mode == "translate" and self.translation_angle_deg == angle_deg:
            return self.stop_all()
        self.translation_angle_deg = angle_deg
        self.start_motion("translate")

    def set_rotate(self, direction):
        if self.motion_mode == "rotate" and self.rotate_direction == direction:
            return self.stop_all()
        self.rotate_direction = direction
        self.start_motion("rotate")

    def set_paper(self, direction):
        if self.motion_mode == "paper" and self.paper_direction == direction:
            return self.stop_all()
        self.paper_direction = direction
        self.start_motion("paper")

    def set_static_translate(self, angle_deg):
        self.static_angle_deg = angle_deg
        if self.motion_mode == "static_translate":
            self.sync_motion()
        else:
            self.start_motion("static_translate")

    def set_static_overlay(self, angle_deg):
        self.static_overlay_angle_deg = angle_deg
        if self.motion_mode == "rotate_static":
            self.sync_motion()
        else:
            self.start_motion("rotate_static")

    def set_rotate_translate(self, angle_deg):
        if self.motion_mode == "rotate_translate" and self.rotate_translate_angle_deg == angle_deg:
            return self.stop_all()
        self.rotate_translate_angle_deg = angle_deg
        self.start_motion("rotate_translate")

    def start_pulse(self, coil_index):
        self.pulse_coil_index = coil_index
        self.start_motion("pulse")

    def stop_pulse(self):
        self.stop_all(force_immediate=True, event="pulse_release")

    def stop_all(self, force_immediate=False, event="stop"):
        self.controller.stop(immediate=force_immediate, event=event)
        self.refresh_output()
        self.log(self.get_recording_motion_text())

    def emergency_stop(self):
        self.stop_all(force_immediate=True, event="emergency_stop")

    def stop_and_reset_board(self):
        if self.controller.stop_and_reset_board():
            self.log("已请求 STM32 复位，等待新版固件的重启回执")
        self.refresh_output()

    def reset_stop(self):
        if self.controller.reset_stop():
            self.log("已解除软件锁定，未启动输出。实际电流需独立确认")
        self.refresh_output()

    def refresh_output(self):
        if self.recording:
            try:
                self.video_log.flush()
            except Exception as exc:
                self.log(f"日志写入失败，停止录像：{exc}")
                self.stop_recording()
        reset = self.controller.poll_board_reset()
        if reset == "booted":
            self.log("已收到 STM32 软件复位启动回执，输出保持锁定。回执不代表实测电流")
        mode, currents, rate, connected, error = self.controller.status()
        waiting = reset == "waiting"
        self.board_reset_button.setEnabled(connected and not error and not waiting)
        latched = self.controller.latched
        self.motion_tabs.setEnabled(not latched and not error)
        self.reset_stop_button.setVisible(latched)
        self.reset_stop_button.setEnabled(latched and not error and not waiting)
        if error:
            notice = "输出未知，请独立断电。排除故障后再重连"
        elif waiting:
            notice = "已锁定 · 等待 STM32 复位回执，电流未确认"
        elif latched:
            notice = "软件急停已锁定 · 未确认断流，请独立断电"
        elif connected and mode == "idle":
            notice = "主机已发零指令 · 未确认实际断流"
        elif connected:
            notice = "六路数值为主机指令，未测量线圈电流"
        else:
            notice = "串口未连接，仅显示预览。设备实际输出未知"
        self.output_notice.setText(notice)
        self.output_notice.setStyleSheet("color: #c32727; font-weight: bold" if latched or error else "")
        if self.motion_mode != mode:
            self.motion_mode = mode
            self.update_mode_display()
        if error:
            if error != self.last_error:
                self.log(error)
                self.last_error = error
            self.serial_status_label.setText("故障，请重连")
            self.rate_label.setText("输出未知")
            for i, label in enumerate(self.current_labels):
                label.setText(f"a{i}: —")
            return
        if connected:
            self.rate_label.setText(f"写入 {rate:.1f} Hz" if rate else "写入 —")
        else:
            self.rate_label.setText("仅预览")
        self.update_current_display(currents)
        now = time.monotonic()
        if (self.verbose_command_log_checkbox.isChecked() and mode != "idle"
                and now - self.last_command_log_time >= 0.5):
            prefix = "写入" if connected else "预览"
            self.log(f"{prefix}：{encode(currents).decode().strip()}")
            self.last_command_log_time = now

    def update_current_display(self, currents):
        """更新 a0-a5 当前输出电流显示。"""
        for i, value in enumerate(currents):
            if i < len(self.current_labels):
                self.current_labels[i].setText(f"a{i}: {int(value):+03d}")

    def log(self, text):
        """追加日志，并限制最大行数。"""
        timestamp = time.strftime("%H:%M:%S")
        self.log_lines.append(f"[{timestamp}] {text}")
        if len(self.log_lines) > 300:
            self.log_lines = self.log_lines[-300:]

        if hasattr(self, "log_edit"):
            self.log_edit.setPlainText("\n".join(self.log_lines))
            self.log_edit.verticalScrollBar().setValue(self.log_edit.verticalScrollBar().maximum())

    def is_ramp_enabled(self):
        """读取缓启动/缓停止开关状态。"""
        return hasattr(self, "ramp_enable_checkbox") and self.ramp_enable_checkbox.isChecked()

    def angle_to_name(self, angle_deg):
        """将方向角转换为界面显示文字。"""
        names = {
            0: "右移",
            90: "前进",
            180: "左移",
            270: "后退",
        }
        return names.get(int(angle_deg), f"{angle_deg}°")

    def angle_to_recording_name(self, angle_deg):
        """将方向角转换为录像叠字中的平动方向。"""
        names = {
            0: "向右",
            90: "向前",
            180: "向左",
            270: "向后",
        }
        return names.get(int(angle_deg), f"{angle_deg}°方向")

    def rotation_detail(self):
        shape = self.shape_combo.currentData()
        if shape == "ellipse":
            return f"  b/a={self.ratio_spin.value():.2f}  {self.axis_spin.value():g}°"
        if shape == "HeRMF":
            return "  CP " + "/".join(f"{g:.3f}" for g in self.display_gains)
        return ""

    def get_recording_motion_text(self):
        """生成写入录像画面的当前运动模式文字。"""
        if self.motion_mode == "static_translate":
            return f"纯平动 {self.angle_to_recording_name(self.static_angle_deg)} {AXES[self.static_angle_deg]}"
        if self.motion_mode == "rotate_static":
            return (f"旋转＋定向 {self.static_overlay_direction.currentText()} "
                    f"{self.static_overlay_frequency.value():g} Hz "
                    f"峰峰 {self.static_overlay_amplitude.value()}  "
                    f"{AXES[self.static_overlay_angle_deg]} {self.static_overlay_ratio.value()}%")
        if self.motion_mode == "paper":
            direction = "顺时针" if self.paper_direction == "CW" else "逆时针"
            return (f"论文 {self.paper_label} {direction}  {self.paper_frequency.value():g} Hz"
                    f"  CP {self.paper_ratio_text}  {self.paper_z.summary()}")
        if self.motion_mode == "translate":
            return f"{self.angle_to_recording_name(self.translation_angle_deg)}平动"
        if self.motion_mode in ROTATION_MODES:
            direction = "顺时针" if self.rotate_direction == "CW" else "逆时针"
            shape = self.shape_combo.currentText().split()[0]
            text = f"XY双极{shape}{direction}  {self.frequency_spin.value():g} Hz{self.rotation_detail()}"
            if self.motion_mode == "rotate_translate":
                text += f" + {self.angle_to_recording_name(self.rotate_translate_angle_deg)} {self.move_overlay_spin.value()}%"
            else:
                text += "  " + self.rotation_z.summary()
            return text
        if self.motion_mode == "pulse":
            return f"a{self.pulse_coil_index} 点动"
        if self.motion_mode == "ramp_stop":
            return "缓停止"
        if self.controller.latched:
            return "软件锁定 · 电流未确认"
        return "停止指令"

    def draw_recording_motion_overlay(self, frame, prefix=""):
        """在录像帧右下角绘制当前运动模式。"""
        text = prefix + self.get_recording_motion_text()
        if not text:
            return frame

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        height, width = rgb.shape[:2]
        qimg = QImage(rgb.data, width, height, 3 * width, QImage.Format_RGB888).copy()

        painter = QPainter(qimg)
        try:
            base_size = max(18, min(width, height) // 24)
            margin = max(12, min(width, height) // 40)
            padding_x = max(12, base_size // 2)
            padding_y = max(8, base_size // 3)
            max_text_width = width - 2 * (margin + padding_x)

            font = QFont("Microsoft YaHei")
            font.setBold(True)
            font.setPixelSize(base_size)
            painter.setFont(font)
            metrics = painter.fontMetrics()

            while metrics.horizontalAdvance(text) > max_text_width and font.pixelSize() > 12:
                font.setPixelSize(font.pixelSize() - 1)
                painter.setFont(font)
                metrics = painter.fontMetrics()

            text_width = metrics.horizontalAdvance(text)
            text_height = metrics.height()
            rect_width = text_width + 2 * padding_x
            rect_height = text_height + 2 * padding_y
            x = width - rect_width - margin
            y = height - rect_height - margin

            painter.fillRect(x, y, rect_width, rect_height, QColor(0, 0, 0, 150))
            painter.setPen(QColor(255, 255, 255))
            painter.drawText(x + padding_x, y + padding_y + metrics.ascent(), text)
        finally:
            painter.end()

        bytes_per_line = qimg.bytesPerLine()
        buffer = np.frombuffer(qimg.bits(), dtype=np.uint8).reshape((height, bytes_per_line))
        rgb_overlay = buffer[:, : width * 3].reshape((height, width, 3)).copy()
        return cv2.cvtColor(rgb_overlay, cv2.COLOR_RGB2BGR)

    def update_mode_display(self, *args):
        """更新实时监控区中的模式、方向、频率、录像和平滑状态。"""
        if not hasattr(self, "mode_status_label"):
            return

        mode_names = {
            "idle": "主机空闲",
            "paper": "论文 " + self.paper_label,
            "static_translate": "纯平动",
            "rotate_static": "旋转＋定向",
            "translate": "平动",
            "rotate": self.shape_combo.currentText().split()[0] + "旋转",
            "rotate_translate": self.shape_combo.currentText().split()[0] + "旋转 + 平动",
            "pulse": "单线圈点动",
            "ramp_stop": "缓停止",
        }
        mode_text = mode_names.get(self.motion_mode, self.motion_mode)

        if self.motion_mode == "paper":
            direction_text = "顺时针" if self.paper_direction == "CW" else "逆时针"
            direction_text += "  CP " + self.paper_ratio_text
        elif self.motion_mode == "static_translate":
            direction_text = self.angle_to_recording_name(self.static_angle_deg)
        elif self.motion_mode == "rotate_static":
            direction_text = (f"{self.static_overlay_direction.currentText()} · "
                              f"{AXES[self.static_overlay_angle_deg]} {self.static_overlay_ratio.value()}%")
        elif self.motion_mode == "translate":
            direction_text = self.angle_to_name(self.translation_angle_deg)
        elif self.motion_mode == "rotate":
            direction_text = "顺时针" if self.rotate_direction == "CW" else "逆时针"
            direction_text += self.rotation_detail()
        elif self.motion_mode == "rotate_translate":
            rotate_text = "顺时针" if self.rotate_direction == "CW" else "逆时针"
            direction_text = f"{rotate_text}{self.rotation_detail()} + {self.angle_to_name(self.rotate_translate_angle_deg)}"
        elif self.motion_mode == "pulse":
            direction_text = f"a{self.pulse_coil_index} 点动"
        elif self.motion_mode == "ramp_stop":
            direction_text = "输出衰减中"
        else:
            direction_text = "-"

        frequency = self.paper_frequency if self.motion_mode == "paper" else self.frequency_spin
        frequency_text = f"{frequency.value():.2f} Hz"
        if self.motion_mode == "static_translate":
            frequency_text = "—"
        elif self.motion_mode == "rotate_static":
            frequency_text = f"{self.static_overlay_frequency.value():.2f} Hz"
        record_text = "录制中 · CSV 同步" if self.recording else "未开始"
        if self.is_ramp_enabled():
            ramp_text = (
                f"开启，启动 {self.ramp_start_time_spin.value():.2f}s / "
                f"停止 {self.ramp_stop_time_spin.value():.2f}s"
            )
        else:
            ramp_text = "关闭"

        if self.motion_mode == "rotate":
            mode_text += " · " + self.rotation_z.summary()
        elif self.motion_mode == "paper":
            mode_text += " · " + self.paper_z.summary()
        self.mode_status_label.setText(f"当前模式：{mode_text}")
        self.direction_status_label.setText(f"方向：{direction_text}")
        self.frequency_status_label.setText(f"频率：{frequency_text}")
        self.record_status_label.setText(f"录像：{record_text}")
        self.ramp_status_label.setText(f"缓启动/缓停止：{ramp_text}")

    def closeEvent(self, event):
        self.monitor_timer.stop()
        self.controller.close()
        self.close_camera(silent=True)
        event.accept()


if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = MicroClusterManualControlGUI()
    window.show()
    sys.exit(app.exec())
