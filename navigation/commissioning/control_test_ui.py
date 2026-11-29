"""Chinese desktop panel for wheelchair control commissioning."""

import argparse
from pathlib import Path
import signal
import sys

from PyQt5 import QtCore, QtWidgets

from navigation.commissioning.control_test import (
    PORT as DEFAULT_PORT,
    ROOT,
    VEHICLE as DEFAULT_VEHICLE_PROFILE,
    ControlTestRun,
    default_ramp,
    plan_test,
)


DEFAULT_OUTPUT_ROOT = ROOT / "outputs/navigation/control_tests"
DEFAULT_HOLD_S = 2.0
RETEST_PRESETS = (
    ("前进 0.40 后归零", 0.40, 0.0),
    ("前进左弧 0.20 / +0.30", 0.20, 0.30),
    ("前进右弧 0.20 / −0.30", 0.20, -0.30),
)
PRESET_ROWS = (
    (("前进 0.10", 0.10, 0.0), ("前进 1.00", 1.00, 0.0), ("前进 1.20", 1.20, 0.0)),
    (("倒退 −0.10", -0.10, 0.0), ("倒退 −0.30", -0.30, 0.0), ("倒退 −0.40", -0.40, 0.0)),
    (("原地左转 +0.20", 0.0, 0.20), ("原地左转 +0.40", 0.0, 0.40), ("原地左转 +1.00", 0.0, 1.00)),
    (("原地右转 −0.20", 0.0, -0.20), ("原地右转 −0.40", 0.0, -0.40), ("原地右转 −1.00", 0.0, -1.00)),
)
MANEUVERS = {
    "forward": "前进",
    "reverse": "倒退",
    "spin_left": "原地左转",
    "spin_right": "原地右转",
    "combined": "平移并转向",
}
RUN_LABELS = {"preview": "软件预览", "live": "实机测量"}


def plain_label(text=""):
    label = QtWidgets.QLabel(text)
    label.setTextFormat(QtCore.Qt.PlainText)
    label.setWordWrap(True)
    return label


def numeric_field(value, minimum, maximum, step):
    field = QtWidgets.QDoubleSpinBox()
    field.setDecimals(3)
    field.setRange(minimum, maximum)
    field.setSingleStep(step)
    field.setValue(value)
    return field


class ControlTestWindow(QtWidgets.QWidget):
    def __init__(self, output_root, *, vehicle_profile=DEFAULT_VEHICLE_PROFILE, port=DEFAULT_PORT):
        super().__init__()
        self.output_root = output_root
        self.vehicle_profile = vehicle_profile
        self.port = port
        self.plan = None
        self.run = None
        self.session = None
        self.mode = None
        self.ready_to_pulse = False
        self.pulse_locked = False
        self.stop_requested = False
        self.closing = False
        self.signal_close_requested = False

        self.setWindowTitle("轮椅速度测试")
        self.resize(780, 660)
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(20, 20, 20, 20)
        layout.setSpacing(12)

        self.parameters = QtWidgets.QGroupBox("指令参数")
        fields = QtWidgets.QFormLayout(self.parameters)
        for label, rows, select in (
            ("补测项目", (RETEST_PRESETS,), self.set_retest),
            ("测试项目", PRESET_ROWS, self.set_velocity),
        ):
            presets = QtWidgets.QGridLayout()
            for row, choices in enumerate(rows):
                for column, (name, linear, angular) in enumerate(choices):
                    button = QtWidgets.QPushButton(name)
                    button.clicked.connect(lambda _checked, v=linear, w=angular, apply=select: apply(v, w))
                    presets.addWidget(button, row, column)
            fields.addRow(label, presets)
        self.floor = QtWidgets.QComboBox()
        self.floor.addItem("二楼", "floor2")
        self.floor.addItem("一楼", "floor1")
        fields.addRow("实机所在楼层", self.floor)
        self.linear = numeric_field(0.10, -999.999, 999.999, 0.05)
        self.angular = numeric_field(0.0, -999.999, 999.999, 0.05)
        linear_accel, angular_accel = default_ramp(self.vehicle_profile)
        self.linear_defaults = (linear_accel, default_ramp(self.vehicle_profile, target_linear=-1.)[0])
        self.ramp_reverse = False
        self.linear_accel = numeric_field(linear_accel, 0.001, 999.999, 0.05)
        self.angular_accel = numeric_field(angular_accel, 0.001, 999.999, 0.05)
        self.hold = numeric_field(DEFAULT_HOLD_S, 0.0, 999.999, 0.1)
        self.hold.setToolTip("达标判断需要目标保持期间连续有效的 1 秒记录。")
        fields.addRow("线速度 v（m/s，正前进、负倒退）", self.linear)
        fields.addRow("角速度 ω（rad/s，正左转、负右转）", self.angular)
        fields.addRow("线加速度设定（m/s²）", self.linear_accel)
        fields.addRow("角加速度设定（rad/s²）", self.angular_accel)
        fields.addRow("目标指令计划保持时间（s）", self.hold)
        layout.addWidget(self.parameters)

        self.request = plain_label()
        self.timing = plain_label()
        self.admission = plain_label()
        layout.addWidget(self.request)
        layout.addWidget(self.timing)
        layout.addWidget(self.admission)

        layout.addWidget(plain_label(
            "首次准备实机测试时，在 RViz 确认雷达位姿。每段通过起点检查并开始录包后，"
            "点击“开始本段发令”。如需重新定位或切换楼层，先结束定位会话。"
        ))
        self.ready = QtWidgets.QCheckBox("我已确认现场具备实机测试条件")
        layout.addWidget(self.ready)
        layout.addWidget(plain_label("轮椅空载、静止，摇杆居中。清空本次运动和制动范围，现场人员须能立即物理停车。"))

        self.preview_button = QtWidgets.QPushButton("软件预览")
        self.live_button = QtWidgets.QPushButton("准备实机测试")
        self.pulse_button = QtWidgets.QPushButton("开始本段发令")
        self.pulse_button.setAutoDefault(False)
        self.pulse_button.setDefault(False)
        self.stop_button = QtWidgets.QPushButton("停止本段")
        self.end_session_button = QtWidgets.QPushButton("结束定位会话")
        actions = QtWidgets.QHBoxLayout()
        for button in (self.preview_button, self.live_button, self.pulse_button, self.stop_button,
                       self.end_session_button):
            button.setMinimumHeight(34)
            actions.addWidget(button)
        layout.addLayout(actions)

        result = QtWidgets.QGroupBox("运行状态")
        result_layout = QtWidgets.QVBoxLayout(result)
        self.status = plain_label("等待启动")
        self.session_status = plain_label()
        self.output = plain_label()
        self.output.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
        self.output.hide()
        result_layout.addWidget(self.status)
        result_layout.addWidget(self.session_status)
        result_layout.addWidget(self.output)
        layout.addWidget(result)

        self.measurements = QtWidgets.QGroupBox("本段实机记录")
        metrics_grid = QtWidgets.QGridLayout(self.measurements)
        metrics_grid.addWidget(plain_label("峰值"), 0, 1)
        metrics_grid.addWidget(plain_label("最佳连续 1 秒均值"), 0, 2)
        self.metric_labels = {}
        for row, key, source, response_title in (
            (1, "wire", "串口写入目标", "指令响应"),
            (3, "pose", "雷达定位估算", "车体响应"),
        ):
            peak = plain_label()
            mean = plain_label()
            response = plain_label()
            self.metric_labels[key] = peak, mean, response
            metrics_grid.addWidget(plain_label(source), row, 0)
            metrics_grid.addWidget(peak, row, 1)
            metrics_grid.addWidget(mean, row, 2)
            metrics_grid.addWidget(plain_label(response_title), row + 1, 0)
            metrics_grid.addWidget(response, row + 1, 1, 1, 2)
        metrics_grid.setColumnStretch(1, 1)
        metrics_grid.setColumnStretch(2, 1)
        self.measurements.hide()
        layout.addWidget(self.measurements)
        layout.addStretch()

        self.linear.valueChanged.connect(self.update_ramp_direction)
        for field in (self.linear, self.angular, self.linear_accel, self.angular_accel, self.hold):
            field.valueChanged.connect(self.update_plan)
            field.lineEdit().textEdited.connect(lambda: self.ready.setChecked(False))
        self.floor.currentIndexChanged.connect(lambda: self.ready.setChecked(False))
        self.ready.toggled.connect(self.update_buttons)
        self.preview_button.clicked.connect(lambda: self.start_run("preview"))
        self.live_button.clicked.connect(lambda: self.start_run("live"))
        self.pulse_button.clicked.connect(self.start_pulse)
        self.stop_button.clicked.connect(self.stop_run)
        self.end_session_button.clicked.connect(self.end_session)
        self.timer = QtCore.QTimer(self)
        self.timer.timeout.connect(self.poll_run)
        self.timer.start(100)
        self.update_plan()

    def update_ramp_direction(self, linear):
        reverse = linear < 0
        if reverse != self.ramp_reverse:
            old_default = self.linear_defaults[self.ramp_reverse]
            self.ramp_reverse = reverse
            if self.linear_accel.value() == old_default:
                self.linear_accel.setValue(self.linear_defaults[reverse])

    def set_velocity(self, linear, angular):
        self.linear.setValue(linear)
        self.angular.setValue(angular)

    def set_retest(self, linear, angular):
        linear_accel, angular_accel = default_ramp(self.vehicle_profile, target_linear=linear)
        self.linear_accel.setValue(linear_accel)
        self.angular_accel.setValue(angular_accel)
        self.hold.setValue(DEFAULT_HOLD_S)
        self.set_velocity(linear, angular)

    def update_plan(self):
        self.ready.setChecked(False)
        try:
            self.plan = plan_test(
                self.linear.value(), self.angular.value(), self.hold.value(),
                vehicle_profile=self.vehicle_profile,
                linear_accel_mps2=self.linear_accel.value(),
                angular_accel_rps2=self.angular_accel.value(),
            )
        except (ValueError, OSError) as error:
            self.plan = None
            self.request.setText(f"参数无效。{error}")
            self.timing.clear()
            self.admission.clear()
        else:
            requested = self.plan["requested"]
            maneuver = self.plan["maneuver"]
            self.request.setText(
                f"请求 {MANEUVERS.get(maneuver, maneuver)}    "
                f"v {requested['linear_mps']:+.3f} m/s    "
                f"ω {requested['angular_rps']:+.3f} rad/s"
            )
            timing = self.plan["timing"]
            self.timing.setText(
                f"预计指令升速 {timing['ramp_s']:.3f} s，"
                f"到达目标后计划保持 {timing['target_hold_s']:.3f} s，"
                f"预计总发令时间 {timing['total_s']:.3f} s，"
                f"最长发令窗口 {timing['max_total_s']:.3f} s。实际升速和保持以串口写入记录为准。"
            )
            limits = self.plan.get("combined_limits" if maneuver == "combined" else "command_limits")
            detail = self.plan["live_reason"]
            if limits:
                scope = "组合动作" if maneuver == "combined" else "单轴试验"
                detail += (f" {scope}范围：前进 {limits['max_forward_mps']:.2f}、"
                           f"倒车 {limits['max_reverse_mps']:.2f} m/s，转向 ±{limits['max_angular_rps']:.2f} rad/s。")
            self.admission.setText(detail)
            stop = self.plan.get("nominal_stop")
            if self.plan["live_available"] and stop:
                travel = (f"转过 {abs(stop['yaw_rad']):.2f} rad" if maneuver.startswith("spin") else
                          f"行驶 {abs(stop['travel_m']):.2f} m")
                extra = "，速率超出手柄样本范围" if stop["outside_sampled_speeds"] else ""
                self.timing.setText(self.timing.text() +
                    f" 从目标速度开始减速，手柄模型估计 {stop['duration_s']:.2f} s、{travel}{extra}。")
        self.update_buttons()

    def can_start_pulse(self):
        return (
            self.run is not None and self.mode == "live" and self.ready_to_pulse
            and not self.stop_requested and not self.closing and not self.pulse_locked
        )

    def update_buttons(self):
        idle = self.run is None and not self.closing
        session_ending = self.session is not None and self.session.ending_at is not None
        valid = self.plan is not None
        live_available = valid and self.plan["live_available"]
        self.parameters.setEnabled(idle)
        self.floor.setEnabled(idle and self.session is None)
        self.ready.setEnabled(idle and live_available and not session_ending)
        self.preview_button.setEnabled(idle and valid)
        self.live_button.setEnabled(idle and live_available and self.ready.isChecked() and not session_ending)
        self.pulse_button.setEnabled(self.can_start_pulse())
        self.stop_button.setEnabled(self.run is not None and not self.stop_requested)
        self.end_session_button.setEnabled(idle and self.session is not None and not session_ending)

    def start_run(self, mode):
        if self.run is not None or self.closing or self.plan is None:
            return
        if mode == "live" and (not self.plan["live_available"] or not self.ready.isChecked() or
                               (self.session is not None and self.session.ending_at is not None)):
            return
        self.mode = mode
        self.ready_to_pulse = False
        self.pulse_locked = False
        self.stop_requested = False
        self.output.clear()
        self.output.hide()
        self.measurements.hide()
        self.status.setText(f"{RUN_LABELS[mode]}正在启动")
        try:
            self.run = ControlTestRun(
                self.output_root, mode, self.plan, vehicle_profile=self.vehicle_profile, port=self.port,
                floor=self.floor.currentData(), session=self.session if mode == "live" else None,
            )
            self.update_buttons()
            self.run.start()
            if mode == "live":
                self.session = self.run.session
        except Exception as error:
            self.run = None
            self.status.setText(f"{RUN_LABELS[mode]}启动失败。{error}")
        self.ready.setChecked(False)
        self.update_buttons()

    def start_pulse(self):
        if not self.can_start_pulse():
            return
        self.pulse_locked = True
        self.update_buttons()
        try:
            self.run.begin_pulse()
        except Exception as error:
            self.stop_run()
            self.status.setText(f"无法开始本段发令。{error}")
        else:
            self.status.setText("已请求开始本段发令，等待运行时确认。")

    def stop_run(self):
        if self.run is None or self.stop_requested:
            return
        self.pulse_locked = True
        self.update_buttons()
        try:
            self.run.stop()
        except Exception as error:
            self.status.setText(f"发送停止请求失败。{error}")
            return
        self.stop_requested = True
        self.status.setText("已请求停止本段，正在等待读取底盘状态并保存录包。")
        self.update_buttons()

    def end_session(self):
        if self.session is None:
            return
        self.ready.setChecked(False)
        self.session.end()
        self.poll_session()
        self.update_buttons()

    def poll_session(self):
        if self.session is None:
            return
        session = self.session
        if session.active_run is None and session.poll():
            self.session = None
            self.ready.setChecked(False)
            self.session_status.setText(session.end_reason or "定位会话已退出，下次需重新选择初始位姿。")
            return
        if session.ending_at is not None:
            self.session_status.setText("正在结束定位会话。")
        elif session.token is not None:
            self.session_status.setText(f"{self.floor.currentText()}定位会话已保留。")
        else:
            self.session_status.setText(f"正在建立{self.floor.currentText()}定位会话。")

    def poll_run(self):
        if self.signal_close_requested:
            self.signal_close_requested = False
            self.close()
        if self.run is None:
            self.poll_session()
            if self.closing and self.session is None:
                self.close()
            self.update_buttons()
            return
        try:
            state = self.run.poll()
        except Exception as error:
            self.stop_run()
            self.status.setText(f"读取{RUN_LABELS[self.mode]}状态失败。{error}")
            return
        self.ready_to_pulse = not state["done"] and state.get("ready_to_pulse") is True
        mode_label = RUN_LABELS[self.mode]
        if self.stop_requested and not state["done"]:
            mode_label += "正在停止"
        self.status.setText(f"{mode_label} · {state['message']}")
        if state.get("output"):
            text = f"记录目录\n{state['output']}"
            if state.get("saved_bag"):
                relative = Path(state["saved_bag"]).relative_to(state["output"])
                text += f"\n已校验的 bag（相对记录目录）\n{relative}"
            self.output.setText(text)
            self.output.show()
        if state["done"]:
            if self.mode == "live" and state.get("metrics"):
                self.show_metrics(state["metrics"])
            self.run = None
            if self.closing and self.session is None:
                self.close()
        self.poll_session()
        self.update_buttons()

    def show_metrics(self, metrics):
        for key, (peak, mean, response) in self.metric_labels.items():
            record = metrics.get(key, {})
            peak.setText(self.metric_text(record, "linear_mps", "angular_rps", "reason"))
            mean.setText(self.metric_text(
                record, "linear_mean_1s_mps", "angular_mean_1s_rps", "mean_1s_reason",
            ))
            response.setText(self.response_text(key, record, metrics.get("target_hold_s")))
            if key == "pose":
                braking = metrics.get("braking") or {}
                axis = "angular" if self.plan["maneuver"].startswith("spin") else "linear"
                measured = braking.get(axis)
                if measured and self.plan["maneuver"] != "combined":
                    rate = measured.get("mean_deceleration")
                    label = (f"归零后 90% 至 10% 减速 {measured['fall_90_10_s']:.2f} s，"
                             f"平均 {rate:.2f} {measured['deceleration_unit']}" if rate is not None else
                             "归零减速未测出：" + str(measured.get("reason") or "证据不足"))
                    response.setText(response.text() + "\n" + label)
        self.measurements.show()

    def response_text(self, source, record, target_hold_s):
        delay_label = "发令至首个同向串口写入" if source == "wire" else "首个同向串口写入至定位确认起步"
        delay = record.get("startup_delay_s")
        if delay is None:
            reason = record.get("startup_delay_reason") or "缺少有效记录"
            lines = [f"{delay_label}未测得（{reason}）"]
        else:
            lines = [f"{delay_label} {delay:.3f} s"]
        if source == "wire":
            hold_duration = "未测得" if target_hold_s is None else f"{target_hold_s:.3f} s"
            lines.append(f"串口目标最长连续保持 {hold_duration}")
        for axis, target_key, label, speed_unit in (
            ("linear", "linear_mps", "线速度", "m/s"),
            ("angular", "angular_rps", "角速度", "rad/s"),
        ):
            if self.plan["requested"][target_key] == 0:
                continue
            axis_response = record.get(f"{axis}_response", {})
            rise = axis_response.get("rise_10_90_s")
            acceleration = axis_response.get("mean_acceleration")
            if rise is None or acceleration is None:
                reason = axis_response.get("rise_reason") or "缺少有效记录"
                lines.append(f"{label}上升未测得（{reason}）")
            else:
                rise_detail = f"{label} 10%–90% 上升 {rise:.3f} s，平均加速度 {acceleration:+.3f} {speed_unit}²"
                plateau = axis_response.get("plateau_speed")
                if plateau is not None:
                    rise_detail += f"，稳定速度 {plateau:+.3f} {speed_unit}"
                lines.append(rise_detail)
            hold_reached = axis_response.get("hold_reached")
            hold_state = {True: "达标", False: "未达标", None: "无法判定"}[hold_reached]
            hold_mean = axis_response.get("hold_mean_1s")
            hold_error = axis_response.get("hold_error")
            hold_detail = f"{label}保持{hold_state}"
            if hold_mean is not None and hold_error is not None:
                hold_detail += (
                    f"，最佳连续 1 秒均值 {hold_mean:+.3f} {speed_unit}，"
                    f"偏差 {hold_error:+.3f} {speed_unit}"
                )
            if axis_response.get("hold_reason"):
                hold_detail += f"（{axis_response['hold_reason']}）"
            lines.append(hold_detail)
        return "\n".join(lines)

    @staticmethod
    def metric_text(record, linear_key, angular_key, reason_key):
        linear, angular = record.get(linear_key), record.get(angular_key)
        if linear is None or angular is None:
            return record.get(reason_key) or "缺少有效记录"
        return f"线速度 {linear:+.3f} m/s\n角速度 {angular:+.3f} rad/s"

    def closeEvent(self, event):
        if self.run is None and self.session is None:
            event.accept()
            return
        self.closing = True
        self.stop_run()
        self.end_session()
        self.update_buttons()
        event.ignore()


def main(argv=None):
    parser = argparse.ArgumentParser(description="轮椅速度测试面板")
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT, help="测试记录根目录")
    parser.add_argument("--vehicle-profile", type=Path, default=DEFAULT_VEHICLE_PROFILE, help="车辆档案路径")
    parser.add_argument("--port", default=DEFAULT_PORT, help="底盘串口设备路径")
    args = parser.parse_args(argv)
    app = QtWidgets.QApplication([sys.argv[0]])
    window = ControlTestWindow(
        args.output_root.expanduser().resolve(),
        vehicle_profile=args.vehicle_profile.expanduser().resolve(),
        port=args.port,
    )

    def request_close(_signum, _frame):
        window.signal_close_requested = True

    signal.signal(signal.SIGINT, request_close)
    signal.signal(signal.SIGTERM, request_close)
    window.show()
    return app.exec_()


if __name__ == "__main__":
    raise SystemExit(main())
