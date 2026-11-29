"""Record individual supervised velocity experiments in a shared live session."""
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import time
import uuid

import yaml

from navigation.control.commissioning import (
    CommissioningPlan, LEASE_TIMEOUT_S, MAX_HOLD_S, expanded_commissioning_axes, max_window,
    ramp_duration, starting_linear_acceleration, validate_commissioning_target,
)
from navigation.control.vehicle import load_commissioning_vehicle_profile
from navigation.control.stop_response import estimate_stop
from navigation.kinematics import advance
from navigation.planning.motion import load_motion_config
from perception.mapping_localization.context import pose_matrix
from runtime.transport import exchange_request


ROOT = Path(__file__).resolve().parents[2]
VEHICLE = ROOT / 'configs/wheelchair_vehicle.yaml'
PORT = '/dev/serial/by-id/usb-Silicon_Labs_CP2102_USB_to_UART_Bridge_Controller_0001-if00-port0'
DEFAULT_TEST_ANGULAR_ACCEL_RPS2 = 0.40
PREPARE_TIMEOUT_S = 120.
SWITCH_TIMEOUT_S = 5.
STOP_POSTROLL_S = 3.
STOP_CONFIRM_TIMEOUT_S = 4.
IDLE_STATUS_TIMEOUT_S = 2.
FLOOR_CONFIGS = {
    'floor2': ROOT / 'navigation/commissioning/interactive.yaml',
    'floor1': ROOT / 'navigation/commissioning/interactive_floor1.yaml',
}
START_MESSAGES = {
    'commissioning_observation_unavailable': '等待第一帧可用于起步检查的观测',
    'commissioning_scene_invalid_or_stale': '等待新鲜有效的局部地图',
    'commissioning_map_association_unavailable': '等待当前楼层的地图关联',
    'commissioning_localization_unavailable': '等待有效的车体定位',
    'commissioning_fusion_unavailable': '等待静态地图与当前扫描完成融合',
    'commissioning_scene_binding_invalid': '当前观测与地图不匹配',
    'commissioning_goal_mismatch': '测试目标与当前定位会话不匹配',
    'motion_sweep_occupied': '起点车体范围内有占据栅格',
    'motion_sweep_unknown': '起点车体范围内有未知栅格',
    'motion_sweep_outside': '起点车体范围超出地图',
}


def _json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def _save(path, value):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, allow_nan=False, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    tmp.replace(path)


def _case_name(plan):
    """Label the requested motion; measured speeds belong in the result."""
    def number(value):
        text = str(float(value))
        return text[:-2] if text.endswith('.0') else text

    req = plan['requested']
    fields = [plan['maneuver']]
    for value, velocity, unit, rate, acceleration in (
            (req['linear_mps'], 'v', 'mps', req['linear_accel_mps2'], 'a'),
            (req['angular_rps'], 'w', 'radps', req['angular_accel_rps2'], 'aw')):
        if value:
            sign = '+' if value > 0 else ''
            fields.extend((velocity + sign + number(value) + unit, acceleration + number(rate) + unit + '2'))
    fields.append('hold' + number(req['target_hold_s']) + 's')
    return '_'.join(fields)


def _new_record_directory(group):
    if group.resolve() != group:
        raise ValueError('测试分组目录含软链接：'+str(group))
    group.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime('%Y%m%d_%H%M%S')
    attempt = 1
    while True:
        folder = group / (stamp if attempt == 1 else f'{stamp}_{attempt:02d}')
        try:
            folder.mkdir(mode=0o700)
        except FileExistsError:
            attempt += 1
        else:
            return folder


def _settings(vehicle_profile):
    # The reference dynamics (including braking) remain separate from the
    # operator's acceleration request. The trial's velocity caps do not apply.
    return load_commissioning_vehicle_profile(vehicle_profile, load_motion_config(vehicle_profile))


def default_ramp(vehicle_profile=VEHICLE, *, target_linear=0.):
    try:
        motion = load_motion_config(vehicle_profile)
    except (OSError, ValueError, KeyError, TypeError, yaml.YAMLError):
        if Path(vehicle_profile).resolve() == VEHICLE:
            raise
        # Keep the preview form usable. Admission re-reads the selected vehicle
        # via _settings and reports the actual error before it can start a run.
        motion = load_motion_config(VEHICLE)
    return starting_linear_acceleration(motion, target_linear), DEFAULT_TEST_ANGULAR_ACCEL_RPS2


def plan_test(v, w, target_hold_s, *, vehicle_profile=VEHICLE, linear_accel_mps2=None, angular_accel_rps2=None):
    if linear_accel_mps2 is None or angular_accel_rps2 is None:
        linear_default, angular_default = default_ramp(vehicle_profile, target_linear=v)
        if linear_accel_mps2 is None:
            linear_accel_mps2 = linear_default
        if angular_accel_rps2 is None:
            angular_accel_rps2 = angular_default
    values = (v, w, target_hold_s, linear_accel_mps2, angular_accel_rps2)
    if any(type(x) not in (int, float) or not math.isfinite(x) for x in values):
        raise ValueError('速度、加速度和时间须为有限数值')
    if min(target_hold_s, linear_accel_mps2, angular_accel_rps2) <= 0 or (v == 0 and w == 0):
        raise ValueError('保持时间和两项加速度须大于零，至少一个目标速度须非零')
    ramp_s = ramp_duration(v, w, linear_accel_mps2, angular_accel_rps2)
    total_s = ramp_s + target_hold_s
    if not math.isfinite(total_s):
        raise ValueError('由目标和加速度计算的升速时间超出数值范围')
    maneuver = ('combined' if v and w else 'forward' if v > 0 else 'reverse' if v < 0
                else 'spin_left' if w > 0 else 'spin_right')
    requested = dict(linear_mps=v, angular_rps=w, linear_accel_mps2=linear_accel_mps2,
                     angular_accel_rps2=angular_accel_rps2, target_hold_s=target_hold_s, hold_s=total_s)
    plan = dict(requested=requested, maneuver=maneuver, live_available=False,
                timing=dict(ramp_s=ramp_s, target_hold_s=target_hold_s, total_s=total_s, max_total_s=max_window(total_s)))
    try:
        motion, _, vehicle, selected = _settings(vehicle_profile)
        caps = vehicle['measured_limits']
        speed_keys = ('max_forward_mps', 'max_reverse_mps', 'max_angular_rps')
        plan['command_limits'] = {key: motion[key] for key in speed_keys}
        baseline = selected.get('commissioning_baseline', caps)
        plan['combined_limits'] = {key: min(motion[key], baseline[key]) for key in speed_keys}
        plan['nominal_stop'] = estimate_stop(selected.get('commissioning_stop_response'), v, w)
        validate_commissioning_target(v, w, selected, vehicle_limits=caps)
        plan['extended_speed'] = any(expanded_commissioning_axes(selected, (v, w), vehicle_limits=caps))
        if linear_accel_mps2 > caps['max_acceleration_mps2'] or angular_accel_rps2 > caps['max_angular_acceleration_rps2']:
            raise ValueError('所选车辆档案的线加速度和角加速度上限分别为 %.2f m/s² 和 %.2f rad/s²'
                             % (caps['max_acceleration_mps2'],caps['max_angular_acceleration_rps2']))
        if total_s > MAX_HOLD_S:
            raise ValueError('升速和保持时间合计超过单段上限 %g 秒' % MAX_HOLD_S)
    except (ValueError, OSError, KeyError, TypeError, yaml.YAMLError) as error:
        reason = {
            'Commissioning target exceeds selected vehicle motion profile': '请求速度超出当前试验范围。',
            'Combined commissioning target exceeds the measured motion limits': '边走边转须使用组合动作范围。',
        }.get(str(error), str(error))
        return dict(plan, live_reason='仅可预览。' + reason)
    message = '可准备单轴扩展测速。' if plan['extended_speed'] else '可准备实机测试。'
    return dict(plan, live_available=True, live_reason=message + '实际发令仍须通过独立安全检查。')


def _child(command, log, *, watch_parent=False):
    if watch_parent:
        from runtime.interactive import session_child_command
        command = session_child_command(command, 'SIGINT')
    with log.open('xb') as stream:
        return subprocess.Popen(command, cwd=ROOT, stdin=subprocess.DEVNULL, stdout=stream,
                                stderr=subprocess.STDOUT, start_new_session=True)


def _chassis_matches(chassis, token, binding, state, *, retired=False):
    return (chassis.get('state') == state and chassis.get('commissioning_token') == token and
            chassis.get('commissioning_binding') == binding and
            chassis.get('commissioning_retired') is retired)


class ControlTestSession:
    """Own the wrapper, RViz, and runtime for one floor and initial pose."""

    def __init__(self, root, floor, vehicle, port):
        self.root, self.floor, self.vehicle, self.port = root, floor, vehicle, port
        self.folder = _new_record_directory(root / 'sessions' / floor)
        self.output = self.folder / 'session'
        self.runtime_dir = self.output / 'run'
        self.process = None
        self.token = self.binding = None
        self.active_run = None
        self.last_idle_ack = None
        self.ending_at = None
        self.termination_signal = None
        self.end_reason = ''

    @property
    def running(self):
        return self.process is not None and self.process.poll() is None

    def chassis(self):
        try:
            chassis = _json(self.runtime_dir / 'chassis/status.json')
            stamp = chassis['status_mono']
            if type(stamp) in (int, float) and 0 <= time.monotonic() - stamp <= .5:
                return chassis
        except (OSError, ValueError, KeyError, TypeError):
            pass
        return {}

    def launch(self, request, vehicle, motion):
        self.process = _child([
            'bash', '-c',
            'source outputs/runtime/environment/activate.sh && exec bash scripts/interactive.sh "$@"',
            'control-test', '--live', '--execute', '--config', str(FLOOR_CONFIGS[self.floor]),
            '--chassis-port', self.port, '--vehicle-profile', str(vehicle), '--motion-config', str(motion),
            '--commissioning-request', str(request), '--output', str(self.output),
        ], self.folder / 'interactive.log', watch_parent=True)

    def _signal(self, sig):
        if self.running:
            try:
                self.process.send_signal(sig)
            except ProcessLookupError:
                pass
        self.termination_signal = sig

    def end(self, reason='操作员结束定位会话'):
        if self.ending_at is not None:
            return
        self.end_reason = reason
        self.ending_at = time.monotonic()
        if self.active_run is not None:
            self.active_run.stop()
        else:
            self.shutdown()

    def shutdown(self):
        if self.termination_signal is None:
            self.ending_at = time.monotonic()
            self._signal(signal.SIGINT)

    def poll(self):
        if not self.running:
            return True
        if self.active_run is None and self.token is not None and self.ending_at is None:
            now = time.monotonic()
            chassis = self.chassis()
            if _chassis_matches(chassis, self.token, self.binding, 'disarmed', retired=True):
                self.last_idle_ack = now
            elif self.last_idle_ack is None:
                self.last_idle_ack = now
            elif chassis or now - self.last_idle_ack > IDLE_STATUS_TIMEOUT_S:
                self.end('待机时底盘停发状态失效，下次需重新选择初始位姿')
        if self.termination_signal is not None:
            elapsed = time.monotonic() - self.ending_at
            # Let the wrapper finish its runtime/RViz shutdown before escalating.
            if elapsed > 40 and self.termination_signal != signal.SIGKILL:
                self._signal(signal.SIGKILL)
            elif elapsed > 30 and self.termination_signal == signal.SIGINT:
                self._signal(signal.SIGTERM)
        return not self.running


class ControlTestRun:
    def __init__(self, root, mode, plan, *, vehicle_profile=VEHICLE, port=PORT, floor='floor2', session=None):
        if mode not in ('live','preview'):
            raise ValueError('未知测试模式')
        if floor not in FLOOR_CONFIGS:
            raise ValueError('请选择测试所在楼层')
        self.floor = floor
        self.root, self.mode, self.plan = Path(root).expanduser().resolve(), mode, plan
        self.vehicle = Path(vehicle_profile).expanduser().resolve()
        self.port = str(port)
        self.session = session
        self.token = uuid.uuid4().hex
        self.phase = 'new'
        self.folder = self.capture = self.pulse = None
        self.note = ''
        self.arm_requested = False
        self.prepare_sent_at = None
        self.prepare_note = ''
        self.capture_bounds = None
        self.capture_signalled = False
        self.disarmed = False
        self.stop_checked = False
        self.last_lease = None
        self.ready = False
        self.goal = None
        self.metrics = None
        self.saved_bag = None

    @property
    def runtime(self):
        return self.session.process if self.session is not None else None

    def start(self):
        if self.phase != 'new':
            raise RuntimeError('每个试验只能启动一次')
        req = self.plan['requested']
        def recheck(profile):
            return plan_test(req['linear_mps'],req['angular_rps'],req['target_hold_s'],vehicle_profile=profile,
                             linear_accel_mps2=req['linear_accel_mps2'],angular_accel_rps2=req['angular_accel_rps2'])
        self.plan = recheck(self.vehicle)
        if self.mode == 'live' and not self.plan['live_available']:
            raise ValueError(self.plan['live_reason'])
        case = _case_name(self.plan)
        self.folder = _new_record_directory(self.root / self.mode / case)
        if self.mode == 'preview':
            _save(self.folder/'plan.json', dict(self.plan, mode=self.mode, vehicle_profile=str(self.vehicle)))
            timing = self.plan['timing']
            self.note = self.plan['live_reason']
            self.note += ' 预计升速 %.2f 秒，目标保持 %.2f 秒。' % (timing['ramp_s'],timing['target_hold_s'])
            _save(self.folder/'result.json', dict(mode='preview', nominal_ramp_s=timing['ramp_s'],
                  nominal_hold_at_target_s=timing['target_hold_s'], nominal_total_s=timing['total_s'],
                  actual_wire=None, measured_motion=None))
            self.phase = 'done'
            return
        if self.session is None:
            self.session = ControlTestSession(self.root, self.floor, self.vehicle, self.port)
        session = self.session
        if (session.root, session.floor, session.vehicle, session.port) != (
                self.root, self.floor, self.vehicle, self.port):
            raise ValueError('请结束当前定位会话，再切换楼层、车辆档案或串口')
        if session.active_run is not None or session.ending_at is not None:
            raise ValueError('请等待当前实机测试或定位会话结束')
        self.previous_token = session.token
        if session.process is not None and not (session.running and self.previous_token):
            raise ValueError('当前定位会话已退出或尚未就绪，请重新定位')
        frozen_vehicle = self.folder / 'vehicle.yaml'
        _, _, vehicle_data, _ = _settings(self.vehicle)
        frozen_vehicle.write_text(yaml.safe_dump(dict(vehicle_data, commissioning_only=True),
                                                 sort_keys=False, allow_unicode=True), encoding='utf-8')
        self.plan = recheck(frozen_vehicle)
        if not self.plan['live_available']:
            raise ValueError(self.plan['live_reason'])
        motion, self.geometry, profile, selected = _settings(frozen_vehicle)
        frozen_motion = self.folder / 'motion.yaml'
        frozen_motion.write_text(yaml.safe_dump(motion), encoding='utf-8')
        session_vehicle = session.folder / 'vehicle.yaml'
        session_motion = session.folder / 'motion.yaml'
        if self.previous_token is None:
            session_vehicle.write_bytes(frozen_vehicle.read_bytes())
            session_motion.write_bytes(frozen_motion.read_bytes())
        elif (frozen_vehicle.read_bytes() != session_vehicle.read_bytes() or
                frozen_motion.read_bytes() != session_motion.read_bytes()):
            raise ValueError('车辆档案或运动配置已变化，请结束当前会话并重新定位')
        self.session_dir = session.output
        self.runtime_dir = session.runtime_dir
        self.plan_dir = session.folder / 'plans' / self.token
        self.plan_dir.mkdir(mode=0o700, parents=True)
        request = self.plan_dir / 'request.json'
        _save(request, dict(self.plan['requested'], token=self.token))
        (self.folder / 'request.json').write_bytes(request.read_bytes())
        self.binding = CommissioningPlan.load(request, selected, vehicle_limits=profile['measured_limits']).binding
        self.bag_path = self.folder/'capture'/f'{self.folder.name}_{case}.bag'
        _save(self.folder/'plan.json',dict(self.plan,mode=self.mode,vehicle_profile=str(self.vehicle),
                                           floor=self.floor,map_config=str(FLOOR_CONFIGS[self.floor]),
                                           planned_bag=str(self.bag_path.relative_to(self.folder)),
                                           vehicle_sha256=self.geometry.source['sha256'],
                                           token=self.token, previous_token=self.previous_token,
                                           commissioning_binding=self.binding,
                                           session_initial_pose=str(self.session_dir / 'initial_pose.json'),
                                           session_output=str(self.session_dir)))
        self.began = time.monotonic()
        self.phase = 'selecting_pose'
        session.active_run = self
        try:
            if self.previous_token is None:
                session.launch(request, session_vehicle, session_motion)
        except OSError as error:
            self._stop('启动错误：'+str(error))

    def _ipc(self, kind, value):
        response = exchange_request(self.runtime_dir/'commands.sock',kind,value,timeout=.15)
        if 'error' in response:
            reason = str(response['error'])
            raise ValueError(START_MESSAGES.get(reason, reason))
        if kind != 'session_status' and response.get('accepted') is not True:
            raise ValueError('运行时未接受 '+kind)
        return response

    def _installed(self, status, chassis_state, segment_state):
        chassis = status.get('chassis') or {}
        segment = status.get('commissioning_segment') or {}
        return (status.get('live') is True and status.get('hardware_enabled') is True and
                chassis.get('status_fresh') is True and segment.get('token') == self.token and
                segment.get('previous_token') == self.previous_token and
                segment.get('state') == segment_state and
                _chassis_matches(chassis, self.token, self.binding, chassis_state, retired=segment_state == 'retired'))

    def _observation(self, expected, status=None):
        if status is None:
            status = self._ipc('session_status', {})
        chassis = status.get('chassis') or {}
        observation = status.get('observation') or {}
        row = observation.get('localization') or {}
        now = time.time()
        segment_state = 'ready' if expected == 'disarmed' else 'goal_accepted'
        if (not self._installed(status, expected, segment_state) or row.get('health') != 0
                or row.get('child_frame_id') != 'rslidar' or not row.get('frame_id')
                or not 0 <= now - (row.get('stamp_s') or 0) < .5
                or not 0 <= now - (observation.get('scene_stamp_s') or 0) < .5):
            raise ValueError('等待有效定位、局部地图和底盘状态（%s）' % chassis.get('state','未连接'))
        start = status.get('commissioning_start') or {}
        if start.get('ready') is not True:
            reason = start.get('reason') or 'commissioning_observation_unavailable'
            raise ValueError(START_MESSAGES.get(reason, reason))
        if (not row.get('has_map_pose') or not (observation.get('prior') or {}).get('valid')
                or start.get('footprint_status') != 'free'
                or start.get('local_identity') != [row['session_id'], row['generation'], row['frame_id']]):
            raise ValueError('等待当前定位对应的地图关联和空闲车体轮廓')
        return row

    def _make_goal(self, row):
        req=self.plan['requested']
        start=self.geometry.pose(pose_matrix(row['position'],row['quaternion_xyzw']))
        effective_time=req['target_hold_s'] + self.plan['timing']['ramp_s']/2
        end=advance(start,[req['linear_mps'],req['angular_rps']],effective_time)
        ident='commissioning-'+self.token
        return dict(task_id=ident,request_id=ident,goal_revision=1,mode='local',target_reference='base_link',
                    frame_id=row['frame_id'],local_identity=[row['session_id'],row['generation'],row['frame_id']],
                    goal=end.tolist(),goal_behavior='stop',algorithm='hybrid_astar',motion_intent='forward_preferred')

    def begin_pulse(self):
        if self.phase != 'preparing' or not self.ready or self.arm_requested:
            raise ValueError('本段尚未就绪或已结束')
        try:
            self._check_workers()
            if _json(self.folder/'capture_status.json').get('status') != 'recording':
                raise ValueError('bag 尚未录制')
            row = self._observation('disarmed')
            self.goal = self._make_goal(row)
            self.start_pose = dict(goal_localization=row, goal=self.goal)
            _save(self.folder/'start_pose.json', self.start_pose)
            self.arm_requested = True
            self._ipc('goal', self.goal)
            self._ipc('arm', dict(enabled=True, commissioning_token=self.token))
            self.arming_at = time.monotonic()
            self.phase = 'arming'
            self.ready = False
        except (OSError, EOFError, ValueError, KeyError, TypeError) as error:
            self._stop('未能开始：'+str(error))
            raise ValueError(self.note) from error

    def _check_workers(self):
        if self.runtime is None or self.runtime.poll() is not None:
            raise ValueError('有图会话已退出，请查看 ' + str(self.session.folder/'interactive.log'))
        if self.phase != 'selecting_pose' and (self.capture is None or self.capture.poll() is not None):
            raise ValueError('录包已退出，请查看 capture.log')

    def _lease(self, now):
        if self.last_lease is not None and now-self.last_lease >= LEASE_TIMEOUT_S:
            raise ValueError('操作面板心跳超时')
        _save(self.plan_dir/'lease.json',dict(token=self.token,mono=now))
        self.last_lease=now

    def _prepare(self, status):
        chassis = status.get('chassis') or {}
        segment = status.get('commissioning_segment') or {}
        if self.previous_token and self.prepare_sent_at is None:
            if (chassis.get('status_fresh') is not True or
                    not _chassis_matches(chassis, self.previous_token, self.session.binding,
                                         'disarmed', retired=True) or
                    segment.get('token') != self.previous_token or segment.get('state') != 'retired'):
                self.note = '等待上一段停发和底盘解除使能确认'
                return False
            self.prepare_sent_at = time.monotonic()
            try:
                self._ipc('commissioning_prepare', dict(previous_token=self.previous_token, token=self.token))
            except (OSError, EOFError) as error:
                # A lost IPC reply can follow a successful switch. Check status
                # on later polls without resubmitting a new command.
                self.prepare_note = '。切换应答未收到：' + str(error)
            return False
        if (not self._installed(status, 'disarmed', 'ready') or
                chassis.get('status_mono', -1.) < (self.prepare_sent_at or self.began)):
            self.note = '正在等待底盘和控制器确认本段请求' + self.prepare_note
            return False
        self.session.token, self.session.binding = self.token, self.binding
        return True

    def _tick(self):
        self._check_workers()
        now=time.monotonic()
        if self.phase == 'selecting_pose':
            if self.previous_token is None and not (self.session_dir/'initial_pose.json').is_file():
                self.note='请在 RViz 用 Ground Pose Estimate 选择当前雷达位姿，对齐扫描后点击 Confirm Initial Pose'
                return
            from navigation.commissioning.control_test_metrics import segment_log_offsets

            self.log_offsets = segment_log_offsets(self.runtime_dir)
            self.capture_bounds = dict(start_mono=time.monotonic(), start_wall=time.time())
            self.capture = _child(['bash',str(ROOT/'perception/capture/record_navigation.sh'),
                    '--output-bag',str(self.bag_path),'--parent-pid',str(os.getpid()),
                    '--status-file',str(self.folder/'capture_status.json'),'--note',f'自动速度测试 {self.folder.parent.name} {self.folder.name}'],
                    self.folder/'capture.log')
            self.began=now
            self.phase='preparing'
        if self.phase == 'preparing':
            self.ready=False
            if now-self.began > PREPARE_TIMEOUT_S:
                raise ValueError('等待操作或初始化超过两分钟。' + self.note)
            if (self.prepare_sent_at is not None and self.session.token != self.token and
                    now - self.prepare_sent_at > SWITCH_TIMEOUT_S):
                raise ValueError('切换请求后未确认本段已装载' + self.prepare_note)
            statefile=self.folder/'capture_status.json'
            if not statefile.exists() or _json(statefile).get('status') != 'recording':
                self.note='正在检查传感器并启动 bag'
                return
            if not (self.runtime_dir/'commands.sock').exists():
                self.note='起始位姿已确认，等待有图运行时启动'
                return
            try:
                status = self._ipc('session_status', {})
            except (OSError, EOFError, ValueError) as error:
                self.note='正在准备。'+str(error)
                return
            if not self._prepare(status):
                return
            try:
                self._observation('disarmed', status)
            except ValueError as error:
                self.note='正在准备。'+str(error)
                return
            self.ready=True
            self.note='录包、地图关联和底盘已就绪，起点车体范围为空闲；可开始本段发令'
        elif self.phase == 'arming':
            if now-self.arming_at>4:
                raise ValueError('底盘使能握手超时')
            self.note='正在进行底盘静止和使能握手'
            status=self._ipc('session_status',{})
            ch=status.get('chassis') or {}
            if (ch.get('status_fresh') is not True or
                    ch.get('commissioning_token') != self.token or ch.get('commissioning_binding') != self.binding):
                raise ValueError('底盘使能期间的测试身份或状态已失效')
            if ch.get('state')=='disarmed' and ch.get('reason') not in (None,'operator_arm_required','operator_disarmed'):
                raise ValueError('底盘已退出使能：'+str(ch.get('reason')))
            if ch.get('state')=='armed':
                row=self._observation('armed', status)
                if [row['session_id'],row['generation'],row['frame_id']] != self.goal['local_identity']:
                    raise ValueError('起步前定位会话已改变')
                self.start_pose['pulse_localization'] = row
                _save(self.folder/'start_pose.json', self.start_pose)
                now=time.monotonic()
                self._lease(now)
                self.start_wall=time.time()
                pulse=dict(token=self.token,start_mono=now,deadline_mono=now+self.plan['timing']['max_total_s'])
                _save(self.plan_dir/'pulse.json',pulse)
                self.pulse=pulse
                _save(self.folder/'pulse.json', dict(pulse, start_wall=self.start_wall))
                self.phase='pulse'
        elif self.phase == 'pulse':
            if now>=self.pulse['deadline_mono']:
                self._stop('到达发令硬截止，实际目标保持时间见串口记录')
                return
            self._lease(now)
            ch=self.session.chassis()
            if (_chassis_matches(ch, self.token, self.binding, 'disarmed') and
                    ch.get('reason')=='commissioning_hold_complete'):
                self._stop('串口目标保持时间已到，已结束本段发令')
                return
            if not _chassis_matches(ch, self.token, self.binding, 'armed'):
                raise ValueError('底盘使能已退出或反馈过期：'+str(ch.get('reason')))
            self.note='距发令硬截止 %.1f 秒，目标保持计时以串口实际写入为准' % (self.pulse['deadline_mono']-now)

    def _stop(self, reason):
        if self.phase in ('stopping','done'):
            return
        self.phase='stopping'
        self.ready=False
        self.note=reason
        self.stop_at=time.monotonic()
        self.end_wall=time.time()
        # Revoke the host lease before any IPC or recorder shutdown.
        try:
            (self.plan_dir/'lease.json').unlink(missing_ok=True)
        except OSError as error:
            self.note+='。撤销心跳文件失败：'+str(error)
        if self.session.token == self.token and self.session.running:
            commands = [('arm', dict(enabled=False, commissioning_token=self.token))]
            if self.arm_requested:
                commands.append(('cancel', {k:self.goal[k] for k in ('task_id', 'goal_revision')}))
            for kind, value in commands:
                try:
                    self._ipc(kind, value)
                except (OSError, EOFError, ValueError) as error:
                    self.note+='。运行时未确认 '+kind+'：'+str(error)
        stop = dict(token=self.token, reason=self.note, end_mono=self.stop_at, end_wall=self.end_wall,
                    last_lease_mono=self.last_lease)
        for folder in (self.plan_dir, self.folder):
            try:
                _save(folder/'stop.json', stop)
            except OSError as error:
                self.note+='。停止记录写入失败：'+str(error)

    def stop(self):
        if self.phase not in ('new','done','stopping'):
            self._stop('操作员结束本段')

    def _check_stop(self, elapsed):
        session = self.session
        reusable = False
        if session.token == self.token and session.running:
            chassis = session.chassis()
            if (_chassis_matches(chassis, self.token, self.binding, 'disarmed', retired=True)
                    and chassis['status_mono'] >= self.stop_at):
                try:
                    status = self._ipc('session_status', {})
                    self.disarmed = self._installed(status, 'disarmed', 'retired')
                except (OSError, EOFError, ValueError):
                    pass
            if not self.disarmed and elapsed < STOP_CONFIRM_TIMEOUT_S:
                return False
            reusable = self.disarmed
        elif (self.previous_token and self.prepare_sent_at is None and session.running):
            # No switch or arm was submitted, so the previous retired token still owns the session.
            reusable = _chassis_matches(session.chassis(), self.previous_token, session.binding,
                                        'disarmed', retired=True)
            if not reusable and elapsed < STOP_CONFIRM_TIMEOUT_S:
                return False
        if not reusable:
            session.end('本段停止后未确认当前会话可复用，下次需重新选择初始位姿')
        return True

    def _finish(self):
        elapsed=time.monotonic()-self.stop_at
        if self.arm_requested and elapsed < STOP_POSTROLL_S:
            return
        if not self.capture_signalled:
            self.capture_signalled = True
            if self.capture is not None:
                self.capture_bounds.update(end_mono=time.monotonic(), end_wall=time.time())
                if self.capture.poll() is None:
                    try:
                        self.capture.send_signal(signal.SIGINT)
                    except ProcessLookupError:
                        pass
        if not self.stop_checked:
            self.stop_checked = self._check_stop(elapsed)
            if not self.stop_checked:
                return
        session = self.session
        if session.ending_at is not None:
            session.shutdown()
            if not session.poll():
                return
        elif not session.running:
            session.end('有图会话已退出，下次需重新选择初始位姿')
        if self.capture is not None and self.capture.poll() is None:
            return
        from navigation.commissioning.control_test_metrics import archive_segment, summarize_run

        pulse=None if self.pulse is None else dict(self.pulse,start_wall=self.start_wall,end_mono=self.stop_at,end_wall=self.end_wall)
        report=dict(mode=self.mode,reason=self.note,requested=self.plan['requested'],pulse=pulse,physical_stop_confirmed=False,
                    nominal_stop_from_requested_speed=self.plan.get('nominal_stop'),
                    chassis_disarm_confirmed=self.disarmed, session_reused=self.previous_token is not None,
                    session_available=session.ending_at is None and session.running,
                    session_output=str(self.session_dir), token=self.token,
                    runtime_exit=self.runtime.returncode if self.runtime else None,
                    capture_exit=self.capture.returncode if self.capture else None)
        try:
            if self.capture is not None:
                archive_segment(self.runtime_dir, self.folder/'run', offsets=self.log_offsets, **self.capture_bounds)
            report['measurements']=summarize_run(self.folder/'run',requested=self.plan['requested'],
                    pulse=pulse,base_from_lidar=self.geometry.base_from_lidar.tolist())
        except (OSError,ValueError,KeyError,TypeError) as error:
            report['measurement_error']=str(error)
        try:
            report['bag_status']=_json(self.folder/'capture_status.json')
        except (OSError, ValueError):
            report['bag_status']=None
        self.metrics=report.get('measurements')
        parts=[self.note]
        if session.end_reason:
            parts.append(session.end_reason)
        elif report['session_available']:
            parts.append('定位会话已保留，可以准备下一段')
        if report.get('measurement_error'):
            parts.append('测速汇总失败：'+report['measurement_error'])
        reasons=(self.metrics or {}).get('safety_reasons',{})
        if reasons:
            parts.append('窗口内最常见的安全拒绝：'+max(reasons,key=reasons.get))
        bag_status=report['bag_status'] or {}
        if (bag_status.get('status')=='saved' and report['capture_exit']==0 and
                bag_status.get('bag')==str(self.bag_path) and self.bag_path.is_file()):
            self.saved_bag=self.bag_path
        elif self.capture is not None:
            parts.append('bag 未确认完整保存，请查看 capture.log')
        else:
            parts.append('录包尚未启动')
        report['bag_relative_path']=str(self.saved_bag.relative_to(self.folder)) if self.saved_bag else None
        if report['runtime_exit'] not in (0, None):
            parts.append('有图会话退出码 %d，详见 %s' % (report['runtime_exit'], session.folder/'interactive.log'))
        try:
            _save(self.folder/'result.json',report)
        except OSError as error:
            parts.append('汇总写入失败：'+str(error))
        self.note='。'.join(parts)
        if report['session_available']:
            session.last_idle_ack = time.monotonic()
        session.active_run = None
        self.phase='done'

    def poll(self):
        if self.phase not in ('new','done','stopping'):
            try:
                self._tick()
            except (OSError, EOFError, ValueError, KeyError, TypeError) as error:
                self._stop('试验结束：'+str(error))
        if self.phase=='stopping':
            self._finish()
        return dict(done=self.phase=='done',ready_to_pulse=self.ready,message=self.note,
                    output=str(self.folder) if self.folder else None, metrics=self.metrics,
                    saved_bag=str(self.saved_bag) if self.saved_bag else None)
