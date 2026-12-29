"""Coordinate RViz goal intents with a live sensor recording."""
from dataclasses import dataclass, field
import math
from threading import Lock
import time


def goal_identity(request):
    if request:
        return tuple(request.get(key) for key in ('task_id', 'request_id', 'goal_revision'))
    return None


def _finite(value):
    return type(value) in (int, float) and math.isfinite(value)


@dataclass
class SelectedGoal:
    request: dict
    selected_mono: float
    record: bool
    include_rgb: bool
    segment_id: str = None
    external: dict = None
    sent_mono: float = None
    accepted: bool = None
    stop_mono: float = None
    stop_source_stamp: float = None
    end_reason: str = None
    last_control_mono: float = None
    fault_since: float = None
    scenes: dict = field(default_factory=lambda: dict(count=0, first=None, last=None))
    archive: dict = None
    last_navigation: dict = None


class GoalRecording:
    def __init__(self, bridge, store, send, *, metadata, external_capture, execute, shutdown_requested=lambda: False,
                 clock=time.monotonic, prepare_timeout=35., stop_timeout=3.):
        self.bridge, self.store, self.send = bridge, store, send
        self.metadata, self.external_capture = metadata, external_capture
        self.execute, self.clock = execute, clock
        self.shutdown_requested = shutdown_requested
        self.prepare_timeout, self.stop_timeout = prepare_timeout, stop_timeout
        self.lock = Lock()
        self.enabled = self.closed = self.pin = False
        self.include_rgb = False
        self.pending = self.active = self.last_segment = None
        self.latest_intent_stamp = None
        self.message = ''

    def set_enabled(self, enabled):
        with self.lock:
            self.enabled = enabled
            if not enabled and self.pending is not None and self.pending.record:
                self._discard_pending('recording_disabled')
            self.message = ('已开启选点录包。' if enabled else
                            '已关闭新目标的自动录包。')
            return self.message

    def set_rgb(self, enabled):
        with self.lock:
            self.include_rgb = enabled
            return '下一个独立选点包将包含 RGB。' if enabled else '下一个独立选点包将省略 RGB。'

    def manage(self, command, segment_id, name=None):
        if not isinstance(segment_id, str) or not segment_id:
            raise ValueError('请选择一个可管理的录包片段。')
        if command == 'bag_rename':
            if not isinstance(name, str):
                raise ValueError('请输入片段名称。')
            return self.store.rename(segment_id, name)
        if command == 'bag_delete':
            return self.store.delete(segment_id)
        raise ValueError('该操作不适用于录包片段。')

    def select(self, prepare, *, stamp_s=None, require_idle=False):
        with self.lock:
            if self.closed or self.shutdown_requested():
                raise ValueError('交互会话正在退出。')
            if require_idle and (self.pending is not None or self.active is not None or self.bridge.last_submitted is not None):
                raise ValueError('请先结束当前导航并等待录包收尾。')
            if not self.enabled and self.pending is None and self.active is None:
                request = prepare()
                self._remember_intent(request)
                return self.bridge.submit(request)
            if (_finite(stamp_s) and stamp_s > 0 and self.latest_intent_stamp is not None and
                    stamp_s <= self.latest_intent_stamp):
                raise ValueError('该选点早于或重复了已处理的目标。')
            # A malformed click does not replace a valid active goal.
            request = prepare()
            if self.active is not None and self.active.stop_mono is None:
                if not self._request_stop('replaced'):
                    raise RuntimeError(self.message)
            elif self.bridge.last_submitted is not None:
                self._cancel_submitted()
            self._discard_pending('replaced')
            self._remember_intent(request)
            self.pending = SelectedGoal(request, self.clock(), self.enabled, self.include_rgb)
            self.message = '正在准备目标录包，目标尚未发送。' if self.enabled else '正在结束上一个片段。'
            return dict(accepted=True, state='pending', message=self.message, request=request,
                        executable=False, execution_feedback=False)

    def _remember_intent(self, request):
        if request['source_intent_stamp_s'] > 0:
            self.latest_intent_stamp = request['source_intent_stamp_s']

    def cancel(self, stop, *, reason='cancelled'):
        with self.lock:
            try:
                return stop()
            finally:
                self._mark_stopping(reason)
                self._discard_pending(reason)

    def begin_shutdown(self):
        with self.lock:
            self.closed = True
            self._mark_stopping('session_exit')
            self._discard_pending('session_exit')

    def close(self):
        with self.lock:
            if self.active is not None:
                self._finish_active(None)
            self.store.close()

    def _cancel_submitted(self):
        if self.bridge.last_submitted is None:
            return
        try:
            result = self.bridge.cancel(send=self.send)
            reply = result.get('reply') or {}
            if reply.get('accepted') is not True:
                raise RuntimeError(reply.get('error') or '目标撤销未确认。')
        except Exception:
            if self.execute:
                self.send('arm', dict(enabled=False))
            raise

    def _mark_stopping(self, reason, source_stamp=None):
        goal = self.active
        if goal is not None and goal.stop_mono is None:
            goal.stop_mono = self.clock()
            goal.stop_source_stamp = source_stamp
            goal.end_reason = reason
            self.message = '目标已请求停止，正在采集停稳证据。'

    def _request_stop(self, reason, *, source_stamp=None):
        self._mark_stopping(reason, source_stamp=source_stamp)
        try:
            self._cancel_submitted()
        except Exception as error:
            self.message = '撤销目标未确认：' + str(error)
            self._discard_pending('cancel_not_confirmed')
            return False
        self.active.stop_mono = self.clock()
        return True

    def _discard_pending(self, reason):
        goal, self.pending = self.pending, None
        if goal is not None and goal.segment_id is not None:
            self.store.stop(goal.segment_id, end_reason=reason, goal_dispatched=False,
                            ended_mono=self.clock(), stop_evidence_status='not_dispatched')

    def _finish_active(self, evidence, *, reason=None, arrival=None):
        goal, self.active = self.active, None
        self.store.stop(goal.segment_id, end_reason=reason or goal.end_reason or 'session_exit',
                        goal_dispatched=True, goal_accepted=goal.accepted,
                        goal_dispatch_mono=goal.sent_mono,
                        stop_requested_mono=goal.stop_mono, ended_mono=self.clock(),
                        stop_evidence_status='observed' if evidence is not None else 'missing',
                        stop_evidence=evidence, arrival_evidence=arrival,
                        scene_evidence=goal.scenes, archive_status=goal.archive,
                        final_navigation=goal.last_navigation)
        if goal.external is not None:
            self.message = ('已保存共享录包的索引。' if evidence is not None else
                            '已保存共享录包的索引，缺少停稳证据。')
        else:
            self.message = ('片段正在校验。' if evidence is not None else '片段正在校验，缺少停稳证据。')

    @staticmethod
    def _interruption(chassis, since):
        if not (chassis.get('status_fresh') is True and _finite(chassis.get('status_mono')) and
                chassis['status_mono'] >= since):
            return None
        reason = chassis.get('reason')
        if reason == 'chassis_command_echo_suspected':
            return reason
        if reason in ('joystick_takeover', 'manual_override', 'emergency_stop', 'controller_mode_changed'):
            return 'operator_takeover'

    def _capture_link(self):
        try:
            return self.external_capture()
        except (OSError, ValueError):
            return None

    def _set_pin(self, enabled):
        result = self.send('record_goal_evidence', dict(enabled=enabled))
        if result.get('accepted') is not True:
            raise RuntimeError(result.get('error') or '规划和安全输入留存不可用。')
        self.pin = enabled

    def _dispatch_pending(self, status, control, capture, now):
        goal = self.pending
        try:
            interruption = self._interruption(status.get('chassis') or {}, goal.selected_mono)
            if interruption == 'chassis_command_echo_suspected':
                raise RuntimeError('底盘反馈协议异常，未发送目标。')
            if interruption:
                raise RuntimeError('手柄已接管或急停，未发送目标。')
            if now - goal.selected_mono >= self.prepare_timeout:
                raise RuntimeError('录包准备超时，未发送目标。')
            if goal.record:
                if not status:
                    return None
                if not self.pin:
                    self._set_pin(True)
                    return None
                if not self._control_fresh(control, now):
                    return None
                if goal.segment_id is None:
                    metadata = dict(self.metadata(status), goal=goal.request, selected_mono=goal.selected_mono,
                                    selected_pose=control.get('feedback') or control.get('idle_feedback'),
                                    initial_localization=control.get('localization'),
                                    initial_scene_binding=control.get('scene_binding'))
                    if capture is None:
                        goal.segment_id = self.store.start(dict(metadata, include_rgb=goal.include_rgb))
                    else:
                        goal.external = capture
                        goal.segment_id = self.store.index_external(dict(metadata, shared_capture=capture))
                    self.last_segment = goal.segment_id
                    return None
                current = self.store.poll(goal.segment_id) or {}
                if goal.external is None:
                    if current.get('status') in ('failed', 'needs_review', 'saved', 'deleted'):
                        raise RuntimeError(current.get('error') or '录包未就绪，未发送目标。')
                    if current.get('status') != 'recording':
                        return None
                elif not self._same_capture(goal.external, capture):
                    raise RuntimeError('共享任务录包已结束，未发送目标。')
                elif current.get('status') not in ('external', 'recording'):
                    if current.get('status') in ('failed', 'needs_review', 'deleted'):
                        raise RuntimeError(current.get('error') or '共享录包索引未就绪。')
                    return None
            goal.sent_mono = self.clock()
            if self.shutdown_requested():
                self._discard_pending('session_exit')
                return None
            self.pending = None
            if goal.record:
                self.active = goal
            result = self.bridge.submit(goal.request, send=self.send if goal.record else None)
            goal.accepted = (result.get('reply') or {}).get('accepted') is True
            if not goal.accepted:
                if self.active is not None:
                    self._request_stop('goal_rejected')
                else:
                    self._cancel_submitted()
            elif goal.record:
                self.message = '目标已发送，正在录制。'
            return result
        except Exception as error:
            if self.active is goal:
                self._request_stop('goal_delivery_unconfirmed')
            else:
                self._discard_pending('preparation_failed')
            self.message = str(error)
            return dict(accepted=False, error=self.message, executable=False, request=goal.request)

    @staticmethod
    def _same_capture(original, current):
        return (current is not None and current.get('status') == 'recording' and
                all(original.get(key) == current.get(key) for key in ('status_file', 'bag', 'revision')))

    @staticmethod
    def _control_fresh(control, now):
        received, source = control.get('received_mono'), control.get('stamp_mono')
        return (_finite(received) and _finite(source) and
                source <= received <= now and now - source <= .75)

    def _stop_evidence(self, goal, control, now):
        if not self._control_fresh(control, now) or control['stamp_mono'] <= goal.stop_mono:
            return None
        cancelled = control.get('cancelled_request') or {}
        if control.get('request') is not None or any(cancelled.get(key) != goal.request[key]
                                                      for key in ('task_id', 'goal_revision')):
            return None
        feedback, localization = control.get('idle_feedback') or {}, control.get('localization') or {}
        stamp, control_stamp = feedback.get('stamp_s'), control.get('stamp_s')
        proof = feedback.get('stationary_evidence') or {}
        window = proof.get('window_s')
        if (feedback.get('status') != 'valid' or localization.get('health') != 0 or
                feedback.get('source') != 'causal_algorithm_poses_not_chassis_feedback' or
                feedback.get('local_identity') != [localization.get(k) for k in ('session_id', 'generation', 'frame_id')] or
                feedback.get('clock_domain') != control.get('clock_domain') or
                not _finite(stamp) or not _finite(control_stamp) or not 0 <= control_stamp - stamp <= .5 or
                proof.get('model') != 'bounded_past_pose_noise' or not _finite(window) or window <= 0):
            return None
        # The entire measured stationary interval must follow the request to
        # stop. Convert the live control clock using this paired host timestamp.
        boundary = control_stamp - (control['stamp_mono'] - goal.stop_mono)
        if _finite(goal.stop_source_stamp):
            boundary = max(boundary, goal.stop_source_stamp)
        if stamp - window < boundary or feedback.get('velocity') != [0., 0.]:
            return None
        return feedback

    def _observe_active(self, status, control, capture, now):
        goal = self.active
        if self._control_fresh(control, now):
            goal.archive = {k: control.get(k) for k in ('safety_scenes_dropped', 'archive_error')}
        # Polling can miss the final control packet. The runtime retains the
        # completed request and the measurement that retired it together.
        completed = status.get('direct_goal_completion')
        if completed and completed['request'] == goal.request:
            self._finish_active(completed['feedback'], reason='goal_reached', arrival=completed['goal_observation'])
            return
        if goal.stop_mono is not None:
            evidence = self._stop_evidence(goal, control, now)
            if evidence is not None or now - goal.stop_mono >= self.stop_timeout:
                self._finish_active(evidence)
            return
        current = self.store.poll(goal.segment_id) or {}
        interruption = self._interruption(status.get('chassis') or {}, goal.sent_mono)
        if interruption:
            self._request_stop(interruption, source_stamp=control.get('stamp_s'))
            return
        if ((goal.external is None and current.get('status') != 'recording') or
                (goal.external is not None and not self._same_capture(goal.external, capture))):
            self._finish_active(None, reason='recording_interrupted')
            return
        matching = (self._control_fresh(control, now) and control['stamp_mono'] >= goal.sent_mono and
                    goal_identity(control.get('request')) == goal_identity(goal.request))
        if matching:
            goal.last_control_mono = now
            goal.last_navigation = {k: control.get(k) for k in
                                    ('stamp_s', 'clock_domain', 'reference_status', 'environment_fault')}
            binding = control.get('scene_binding')
            if binding and (goal.scenes['last'] or {}).get('scene_binding') != binding:
                scene = dict(scene_binding=binding, control_stamp_s=control.get('stamp_s'))
                goal.scenes['count'] += 1
                if goal.scenes['first'] is None:
                    goal.scenes['first'] = scene
                goal.scenes['last'] = scene
            reference = control.get('reference_status') or {}
            if reference.get('terminal') is True:
                self._finish_active(None, reason='planning_failed')
                return
            if control.get('environment_fault') or (control.get('localization') or {}).get('health') != 0:
                if goal.fault_since is None:
                    goal.fault_since = now
            else:
                goal.fault_since = None
        if (now - (goal.last_control_mono or goal.sent_mono) >= self.stop_timeout or
                goal.fault_since is not None and now - goal.fault_since >= self.stop_timeout):
            self._finish_active(None, reason='confirmation_lost')

    def tick(self, status):
        with self.lock:
            check_external = ((self.pending is not None and self.pending.record) or
                              (self.active is not None and self.active.external is not None))
        capture = self._capture_link() if check_external else None
        with self.lock:
            status = status or {}
            control = status.get('goal_recording') or {}
            completed = status.get('direct_goal_completion')
            if completed:
                self.bridge.acknowledge_completion(completed['request'])
            now = self.clock()
            if self.active is not None:
                self._observe_active(status, control, capture, now)
            if self.active is None and self.pending is not None and not self.closed and not self.shutdown_requested():
                return self._dispatch_pending(status, control, capture, now)
            if self.active is None and self.pending is None and self.pin:
                try:
                    self._set_pin(False)
                except (OSError, ValueError, RuntimeError):
                    pass
            return None

    def panel(self):
        with self.lock:
            segment = self.store.poll(self.last_segment) if self.last_segment else None
            state = (segment or {}).get('status', 'idle' if self.enabled else 'disabled')
            if self.active is not None and self.active.stop_mono is not None:
                state = 'stopping'
            elif self.pending is not None and self.active is None:
                state = 'preparing'
            elif self.active is not None:
                state = 'recording'
            message = self.message
            if state in ('saved', 'needs_review', 'failed'):
                message = (segment or {}).get('error') or {
                    'saved': '录包已保存。', 'needs_review': '录包及索引需要检查。', 'failed': '录包失败。'}[state]
            items = [{k: row.get(k) for k in ('id', 'name', 'status', 'manageable')} for row in self.store.items()]
            return dict(available=True, enabled=self.enabled, include_rgb=self.include_rgb,
                        status=state, message=message, items=items)
