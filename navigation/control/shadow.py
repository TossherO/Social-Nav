"""Shared shadow tracking helpers; observations are not execution feedback."""
import copy
from pathlib import Path
import time
from types import SimpleNamespace
import uuid
import numpy as np
import yaml
from perception.environment.context import fingerprint
from navigation.planning.manual_goal import direct_rviz_goal
from navigation.planning.motion import estimate_motion,identity
from .config import load_control_section
from .tracking import GoalStopHold, goal_feedback

TOPICS=dict(observation='/navigation/shadow/observation',proposal='/navigation/shadow/proposal',
    state='/navigation/shadow/state',velocity='/navigation/shadow/velocity',override='/navigation/shadow/override')


def load_config(path=None, *, period_s=None):
    cfg = load_control_section('shadow', path)
    if period_s is not None:
        cfg['period_s'] = period_s
    elif not path or 'period_s' not in cfg:
        runtime = Path(__file__).resolve().parents[2] / 'configs/runtime.yaml'
        cfg['period_s'] = yaml.safe_load(runtime.read_text())['control_period_s']
    if (any(type(v) not in (int, float) or not np.isfinite(v) or v <= 0 for v in cfg.values())
            or not .01 <= cfg['period_s'] <= .2):
        raise ValueError('Invalid shadow timing')
    if type(cfg['inbox_size']) is not int or not 2<=cfg['inbox_size']<=64:raise ValueError('Invalid shadow inbox')
    return cfg


class ClockWatch:
    """Monotonic watchdog independent of paused ROS time or incoming heartbeats."""
    def __init__(self,timeout):self.timeout=timeout;self.stamp=self.advanced=None

    def update(self,stamp,mono):
        if not np.isfinite(stamp) or not np.isfinite(mono):return 'clock_invalid'
        if self.stamp is not None and stamp<self.stamp-1e-6:
            self.stamp,self.advanced=stamp,mono;return 'clock_reversed'
        if self.stamp is None or stamp>self.stamp+1e-9:self.stamp,self.advanced=stamp,mono
        return 'clock_stalled' if mono-self.advanced>self.timeout else None


def observed_feedback(rows,scene,geometry,motion,*,now,continuation_evidence=False,follow_restart_reverse_span_m=0.):
    """Latest causal algorithm-pose estimate; never raw ROS odometry or cmd_vel."""
    out=dict(status='unavailable',source='causal_algorithm_poses_not_chassis_feedback',
        stamp_s=None,pose=None,velocity=None,clock_domain=scene.record['clock_domain'],
        local_identity=identity(scene),execution_feedback=False)
    past=[r for r in rows if r['stamp_s']<=now]
    if not past:return dict(out,reason='no_past_localization')
    latest=past[-1];stamp=latest['stamp_s']
    if (latest['health']!=0 or [latest[k] for k in ('session_id','generation','frame_id')]!=identity(scene) or
            not 0<=now-stamp<=motion['state_max_age_s']):return dict(out,reason='localization_invalid_or_stale')
    # This is a motion-estimation context, not a fabricated grid observation.
    context=SimpleNamespace(record={**scene.record,'as_of':stamp})
    estimate=estimate_motion(past,context,geometry,motion,continuation_evidence=continuation_evidence,
                             follow_restart_reverse_span_m=follow_restart_reverse_span_m)
    if estimate['status']!='valid':return dict(out,reason=estimate.get('reason','motion_unavailable'))
    if abs(estimate['velocity'][1])>motion['max_initial_lateral_mps']:
        return dict(out,reason='lateral_motion_outside_model')
    pose=geometry.measured_pose(latest)
    result=dict(out,status='valid',reason=None,stamp_s=stamp,pose=pose.tolist(),
        velocity=[estimate['velocity'][0],estimate['velocity'][2]],source_binding=estimate['input_fingerprint'])
    if 'stationary_evidence' in estimate:
        result.update(stationary_evidence=estimate['stationary_evidence'],velocity_raw=np.asarray(estimate['velocity_raw'])[[0,2]].tolist())
    for evidence in ('forward_start_evidence', 'reverse_motion_evidence', 'forward_motion_evidence'):
        if estimate.get(evidence) is True:
            result[evidence] = True
    if 'recent_longitudinal_direction' in estimate:
        result['recent_longitudinal_direction'] = estimate['recent_longitudinal_direction']
    if 'progress_before_bounded_drift' in estimate:
        result['progress_before_bounded_drift'] = estimate['progress_before_bounded_drift']
    if 'bounded_reverse_travel_m' in estimate:
        result['bounded_reverse_travel_m'] = estimate['bounded_reverse_travel_m']
    if 'direction_source_binding' in estimate:
        result.update(direction_source_binding=estimate['direction_source_binding'],
                      direction_window_s=estimate['direction_window_s'])
    return result


class _ShadowOutput:
    """Source and clock envelope for non-executing DWA recommendations."""
    def __init__(self,motion,geometry,asset,settings):
        self.geometry,self.motion,self.asset=geometry,motion,asset;self.settings=settings or load_config()
        self.clock=ClockWatch(self.settings['clock_stall_s']);self.producer=uuid.uuid4().hex;self.sequence=0

    def _output(self,request,scene,began,*,now,clock_domain,**fields):
        self.sequence+=1
        out=dict(producer_id=self.producer,sequence_id=self.sequence,stamp_s=now,clock_domain=clock_domain,
            scene_binding=None if scene is None else scene.record['input_fingerprint'],request=copy.deepcopy(request),
            **fields,compute_ms=(time.perf_counter()-began)*1000,
            scope='shadow_recommendation_not_execution',executable=False,task_completed=False)
        out['packet_binding']=fingerprint(out)
        return out


class DwaShadowController(_ShadowOutput):
    """Direct bounded velocity selection, sharing the existing private wire envelope."""
    def __init__(self,planning,motion,geometry,*,asset=None,settings=None,dwa_settings=None,device_batch=None,execution=False,commissioning=None):
        from .dwa import DwaController
        super().__init__(motion,geometry,asset,settings)
        self.controller=DwaController(planning,motion,geometry,asset=asset,settings=dwa_settings,device_batch=device_batch)
        self.goal_stop_hold = GoalStopHold(self.controller.goal_settings, motion, max_gap_s=self.settings['packet_timeout_s'])
        self.last_offered=None
        self.commissioning=None
        if commissioning is not None:
            from .commissioning import CommissioningWindow
            if not execution:raise ValueError('Commissioning requires hardware execution')
            self.commissioning=CommissioningWindow(commissioning)

    def accept(self,result,request,scene,*,now,clock_domain):
        if result is None:return False
        binding=result['binding'];changed=binding!=self.last_offered;self.last_offered=binding
        return changed

    def clear(self):
        self.controller.clear()
        self.goal_stop_hold.clear()

    def prepare_commissioning(self, plan):
        from .commissioning import CommissioningWindow

        if self.commissioning is None or not self.commissioning.plan.reusable:
            raise ValueError('Controller has no reusable commissioning plan')
        if self.commissioning.plan == plan:
            return
        self.commissioning.stop()
        self.clear()
        self.commissioning = CommissioningWindow(plan)

    def step(self,request,scene,rows,result,*,now,clock_domain,mono=None,reason=None,dt=None,goal_diagnostic=True,
             hold_goal=False):
        mono=time.monotonic() if mono is None else mono;began=time.perf_counter()
        reason=reason or self.clock.update(now,mono)
        if request is None:reason=reason or 'no_active_goal'
        if scene is None:reason=reason or 'observation_unavailable'
        proposal=feedback=diagnostic=None
        commissioning_fields = {} if self.commissioning is None else {'commissioning_token': self.commissioning.plan.token}
        if reason:
            if reason=='clock_reversed':
                self.controller._near_people.clear()
            elif scene is not None and self.commissioning is None:
                try:self.controller.observe_people(scene,now=now,clock_domain=clock_domain)
                except (ValueError,KeyError,TypeError):pass
            self.clear()
        else:
            follow_restart_span=(self.controller.goal_settings['follow_restart_reverse_span_m']
                                 if self.commissioning is None and request.get('completion_policy')=='continuous' else 0.)
            feedback=observed_feedback(rows,scene,self.geometry,self.motion,now=now,
                                       continuation_evidence=self.commissioning is None,
                                       follow_restart_reverse_span_m=follow_restart_span)
            if self.commissioning is not None:
                try:
                    proposal=self._commissioning_proposal(request,scene,feedback,now,clock_domain)
                except ValueError as error:
                    reason=str(error)
            else:
                hold_goal = hold_goal and direct_rviz_goal(request)
                if goal_diagnostic or hold_goal:
                    diagnostic=goal_feedback(request,scene,feedback,self.controller.goal_settings,now=now,clock_domain=clock_domain,
                        active=True,geometry=self.geometry,asset=self.asset,planning=self.controller.planning)
                if self.goal_stop_hold.update(request, scene, diagnostic if hold_goal else None, self.asset):
                    reason='direct_goal_holding'
                    self.controller.clear(keep_progress=True)
                else:
                    proposal=self.controller.command(request,scene,feedback,result,now=now,clock_domain=clock_domain,
                        dt=self.settings['period_s'] if dt is None else dt)
        return self._output(request,scene,began,now=now,clock_domain=clock_domain,
            proposal=proposal,feedback=feedback,reason=reason,result_accepted=self.controller.result is not None,
            recorded_goal_diagnostic=diagnostic,execution_feedback=False,**commissioning_fields)

    def _commissioning_proposal(self,request,scene,feedback,now,clock_domain):
        from .commissioning import CONTROL_MODE,ramp_target
        from .stop_response import estimate_stop
        from navigation.planning.inputs import scene_status
        window=self.commissioning
        if not window.plan.matches(request,scene):raise ValueError('commissioning_goal_mismatch')
        start,expiry=window.active()
        mono=time.monotonic()
        reason=scene_status(scene,now,clock_domain,self.controller.planning)
        if reason:raise ValueError(reason)
        if feedback['status']!='valid':raise ValueError('commissioning_feedback_invalid')
        source=scene.record['input_fingerprint']
        proposal=dict(status='candidate',reason=None,velocity=ramp_target(window.plan,mono-start),
            control_mode=CONTROL_MODE,executable=False,request_binding=fingerprint(request),scene_binding=source,
            source_scene_binding=source,trajectory_as_of=feedback['stamp_s'],
            commissioning_pulse=list(window.pulse),commissioning_expiry_mono=expiry)
        if 'commissioning_stop_response' in self.motion and not all(window.plan.target):
            v, w = feedback['velocity']
            axis_velocity = (v, 0.) if window.plan.linear_mps else (0., w)
            if any(axis_velocity):
                proposal['nominal_axis_stop_from_feedback'] = estimate_stop(
                    self.motion['commissioning_stop_response'], *axis_velocity)
        proposal['trajectory_binding']=fingerprint(proposal)
        return proposal


def publisher(rospy,topic,message_type,**options):
    """Fixed private outputs; refuse remapping a shadow stream to robot topics."""
    if rospy.resolve_name(topic)!=topic:raise ValueError('Shadow output remapping is not allowed: '+topic)
    return rospy.Publisher(topic,message_type,**options)
