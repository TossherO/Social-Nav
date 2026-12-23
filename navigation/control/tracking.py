"""Feedback validity and measured goal completion for the DWA controller."""
import numpy as np
from perception.environment.context import fingerprint
from navigation.planning.continuity import context_binding,local_goal
from navigation.planning.footprint import wrap
from navigation.planning.inputs import request_status
from navigation.planning.map_keepout import local_segments,sweep_hits_segments
from .config import load_control_section


def load_config(path=None):
    cfg=load_control_section('tracking',path)
    if any(not np.isfinite(v) or v<=0 for v in cfg.values()):raise ValueError('Invalid tracking setting')
    return cfg


def feedback_valid(feedback,scene,now,clock,max_age):
    if feedback is None or feedback.get('status')!='valid' or not feedback.get('source'):return False
    r=scene.record
    try:
        return (feedback.get('clock_domain')==clock==r['clock_domain'] and
            feedback.get('local_identity')==[r['session_id'],r['generation'],r['frame_id']] and
            np.shape(feedback.get('pose'))==(3,) and np.shape(feedback.get('velocity'))==(2,) and
            np.isfinite(feedback['pose']).all() and np.isfinite(feedback['velocity']).all() and
            0<=now-feedback.get('stamp_s',-np.inf)<=max_age)
    except (ValueError,TypeError):return False


def fixed_follow_stop(request):
    # Mapped passage waiting points also disable adjustment. Keep their precise stop.
    return ((request.get('mode') == 'local' or request.get('manual_follow_search') is True)
            and request.get('completion_policy') == 'continuous'
            and (request.get('allow_follow_goal_adjustment') is False or 'follow_face_distance_m' in request)
            and request.get('goal_behavior') == 'stop')


def goal_tolerances(request, settings):
    if fixed_follow_stop(request):
        return settings['lost_follow_position_tolerance_m'], settings['lost_follow_yaw_tolerance_rad']
    return settings['goal_position_tolerance_m'], settings['goal_yaw_tolerance_rad']


def goal_feedback(request,scene,feedback,settings,*,now,clock_domain,active,geometry=None,asset=None,planning=None):
    result=dict(status='unavailable',task_id=request['task_id'],goal_revision=request['goal_revision'],
        request_binding=fingerprint(request),task_completed=False,source=(feedback or {}).get('source'),executable=False)
    if not active:return dict(result,status='inactive')
    if request_status(request,scene,now,clock_domain):return result
    if not feedback_valid(feedback,scene,now,clock_domain,settings['feedback_max_age_s']):return result
    if (scene.record['localization']['status']!='valid' or scene.record['geometry']['status']!='valid' or
            not 0<=now-scene.record['as_of']<=settings['observation_max_age_s']):return result
    try:goal=local_goal(request,scene,geometry,asset,planning)
    except (ValueError,KeyError,TypeError,AttributeError):return result
    pose=np.asarray(feedback['pose']);velocity=feedback['velocity']
    position_error=float(np.linalg.norm(goal[:2]-pose[:2]))
    yaw_error=None if len(goal)==2 else float(abs(wrap(goal[2]-pose[2])))
    position_limit, yaw_limit = goal_tolerances(request, settings)
    reached=position_error<=position_limit
    aligned=yaw_error is None or yaw_error<=yaw_limit
    stopped=abs(velocity[0])<=settings['stopped_linear_mps'] and abs(velocity[1])<=settings['stopped_angular_rps']
    complete=bool(reached and aligned and (stopped or request.get('goal_behavior','pass_through')!='stop'))
    if complete:
        try:
            scene.verify()
            if geometry is not None:
                from navigation.planning.footprint import footprint_status, goal_geometry
                from navigation.planning.mapped_footprint import FootprintView, parking_margin_grid
                from perception.environment.footprint_evidence import prepare_footprint_evidence
                from perception.environment.navigation import navigation_geometry
                from perception.environment.person_objects import observed_objects
                if planning is None:
                    from navigation.planning.inputs import load_config as load_planning
                    planning = load_planning()
                grid = navigation_geometry(scene,now=now,asset=asset,check_asset=True)
                evidence = prepare_footprint_evidence(scene,asset)
                contact = FootprintView(grid,scene.geometry,evidence,observed_objects(scene.geometry) if evidence else ())
                body = goal_geometry(geometry,request)
                if footprint_status(grid,body,pose,planning['safety_margin_m'],polygon_check=contact.check)!='free':
                    return result
                if body is not geometry:
                    padding = parking_margin_grid(grid,geometry,body,request,goal,scene.geometry)
                    if footprint_status(padding,geometry,pose,planning['safety_margin_m'])!='free':
                        return result
                keepout = local_segments(request,scene,asset,geometry,planning,now=now)
                if sweep_hits_segments(keepout,geometry,pose[None],planning['safety_margin_m']):
                    return result
        except (ValueError,KeyError,TypeError):return result
    return dict(result,status='criteria_met' if complete else 'running',criteria_met=complete,
        reached_xy=bool(reached),yaw_aligned=bool(aligned),stopped=bool(stopped),feedback_stamp_s=feedback['stamp_s'],
        position_error_m=position_error,yaw_error_rad=yaw_error)


class GoalStopHold:
    """Keep sending a stop across brief pose fluctuations at a direct goal."""

    def __init__(self, settings, motion, *, max_gap_s):
        self.dwell_s = settings['goal_dwell_s']
        self.max_gap_s = min(max_gap_s, settings['observation_max_age_s'])
        position_noise = motion.get('pose_position_noise_m', motion['stationary_position_span_m'])
        self.position_limit = settings['goal_position_tolerance_m'] + position_noise
        self.yaw_limit = settings['goal_yaw_tolerance_rad'] + motion['stationary_yaw_span_rad']
        self.clear()

    def clear(self):
        self.key = self.last = self.first_outside = self.outside_since = None

    def update(self, request, scene, diagnostic, asset):
        if diagnostic is None or diagnostic['status'] not in ('running', 'criteria_met'):
            self.clear()
            return False
        inside = diagnostic['reached_xy'] and diagnostic['yaw_aligned']
        if not inside and self.key is None:
            return False
        stamp = diagnostic['feedback_stamp_s']
        key = diagnostic['request_binding'], context_binding(request, scene, asset)
        if key != self.key or not 0 <= stamp - self.last <= self.max_gap_s:
            self.clear()
        if inside:
            self.key, self.last = key, stamp
            self.outside_since = None
            return True
        if self.key is None:
            return False
        yaw_error = diagnostic['yaw_error_rad']
        if (diagnostic['position_error_m'] > self.position_limit or
                (yaw_error is not None and yaw_error > self.yaw_limit)):
            self.clear()
            return False
        self.last = stamp
        if self.first_outside is None:
            self.first_outside = stamp
        if self.outside_since is None:
            self.outside_since = stamp
        # Re-entry resets only the continuous outside interval. Limit the
        # wait for an alternating boundary reading to two dwell intervals.
        if stamp - self.outside_since >= self.dwell_s or stamp - self.first_outside >= 2 * self.dwell_s:
            self.clear()
            return False
        return True


class GoalMonitor:
    """Arrival requires active, fresh feedback to hold criteria within one lifecycle."""
    def __init__(self,settings=None,*,geometry=None,asset=None,planning=None):
        self.settings=settings or load_config();self.geometry=geometry;self.asset=asset;self.key=None;self.since=None;self.last=None
        self.planning=planning

    def update(self,request,scene,feedback,*,now,clock_domain,active):
        r=goal_feedback(request,scene,feedback,self.settings,now=now,clock_domain=clock_domain,active=active,
            geometry=self.geometry,asset=self.asset,planning=self.planning)
        if not r.get('criteria_met'):
            self.key=self.since=self.last=None
            return r
        key=(context_binding(request,scene,self.asset),clock_domain)
        stamp=None if feedback is None else feedback.get('stamp_s')
        if self.key!=key or (self.last is not None and stamp is not None and stamp<self.last):self.since=None
        self.key=key;self.last=stamp
        if self.since is None:self.since=stamp
        complete=stamp-self.since>=self.settings['goal_dwell_s']-1e-8
        continuous=request.get('completion_policy','goal')=='continuous'
        return dict(r,status=('distance_held' if continuous else 'reached') if complete else 'holding',
            task_completed=complete and not continuous,completion_criteria_sustained=complete,held_s=stamp-self.since)
