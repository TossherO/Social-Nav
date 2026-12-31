"""Validate single destinations and ordered waypoints against the current session."""

import copy
import math

import numpy as np
from navigation.planning.regions import ramp_stop_conflict

from ..passage_site import passage_sites, passage_waiting_pose, transit_ramp
from ..tools.navigation import spatial_context
from .completion import navigation_facts, same_pose, stage_evidence
from .route import (repeated_route_segment, route_replacement_evidence, visited_checkpoints,
                    waypoint_occupancy_diagnostics)
from .tasks import EXACT_POINT_TOLERANCE_M, goal_requires_heading, inside, review_allows_adjustment


def _reject_ramp_stop(session, pose):
    ramp = transit_ramp(session.catalog)
    if ramp is None:
        return
    geometry = getattr(session.navigation, 'geometry', None)
    if ramp_stop_conflict(pose, (ramp['polygon'],), geometry):
        return dict(status='refused', reason='ramp_transit_only',
                    explanation='坡道只可途经。请选择整车离开坡道后的平地作为终点。')


def submit_point(session, goal, feedback, view_id, orientation_source, pose, point_id, yaw, point_ids):
    requirement = goal['requirement']
    goal_id = requirement['goal_id']
    named_point = requirement['target_id'] if requirement['kind']=='point' else ''
    original = session.task_goals.point_xy(requirement) if requirement['kind']=='point' else None
    if named_point and point_id is not None and point_id != named_point:
        return dict(status='refused',reason='use_registered_annotation_point',point_id=named_point,position=original)
    if original is not None and not named_point and point_id is not None:
        return dict(status='refused',reason='use_registered_exact_position',position=original)
    if point_id is not None:
        point=session.catalog.destination(point_id,session.navigation.scope)
        pose=list(point['pose'][:2])
        if yaw is not None:pose.append(yaw)
    refusal = _reject_ramp_stop(session, pose)
    if refusal:
        return refusal
    area = session._passage_waiting_area(goal, feedback)
    if area is not None:
        site = passage_sites(session.catalog)[area['target_id']]
        if not passage_waiting_pose(site, area, pose, getattr(session.navigation, 'geometry', None)):
            return dict(status='refused', reason=area.get('reason', 'passage_wait_on_current_side'),
                        waiting_area=area, explanation=f'{site.name}等候点需让整车停在当前一侧。请结合占据图检查建议位置附近的停车空间。')
    old_selection = goal.get('selected')
    adjustment = session.task_goals.visual_adjustment_state(goal)
    visual_adjustment = session._visual_adjustment_requires_review(goal)
    if visual_adjustment:
        refused = _check_visual_adjustment(session,goal,pose,adjustment)
        if refused:
            return refused
    if len(pose)==2 and goal_requires_heading(requirement, visual_adjustment=visual_adjustment):
        return dict(status='refused',reason='heading_required_for_current_goal',
                    allowed_orientation_sources=session.task_goals.orientation_sources(
                        requirement, visual_adjustment=visual_adjustment))
    nearby_reason = None
    if original is not None and math.dist(pose[:2],original)>EXACT_POINT_TOLERANCE_M:
        if math.dist(pose[:2],original)>session.task_goals.nearby_stop_distance(requirement):
            reason = ('outside_authorized_nearby_stop' if requirement.get('nearby_stop') else
                      'use_registered_annotation_point' if named_point else 'use_registered_exact_position')
            return dict(status='refused',reason=reason,point_id=named_point or None,position=original)
        if visual_adjustment:
            same_stop = (old_selection.get('nearby_stop') and
                         math.dist(pose[:2],old_selection['pose'][:2])<=EXACT_POINT_TOLERANCE_M)
            if same_stop:
                nearby_reason = old_selection['nearby_stop']
            elif requirement['nearby_stop'].get('allow_visual_reselection') is True:
                nearby_reason = 'visual_conditions'
            else:
                return dict(status='refused',reason='nearby_stop_permission_does_not_allow_visual_reselection')
        else:
            blockage = goal.get('recovery_blockage') or {}
            old_handle=(old_selection or {}).get('handle')
            if old_handle is not None and blockage.get('handle')!=old_handle:
                return dict(status='refused',reason='replacement_requires_confirmed_cancel_and_stop')
            proven_occupied = (blockage.get('kind')=='destination_occupied' and blockage.get('current') is True and
                               old_selection and
                               old_handle is not None and
                               math.dist(old_selection['pose'][:2],original)<=EXACT_POINT_TOLERANCE_M)
            if old_handle is not None and not proven_occupied:
                view_stamp=session.spatial_view.record.get('source_stamp_s')
                cancel_stamp=blockage.get('cancel_stamp_s')
                if (type(view_stamp) not in (int,float) or type(cancel_stamp) not in (int,float) or
                        not view_stamp>cancel_stamp):
                    return dict(status='refused',reason='fresh_occupancy_evidence_required_after_cancel')
            if getattr(session.navigation,'geometry',None) is not None:
                original_goal=list(original)
                heading = session.task_goals.heading_field(requirement)
                if heading in requirement:
                    original_goal.append(requirement[heading])
                candidate = session.check_candidate(original_goal,view_id)
                local = candidate.get('local_footprint',{}).get('status')
                proven_occupied = (candidate.get('status')=='available' and
                                   (_candidate_occupied(candidate) or proven_occupied and local!='free'))
            if not proven_occupied:
                return dict(status='refused',reason='original_stop_has_priority',point_id=named_point or None,
                            position=original)
            nearby_reason = 'destination_occupied'
    region = requirement.get('robot_inside_region_id')
    if (visual_adjustment or nearby_reason) and region and not inside(pose[:2],session.catalog.regions[region]['polygon']):
        return dict(status='refused',reason='selected_pose_outside_completion_region')
    # Check the submitted pose itself, even if the model checked a different
    # candidate earlier. A current local free observation can supersede a
    # static occupied cell; unknown evidence is left to the planner.
    camera_view = None
    if point_ids and not (session.direct or requirement.get('semantic_conditions') or requirement.get('visual_preferences')):
        return dict(status='refused',reason='camera_targets_require_a_visual_navigation_goal')
    if point_ids or getattr(session.navigation,'geometry',None) is not None:
        candidate = (session.check_candidate(pose,view_id,point_ids) if point_ids
                     else session.check_candidate(pose,view_id))
        if candidate['status'] != 'available':
            return dict(status='refused',reason='candidate_geometry_unavailable',candidate=candidate)
        if _candidate_occupied(candidate):
            return dict(status='refused',reason='candidate_footprint_occupied',candidate=candidate)
        if visual_adjustment or nearby_reason:
            # XY-only checks can rule out every yaw but cannot certify a particular orientation.
            covered=('free','undetermined') if len(pose)==2 else ('free',)
            if not any(candidate[k]['status'] in covered for k in ('static_footprint','local_footprint')):
                return dict(status='refused',reason='replacement_footprint_not_supported_by_map',candidate=candidate)
        if point_ids:
            camera_view = candidate['camera_view']
            # A specified first stop must be observed even when its view is poor.
            # Mixed priorities do not identify which landmarks are mandatory.
            check_all = session.direct or (requirement.get('semantic_conditions') and not requirement.get('visual_preferences')
                         and (original is None or visual_adjustment))
            outside = [p['point_id'] for p in camera_view['points'] if p['in_horizontal_fov'] is False]
            if check_all and outside:
                session._remember_candidate(candidate)
                return dict(status='refused',reason='candidate_points_outside_horizontal_fov',
                            outside_point_ids=outside,candidate=candidate,
                            guidance='这些标注点超出所选位姿的水平视野。请在许可范围内换位置或朝向再提交。')
    selected = session.select_destination(goal_id,pose,orientation_source,view_id,
                                      nearby_stop=nearby_reason,visual_adjustment=visual_adjustment)
    if selected['status'] != 'selected':
        return selected
    if point_id is not None:
        selected['destination']['selected_point_id']=point_id
    result = session._dispatch_navigation(goal, old_selection, selected['destination'])
    if result['status'] in ('accepted', 'uncertain') and visual_adjustment:
        goal.setdefault('visual_adjustments', []).append(dict(
            pose=list(pose), handle=copy.deepcopy(result['handle']), review=copy.deepcopy(adjustment['review'])))
        goal.setdefault('visual_tried_poses', []).append(list(pose))
    return dict(result, camera_view=camera_view) if camera_view is not None else result


def _candidate_occupied(candidate):
    if candidate['status']!='available':
        return False
    static = candidate['static_footprint']['status']
    local = candidate['local_footprint']['status']
    return local=='occupied' or static=='occupied' and local!='free'


def _check_visual_adjustment(session,goal,pose,state):
    if state['remaining']<=0:
        actions=['wait_for_event','ask_user','fail_task']
        if not goal['requirement'].get('semantic_conditions') and not stage_evidence(session,goal)[0]['missing']:
            actions.append('complete_subtask')
        return dict(status='refused',reason='visual_adjustment_limit_reached',remaining=0,
                    allowed_next_actions=actions)
    review = state['review']
    if not review or not review_allows_adjustment(goal['requirement'],review['result']):
        return dict(status='refused',reason='post_arrival_visual_review_required',remaining=state['remaining'],
                    allowed_next_actions=['record_monitor_review','wait_for_event'])
    now = session.navigation.snapshot()
    facts, proof = stage_evidence(session,goal)
    if (not session.observation_stop(now) or now.get('environment_fault') or
            not session.skill.record['connected'] or session.skill.record['context_lost'] or
            session.skill.record['association_waiting'] or proof.get('handle')!=review['handle'] or
            review['context']!=spatial_context(now) or
            review.get('environment_epoch',0)!=now.get('environment_epoch',0) or
            review.get('association_epoch',0)!=session.skill.record['association_epoch'] or
            not same_pose(facts.get('measured_pose'),review['pose'],session.task_goals.settings)):
        return dict(status='refused',reason='visual_adjustment_requires_current_stop',remaining=state['remaining'],
                    allowed_next_actions=['wait_for_event','ask_user','fail_task'])
    if any(same_pose(pose,tried,session.task_goals.settings) for tried in state['tried_poses']):
        return dict(status='refused',reason='visual_adjustment_pose_already_tried',remaining=state['remaining'],
                    allowed_next_actions=['check_candidate','navigate','wait_for_event','ask_user'])


def submit_route(session, current, state, inputs, view_id, orientation_source, waypoints, final_yaw, waypoint_reason):
    requirement = current['requirement']
    goal_id = requirement['goal_id']
    points=np.asarray(waypoints,dtype=float)
    if (points.ndim!=2 or points.shape[1]!=2 or not 2<=len(points)<=32 or not np.isfinite(points).all() or
            final_yaw is not None and not math.isfinite(final_yaw)):
        return dict(status='refused',reason='route_waypoints_must_be_finite')
    if np.any(np.linalg.norm(np.diff(points,axis=0),axis=1)<1e-6):
        return dict(status='refused',reason='route_has_duplicate_consecutive_points')
    if requirement['kind'] not in ('route','sequence'):
        return dict(status='refused',reason='task_does_not_require_a_route')
    refusal = _reject_ramp_stop(session, points[-1])
    if refusal:
        return refusal
    previous=current['selected']
    original=(previous or {}).get('route')
    blockage=route_replacement_evidence(current)
    prior_handle=(previous or {}).get('handle')
    replacing=blockage is not None
    attempts=current.get('route_attempts',[])
    continuing=False
    if original and prior_handle is not None:
        # A completed free route may be only one leg of the same task.
        record=session.skill.record
        if (not replacing and requirement['kind']=='route' and record['status']=='held'
                and record['handle']==prior_handle):
            if (not session._confirmed_live_hold(state) or state.get('environment_fault')
                    or navigation_facts(session,current,state,previous,record['completed'])['status']!='available'):
                return dict(status='refused',reason='route_continuation_requires_confirmed_stop',
                            guidance='等待新观测，核对上一段的到达和停稳反馈。无需撤销。')
            continuing=True
        else:
            end=original['waypoints'][-1]
            if math.dist(points[-1],end)>1e-6:
                return dict(status='refused',reason='route_replacement_changed_final_position',final_position=end)
            points[-1]=end
        if goal_requires_heading(requirement) and original['final_yaw'] is not None:
            old_yaw=original['final_yaw']
            if final_yaw is not None and abs(math.remainder(final_yaw-old_yaw,2*math.pi))>1e-6:
                return dict(status='refused',reason='route_replacement_changed_required_final_yaw',final_yaw=old_yaw)
            final_yaw=old_yaw
    if replacing:
        attempts=session._archive_route_attempt(current,previous,state,blockage)
        origin=session.spatial_view.record['pose'][:2]
        tolerance=session.task_goals.settings['goal_position_tolerance_m']
        if repeated_route_segment(points,origin,attempts,tolerance):
            return dict(status='refused',reason='route_replacement_repeats_blocked_segment',
                        failed_index=attempts[-1]['failed_index'],
                        guidance='保留终点，并根据当前地图和本次受阻路段选择不同的首段途经点。')
        obstruction=attempts[-1]['blocked_position']
        if obstruction is not None and any(math.dist(point,obstruction)<=tolerance for point in points):
            return dict(status='refused',reason='route_replacement_uses_blocked_position',
                        blocked_position=obstruction)
    elif original and prior_handle is not None and not continuing and (original['waypoints']!=points.tolist() or
            original['final_yaw']!=final_yaw):
        return dict(status='refused',reason='route_replacement_requires_confirmed_blockage')
    if final_yaw is None and any(requirement.get(key) for key in ('facing','semantic_conditions','visual_preferences')):
        return dict(status='refused',reason='route_final_yaw_required_for_semantic_goal')
    if final_yaw is None and 'required_yaw' in requirement:
        final_yaw=float(requirement['required_yaw'])
    checkpoint_waypoint_indices=[]
    if requirement['kind']=='sequence':
        index=visited_checkpoints(attempts,requirement['checkpoints'],session.task_goals.checkpoint_met,
                                  context=spatial_context(state),handle=prior_handle,
                                  start=current.get('resume_checkpoint_count',0))
        for waypoint_index,point in enumerate(points):
            if index<len(requirement['checkpoints']) and session.task_goals.checkpoint_met(requirement['checkpoints'][index],point):
                checkpoint_waypoint_indices.append(waypoint_index)
                index+=1
        if index!=len(requirement['checkpoints']) or not session.task_goals.checkpoint_met(requirement['checkpoints'][-1],points[-1]):
            return dict(status='refused',reason='route_does_not_include_ordered_user_checkpoints')
    from navigation.planning.inputs import load_config
    from navigation.planning.reference import planning_config
    planning=planning_config(load_config())
    rolling=planning if (session.navigation.scope in ('live','manual') and
                         'rolling_horizon_m' in planning['reference']) else None
    waypoint_check=waypoint_occupancy_diagnostics(inputs,points,float(planning['safety_margin_m']),
                                                  rolling_config=rolling, static_guide_cache=session._static_guide_cache)
    distinct=len({tuple(point) for point in points.tolist()})
    review_threshold=max(3,len(requirement.get('checkpoints',[]))+2)
    guidance = None
    if distinct > review_threshold:
        guidance = ('按顺序保留用户指定的全部检查点，核对额外途经点。' if requirement['kind']=='sequence'
                    else '先考虑用三个以内的已知空闲位置表达路线。')
        guidance += '修正占据检查拒绝的位置。确需更多点时在 waypoint_reason 说明具体依据。'
    blocked=next((item['reason'] for item in waypoint_check['waypoints'] if item['reason']),None)
    if blocked:
        result=dict(status='refused',reason=blocked,diagnostics=waypoint_check)
        if blocked=='route_terminal_insufficient_guide_clearance' and replacing:
            result['guidance']='末点附近的空闲范围不足以接入滚动规划。请保留原终点并说明受阻。'
        elif blocked=='route_terminal_insufficient_guide_clearance':
            result['guidance']=('末点附近的空闲范围不足以接入滚动规划。若末点是区域内自选坐标，'
                                '请在同一区域的空闲内部重选，只修改末点。若用户指定了具体位置，请保留该要求并说明受阻。')
        elif guidance is not None:result.update(distinct_waypoints=distinct,guidance=guidance)
        return result
    if distinct>review_threshold and not (isinstance(waypoint_reason,str) and waypoint_reason.strip()):
        return dict(status='refused',reason='route_waypoints_review_required',distinct_waypoints=distinct,
            explanation=guidance,
            diagnostics=waypoint_check)
    selected_yaw=float(session.spatial_view.record['pose'][2] if final_yaw is None else final_yaw)
    selected=session.select_destination(goal_id,[*points[-1].tolist(),selected_yaw],orientation_source,view_id)
    if selected['status']!='selected':return selected
    route=dict(waypoints=points.tolist(),final_yaw=None if final_yaw is None else float(final_yaw),
               yaw_required=final_yaw is not None,waypoint_reason=None if waypoint_reason is None else waypoint_reason.strip())
    if checkpoint_waypoint_indices:
        route['checkpoint_waypoint_indices']=checkpoint_waypoint_indices
    selected['destination']['route']=route
    blockage_check=None
    if replacing and obstruction is not None:
        blockage_check=dict(position=obstruction,frame_id=session.catalog.value['frame_id'],tolerance_m=tolerance)
        selected['destination']['route_blocked_position_check']=blockage_check
    result = session._dispatch_navigation(current, previous, selected['destination'])
    result['waypoint_checks'] = waypoint_check
    if blockage_check is not None and session.navigation.scope == 'manual':
        result['blocked_position_check'] = dict(status='waypoints_clear', scope='submitted_waypoints',
                                                reference_path_checked=False, **blockage_check)
    if result['status'] in ('accepted', 'uncertain'):
        current['selected']['route_dispatched_stamp_s'] = state['stamp_s']
    return result
