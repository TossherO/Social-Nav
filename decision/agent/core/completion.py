"""Measured execution evidence shared by the model input and completion commit."""
import copy
import math

from .tasks import angle_error, inside
from .elevator_links import LIVE_ELEVATOR_DEPARTURES
from ..tools.navigation import spatial_context


def elevator_departure_evidence(session, requirement, state):
    source, destination = requirement.get('floor_id'), requirement.get('to_floor')
    region_id = LIVE_ELEVATOR_DEPARTURES.get((source, destination))
    catalog = session.catalog
    region = catalog.regions.get(region_id)
    result = dict(status='unavailable', floor_id=source, region_id=region_id, stopped=False)
    context = spatial_context(state)
    binding = state.get('map_binding') or {}
    frame = catalog.value['frame_id']
    pose, stamp, now = (state.get(key) for key in ('origin_pose', 'origin_stamp_s', 'stamp_s'))
    if (source != catalog.value.get('floor_id') or region is None or context != session.skill.context or
            state.get('input_stale') or state.get('environment_fault') or state.get('localization_status') != 'valid' or
            binding.get('valid') is not True or not binding.get('map_id') or
            binding.get('map_id') != catalog.value.get('localization_map_id') or
            binding.get('map_frame') != frame or state.get('origin_frame_id') != frame or
            not isinstance(pose, (list, tuple)) or len(pose) != 3 or
            not all(type(v) in (int, float) and math.isfinite(v) for v in (*pose, stamp, now)) or
            not 0 <= now-stamp <= .5):
        return result
    handle = session.skill.record['handle']
    stop_stamp = state.get('stop_measurement_stamp_s')
    stopped = (state.get('stopped') is True and state.get('chassis_state') == 'armed' and
               state.get('chassis_status_fresh') is True and type(stop_stamp) in (int, float) and
               0 <= now-stop_stamp <= .5 and (session._confirmed_live_hold(state) if handle is not None else
                                             state.get('idle_stop_observation') is True))
    return dict(result, status='inside' if inside(pose[:2], region['polygon']) else 'outside',
                stopped=stopped, measured_pose=copy.deepcopy(pose), measurement_stamp_s=stamp,
                stop_stamp_s=stop_stamp, context=context)


def navigation_facts(session, goal, state, selected, proofs, *, require_final_yaw=False):
    live_arrival = (session.navigation.scope == 'live' and state.get('stop_observation') is True and
                    state.get('chassis_state') == 'armed' and state.get('chassis_status_fresh') is True and
                    state.get('origin_frame_id') == session.catalog.value['frame_id'] and
                    state.get('origin_stamp_s') is not None and
                    0 <= state['stamp_s']-state['origin_stamp_s'] <= .5)
    simulation_arrival = (session.navigation.scope == 'simulation' and state.get('execution_feedback') is True and
                          state.get('frame_id') == session.catalog.value['frame_id'])
    manual_arrival = (session.navigation.scope == 'manual' and state.get('manual_arrival_observation') is True and
                      state.get('origin_frame_id') == session.catalog.value['frame_id'] and
                      state.get('origin_stamp_s') is not None and
                      0 <= state['stamp_s']-state['origin_stamp_s'] <= .5 and
                      bool(proofs) and (state.get('manual_arrival_evidence') or state.get('manual_confirmation') or {}).get('handle') == proofs[-1]['handle'])
    held = session.navigation.scope == 'live' and session.skill.record['status'] == 'held'
    if ((session.skill.record['handle'] is not None and not held) or not proofs or
            proofs[-1]['handle'] != selected.get('handle') or
            (held and session.skill.record['handle'] != proofs[-1]['handle']) or
            proofs[-1]['handle']['plan_revision'] != session.state['revision'] or
            proofs[-1].get('context')!=spatial_context(state) or proofs[-1].get('source')!=state.get('source') or
            not (simulation_arrival or live_arrival or manual_arrival) or
            not state.get('stopped') or state.get('input_stale') or
            state.get('localization_status','valid') != 'valid'):
        return dict(status='unproven', reason='matching_task_navigation_and_stop_not_proven')
    proof = copy.deepcopy(proofs[-1])
    if manual_arrival:
        proof['current_manual_arrival_evidence']=copy.deepcopy(state.get('manual_arrival_evidence') or state.get('manual_confirmation'))
    measured_pose = state.get('origin_pose') if live_arrival or manual_arrival else state.get('pose')
    if measured_pose is None:
        return dict(status='unproven',reason='current_base_pose_missing')
    checks = session.task_goals.geometry(goal['requirement'], measured_pose, selected)
    if goal['requirement']['kind'] in ('route','sequence'):
        from .route import validate_route_progress, visited_checkpoints
        progress=validate_route_progress(selected.get('route'),proof)
        if progress['status']!='met':
            return dict(status='unproven',reason=progress['reason'],route_progress=progress)
        checks['route_progress']=progress
        if goal['requirement']['kind']=='sequence':
            checkpoints=goal['requirement']['checkpoints']
            count=visited_checkpoints(goal.get('route_attempts',[]),checkpoints,session.task_goals.checkpoint_met,
                                     current_visits=progress['visits'],handle=proof['handle'],context=proof['context'],
                                     route_map_bindings=proof.get('route_map_bindings'),
                                     start=goal.get('resume_checkpoint_count',0))
            checks['sequence_checkpoint_progress']=dict(confirmed_count=count,required_count=len(checkpoints))
            if count!=len(checkpoints):
                return dict(status='unproven',reason='ordered_user_checkpoint_evidence_incomplete',checks=checks)
    if goal['requirement']['kind']=='reference' or selected.get('nearby_stop'):
        import numpy as np
        actual=np.asarray(measured_pose,float);chosen=np.asarray(selected.get('pose'),float)
        checks['selected_position_met']=bool(actual.shape==(3,) and chosen.shape in ((2,),(3,)) and
            np.isfinite(actual).all() and np.isfinite(chosen).all() and
            np.linalg.norm(actual[:2]-chosen[:2])<=session.task_goals.settings['goal_position_tolerance_m'])
    if any(value is False for value in checks.values()):
        return dict(status='not_met', checks=checks)
    # A valid first stop can supply visual review evidence before the final yaw is reached.
    final_yaw = goal['requirement'].get('required_yaw')
    if final_yaw is not None and 'required_yaw_met' not in checks:
        checks['required_yaw_met'] = session.task_goals.yaw_met(measured_pose,final_yaw)
        if require_final_yaw and checks['required_yaw_met'] is False:
            return dict(status='not_met', checks=checks)

    return dict(status='available', proof=proof, checks=checks, measured_pose=measured_pose)


def same_pose(first, second, settings):
    if not all(isinstance(pose,(tuple,list)) and len(pose)==3 and
               all(type(v) in (int,float) and math.isfinite(v) for v in pose) for pose in (first,second)):
        return False
    return (math.dist(first[:2],second[:2]) <= settings['goal_position_tolerance_m'] and
            angle_error(first[2],second[2]) <= settings['goal_yaw_tolerance_rad'])


def stop_before_follow_review(req):
    """Latch measured conditions before requesting the Agent's completion decision."""
    return (req.get('stage_type') == 'follow' and (req.get('robot_inside_region_id') or req.get('target_stopped'))
            and not req.get('semantic_conditions') and not req.get('visual_preferences')
            and (req.get('target_stopped') or not (req.get('monitor') or {}).get('continuous_region_id')))


def follow_motion(state, handle):
    follow=state.get('follow_status') or {}
    motion=follow.get('target_motion')
    if (not motion or not handle or follow.get('handle')!=handle or follow.get('status')!='running'
            or follow.get('phase')!='tracking_3d' or state.get('input_stale') or state.get('environment_fault')
            or state.get('localization_status','valid')!='valid'
            or motion['target_identity']!=follow.get('target_identity')
            or motion['target_generation']!=follow.get('target_generation')
            or not 0<=state['stamp_s']-motion['stamp_s']<.5):
        return None
    return motion


def follow_stop_ready(motion):
    """Do not end the approach just because the person stopped far ahead."""
    if not motion or motion.get('stopped') is not True:
        return False
    distance = motion.get('follow_goal_distance_m')
    person = motion.get('person_distance_m')
    desired = motion.get('follow_distance_m')
    adjusted = motion.get('adjusted_goal_distance_m')
    offset = motion.get('goal_adjustment_m')
    has_adjustment = adjusted is not None or offset is not None
    values = (distance, person, desired) + ((adjusted, offset) if has_adjustment else ())
    if not all(type(v) in (int, float) and math.isfinite(v) and v >= 0 for v in values):
        return False
    if has_adjustment:
        return adjusted <= .25 and person <= desired + max(.5, offset)
    return distance <= .5 and person <= desired + .5


def completion_region(session, req, state, catalog):
    region_id = req['robot_inside_region_id']
    region = catalog.regions.get(region_id) if catalog is not None else None
    simulated = session.navigation.scope == 'simulation'
    pose = state.get('pose' if simulated else 'origin_pose')
    stamp = state.get('stamp_s' if simulated else 'origin_stamp_s')
    frame = state.get('frame_id' if simulated else 'origin_frame_id')
    binding = state.get('map_binding') or {}
    valid = (region is not None and frame == session.catalog.value['frame_id']
             and (simulated or binding.get('valid') is True and binding.get('map_frame') == frame)
             and not state.get('input_stale') and state.get('localization_status', 'valid') == 'valid'
             and isinstance(pose, (tuple, list)) and len(pose) == 3
             and all(type(v) in (int, float) and math.isfinite(v) for v in pose)
             and type(stamp) in (int, float) and type(state.get('stamp_s')) in (int, float)
             and 0 <= state['stamp_s'] - stamp <= .5)
    status = 'unknown' if not valid else 'inside' if inside(pose[:2], region['polygon']) else 'outside'
    return dict(floor_id=req.get('to_floor', session.catalog.value.get('floor_id')),
                region_id=region_id, status=status, stamp_s=stamp if valid else None)


def stage_evidence(session, goal, *, state=None, presented_seating_rgb=False):
    # A delayed review can use the frame already shown during the same verified stationary interval.
    req = goal['requirement']
    stage = req.get('stage_type','navigation')
    if state is None:
        state = session.navigation.snapshot()
    settings = session.task_goals.settings
    selected = goal.get('selected') or {}
    proofs = [p for p in session.skill.record['completed'] if p['goal_id']==req['goal_id']]
    pose = state.get('pose') if session.navigation.scope=='simulation' else state.get('origin_pose')
    facts = dict(requirement=copy.deepcopy(req), scope=session.navigation.scope,
                 measured_pose=pose, frame_id=session.catalog.value['frame_id'], stopped=state.get('stopped'),
                 measurement_stamp_s=state.get('origin_stamp_s') if session.navigation.scope!='simulation' else state['stamp_s'],
                 source=state.get('source'), clock_domain=state['clock_domain'], missing=[])
    proof = {}
    missing = facts['missing']
    entered = goal.get('entered') or {}
    earliest = entered.get('stamp_s')
    seating_stop_since = None
    if state.get('input_stale') or state.get('localization_status','valid')!='valid':
        missing.append('fresh_localization')
    if session.navigation.scope=='shadow':
        missing.append('execution_feedback_unavailable_in_shadow')
    completion_catalog = session.catalog
    rgb = (session.observation.record if session.observation else {})
    view = (session.spatial_view.record if session.spatial_view else {})
    if stage in ('navigation','seating'):
        arrival = navigation_facts(session,goal,state,selected,proofs)
        proof = arrival.pop('proof',{})
        facts.update(arrival)
        if selected.get('pose') and pose:
            target=selected['pose']
            facts['distance_to_selected_m']=math.dist(pose[:2],target[:2])
            if len(target)==3:
                facts['yaw_error_rad']=angle_error(pose[2],target[2])
            if req['kind'] in ('route','sequence') and facts['distance_to_selected_m']>settings['goal_position_tolerance_m']:
                missing.append('route_endpoint')
        if arrival['status']!='available':
            missing.append(arrival.get('reason','navigation_geometry'))
        elif facts['checks'].get('required_yaw_met') is False:
            missing.append('required_yaw')
        if stage=='seating':
            selection=selected.get('seating')
            if not selection or not same_pose(pose,selected.get('pose'),settings):
                missing.append('seating_selected_pose')
            else:
                facts['table_selection']={key: copy.deepcopy(selection[key])
                    for key in ('source_stamp_s','mapped_round_table')
                    if key in selection}
            seating_stop_since = state.get('seating_stop_since_s')
            stop_episode_valid = (type(seating_stop_since) in (int,float) and
                                  0<=seating_stop_since<=state['stamp_s'])
            if not stop_episode_valid:
                seating_stop_since = None
            if (not session.observation_stop(state) or state.get('environment_fault') or
                    'seating_stop_since_s' in state and not stop_episode_valid):
                missing.append('confirmed_stop')
            if stop_episode_valid:
                facts['seating_stop_since_s'] = seating_stop_since
        if proof:
            earliest = proof['stamp_s']
            facts['arrival_stamp_s'] = earliest
            earliest = proof.get('stop_stamp_s',earliest)
            if seating_stop_since is not None:
                earliest = max(earliest,seating_stop_since)
            facts['handle'] = proof['handle']
        if req.get('facing') or (req['kind']=='reference' and req.get('target_id') and 'max_distance_m' not in req
                                 and not req.get('semantic_conditions') and not req.get('visual_preferences')):
            if (not view or pose is None or earliest is None or view['source_stamp_s']<earliest or
                    not same_pose(view.get('pose'),pose,settings)):
                missing.append('current_post_arrival_map')
            if req.get('facing') and facts.get('yaw_error_rad',math.inf)>settings['goal_yaw_tolerance_rad']:
                missing.append('selected_heading')
    elif stage=='follow':
        follow = state.get('follow_status') or {}
        target = session._observed_follow_target(follow)
        facts['observed_follow_target'] = target
        if req.get('follow_passage') and not goal.get('follow_passage_proof'):
            missing.append('awaiting_local_follow_passage_handoff')
        motion=follow_motion(state,selected.get('handle'))
        if stop_before_follow_review(req):
            proof = proofs[-1] if proofs else {}
            source='follow_target_stop' if req.get('target_stopped') else 'follow_region_entry'
            if (not proof.get('stopped') or proof.get('handle') != selected.get('handle')
                    or proof.get('semantic', {}).get('source') != source
                    or not session._follow_stop_confirmed(proof)):
                missing.append('confirmed_follow_stop')
            else:
                motion=proof['semantic'].get('target_motion')
        elif not target or follow.get('status')!='running' or follow.get('handle')!=selected.get('handle'):
            missing.append('current_follow_target')
        if motion:facts['target_motion']=motion
        if req.get('target_stopped') and not follow_stop_ready(motion):
            missing.append('follow_goal_not_reached' if motion and motion.get('stopped') else 'target_stopped')
    elif stage=='elevator':
        proof = goal.get('destination_localization') or {}
        association = proof.get('association') or {}
        binding = state.get('map_binding') or {}
        facts['destination_association'] = association
        if (not proof or session.catalog.value.get('floor_id')!=req['to_floor'] or not binding.get('valid') or
                any(association.get(k)!=binding.get(k) for k in ('map_id','association_session','association_generation')) or
                [association.get(k) for k in ('local_session_id','local_generation','local_frame')]!=
                [state.get(k) for k in ('session_id','generation','frame_id')]):
            missing.append('destination_map_association')
            completion_catalog = None
        if not session.observation_stop(state):
            missing.append('destination_stop')
    elif stage=='assisted_passage':
        missing.append('awaiting_local_passage_handoff')
    elif stage=='observation':
        if session.needs_person_reference(req['goal_id']):
            missing.append('saved_follow_reference')
        if not session.observation_stop(state):
            missing.append('confirmed_stop')
        proof = dict(scope=session.navigation.scope,stamp_s=state['stamp_s'],clock_domain=state['clock_domain'],
                     stopped=state.get('stopped'),physical_acceptance=False)
    else:
        missing.append('stage_skill_not_available')
    if req.get('robot_inside_region_id'):
        region = completion_region(session, req, state, completion_catalog)
        facts['completion_region'] = region
        if region['status'] != 'inside':
            missing.append('completion_region_' + region['status'])
    adjustments = goal.get('visual_adjustments',[])
    adjustment = adjustments[-1] if adjustments else None
    needs_rgb = (stage in ('observation','seating') or stage=='follow' and not stop_before_follow_review(req)
                 or bool(req.get('semantic_conditions') or adjustment))
    rgb_stamp = (rgb.get('rgb') or {}).get('stamp_s')
    rgb_source_matches = (rgb.get('local_identity')==spatial_context(state)['local_identity'] and
                          (state.get('map_binding') is None or rgb.get('map_binding')==state['map_binding']))
    if (rgb and rgb['rgb'].get('status')=='valid' and rgb['clock_domain']==state['clock_domain'] and
            (stage not in ('navigation','seating') or rgb_source_matches) and
            earliest is not None and type(rgb_stamp) in (int,float) and earliest<=rgb_stamp<=state['stamp_s'] and
            (stage!='seating' or earliest<rgb_stamp and
             (state['stamp_s']-rgb_stamp<=3. or presented_seating_rgb and seating_stop_since is not None)) and
            (adjustment is None or rgb_stamp>adjustment['review']['source_stamp_s']) and
            (stage=='follow' or same_pose(rgb.get('base_pose'),state.get('pose'),settings))):
        facts['rgb'] = dict(observation_id=rgb['observation_id'],source_stamp_s=rgb_stamp,
                            age_s=state['stamp_s']-rgb_stamp,input_fingerprint=rgb['input_fingerprint'])
    elif needs_rgb:
        missing.append('current_rgb')
    review = goal.get('required_visual_review')
    if (stage=='navigation' and review and
            review['handle']==selected.get('handle') and
            (not facts.get('rgb') or facts['rgb']['source_stamp_s']<=review['source_stamp_s'])):
        missing.append('new_rgb_after_unsatisfied_visual_review')
    if view:
        facts['map_view'] = dict(view_id=view['view_id'],source_stamp_s=view['source_stamp_s'])
    return facts, proof
