"""Apply current T3 proposals to their original seating stage."""
import copy
import json
import math
import time
import uuid

from ..tools.navigation import spatial_context
from decision.vlm.t3 import POSE_REJECTION_REASONS, table_keepout_circle
from decision.vlm.t3.direct import T3_DECISION_TIMEOUT_S
from perception.environment.context import fingerprint


def round_table_for_catalog(catalog, table_id):
    from decision.vlm.t3.geometry import validate_round_table
    from .. import ROOT

    config = ROOT/'decision/vlm/t3/configs/round_tables.json'
    place = catalog.places.get(table_id)
    if not place:
        raise ValueError('seating_table_not_annotated')
    radius = json.loads(config.read_text()).get(catalog.value['floor_id'], {}).get(table_id)
    if radius is None or place.get('pose') is None:
        return None
    table = dict(id=table_id, center_xy_m=place['pose'][:2], radius_m=radius,
                 map_id=catalog.value.get('localization_map_id'))
    try:
        validate_round_table(table)
    except ValueError as error:
        raise ValueError('seating_round_table_geometry_invalid') from error
    return table


def observation_history(goal, after_s):
    # Count dispatched observation goals, including approaches that became blocked.
    history = dict(after_s=after_s, visited_xy_m=copy.deepcopy(goal.get('seating_views', [])))
    if rejected := goal.get('seating_rejected_poses'):
        history['rejected_views'] = copy.deepcopy(rejected)
    return history


def remember_rejected_pose(goal, pose, reason):
    rejected = goal.setdefault('seating_rejected_poses', [])
    rejected[:] = [item for item in rejected if
                   math.dist(pose[:2], item['pose'][:2]) >= .35 or
                   abs(math.remainder(pose[2]-item['pose'][2],2*math.pi)) >= math.pi/6]
    rejected.append(dict(pose=list(pose), reason=reason[:128]))
    del rejected[:-8]


def current_frame_binding(navigation, feedback, *, after_s=0.):
    record = navigation.value.get('observation') or {}
    rgb = record.get('rgb') or {}
    context = spatial_context(feedback)
    if (rgb.get('status')=='valid' and record.get('clock_domain')==context['clock_domain'] and
            record.get('local_identity')==context['local_identity'] and record.get('map_binding')==context['map_binding'] and
            all(type(stamp) in (int,float) and after_s<stamp<=feedback['stamp_s'] and feedback['stamp_s']-stamp<=3.
                for stamp in (record.get('stamp_s'),rgb.get('stamp_s')))):
        return record.get('input_fingerprint')
    return None


def task_binding(session, goal):
    identity = dict(task_id=session.state['task_id'], revision=session.state['revision'], goal=goal['binding'])
    if goal.get('operator_handoff'):
        identity['operator_handoff'] = goal['operator_handoff']
    return fingerprint(identity)


def sync_operator(session, stage):
    """Only the active seating goal or the one immediately after a follow accepts early poses."""
    mode = session.t3_selection
    if mode == 'auto':
        return
    if stage and stage['requirement'].get('stage_type') == 'follow':
        goals = session.task_goals.goals
        stage = next((b for a,b in zip(goals,goals[1:]) if a is stage), None)
    binding = task_binding(session,stage) if stage and stage['requirement'].get('stage_type')=='seating' else None
    if binding == session.t3_operator_binding:
        return
    value = dict(task_binding=binding,mode=mode) if binding else None
    ack = session.navigation.client.exchange('agent_seating_operator',value)
    if not ack.get('accepted'):
        raise ValueError(ack.get('error') or 'seating_operator_unavailable')
    session.t3_operator_binding = binding


def start_selection(session,goal,instruction,roi,*,table_id=None):
    nav=session.navigation
    context=session._applying_context
    if nav.scope not in ('manual','live') or not hasattr(nav,'client'):
        return dict(status='unavailable',reason='stage_skill_not_available',stage_type='seating')
    if roi is not None and table_id is not None:
        return dict(status='refused',reason='seating_table_id_and_roi_are_alternative_hints')
    if session.seating_active is not None or session.seating_pending is not None:
        return dict(status='refused',reason='seating_selection_already_active')
    feedback = nav.snapshot()
    if (not context or not session._current_rgb_context(context,session.observation,feedback) or
            not session.observation_stop(feedback)):
        return dict(status='refused',reason='seating_requires_stopped_vehicle_and_current_rgb')
    if session.skill.record['handle'] and not session._confirmed_live_hold(feedback):
        return dict(status='refused',reason='cancel_and_confirm_existing_call_first')
    binding = context['observation_binding']
    if roi is None:
        binding = current_frame_binding(nav,feedback) or binding
    return _submit_selection(session,goal,feedback,binding,instruction,roi,table_id)


def start_operator_selection(session, goal, feedback):
    """A human chose to end the preceding stage. No model ROI or arrival is implied."""
    req = goal['requirement']
    after = goal['entered']['stamp_s']
    binding = current_frame_binding(session.navigation,feedback,after_s=after)
    try:
        if (session.observation_stop(feedback) and binding and session.skill.context==spatial_context(feedback)
                and feedback.get('goal_idle') and session.t3_selection=='manual' and req.get('stage_type')=='seating'):
            result = _submit_selection(session,goal,feedback,binding,req['description'],None,req.get('table_id'))
            if result['status']=='selecting':
                session.state['reason']=None
                session._save('operator_t3_started')
                return
            if result['reason'] not in ('seating_waiting_for_new_view','seating_vehicle_stop_unavailable',
                                        'seating_rgb_observation_expired','seating_selection_busy'):
                session.stop('needs_clarification',result['reason'])
                return
    except (OSError,EOFError,ValueError):
        session.stop('needs_clarification','seating_selection_unavailable')
        return
    if feedback['stamp_s']-after > 8.:
        session.stop('needs_clarification','seating_waiting_for_new_view')


def _submit_selection(session,goal,feedback,binding,instruction,roi,table_id):
    nav=session.navigation
    selection = dict(selection_id=uuid.uuid4().hex, observation_binding=binding,
                     task_binding=task_binding(session,goal),
                     instruction=instruction, manual_observation=observation_history(goal, 0.))
    if getattr(session,'t3_selection','auto') != 'auto':
        sync_operator(session,goal)
        selection['operator_mode'] = session.t3_selection
    if roi is not None:
        selection['roi'] = roi
    if table_id is not None:
        try:
            table = round_table_for_catalog(session.catalog, table_id)
        except ValueError as error:
            return dict(status='refused',reason=str(error),table_id=table_id)
        if table is not None:
            selection['round_table'] = table
        if name := session.catalog.places[table_id].get('name'):
            selection['instruction'] = f"{instruction}。目标桌：{name}"
    started = time.monotonic()
    ack=nav.client.exchange('agent_seating_select',selection)
    if (not ack.get('accepted') or ack.get('selection_id')!=selection['selection_id'] or
            ack.get('task_binding')!=selection['task_binding']):
        return dict(status='unavailable',reason=ack.get('error') or 'seating_selection_rejected')
    goal['selected'] = None
    session.seating_pending=dict(**selection,goal_id=goal['requirement']['goal_id'],
        revision=session.state['revision'],context=spatial_context(feedback),
        environment_epoch=feedback.get('environment_epoch',0),started=started)
    session.state['status']='waiting_seating'
    return dict(status='selecting',selection_id=selection['selection_id'])


def footprint_approved(session, pending, result, checked):
    if checked.get('status')!='available':
        return False
    local = checked['local_footprint']['status']
    static = checked['static_footprint']['status']
    if local=='unknown':
        return (static=='free' and result.get('status')=='observation'
                and result.get('mapped_reference_verified') is True
                and 'manual_observation' in pending and session.navigation.scope=='manual')
    return local=='free' and (static=='free' or (
        static in ('occupied','unknown') and result.get('conditional_prior_cleared') is True
        and result.get('path_status')=='path_found'))


def current_context(session, selection, feedback):
    return (selection['revision']==session.state['revision'] and
            spatial_context(feedback)==selection['context'] and
            feedback.get('environment_epoch',0)==selection.get('environment_epoch',0) and
            not feedback.get('environment_fault') and not feedback.get('input_stale') and
            feedback.get('localization_status','valid')=='valid')


def matching_proposal(session, pending, result, feedback):
    binding = feedback.get('map_binding') or {}
    return (current_context(session,pending,feedback) and
            result.get('selection_id')==pending['selection_id'] and
            result.get('task_binding')==pending['task_binding'] and
            result.get('source_observation_binding')==pending['observation_binding'] and
            result.get('local_identity')==pending['context']['local_identity'] and
            result.get('clock_domain')==feedback.get('clock_domain') and
            bool(result.get('map_binding')) and
            all(binding.get(key)==value for key,value in result['map_binding'].items()) and
            result['map_binding'].get('map_frame')==session.catalog.value['frame_id'] and
            isinstance(result.get('request_binding'),str) and bool(result['request_binding']) and
            session.observation_stop(feedback))


def _await_reselection(session, pending, response):
    if (response.get('accepted') and response.get('status') == 'selecting'
            and all(response.get(k) == pending[k] for k in ('selection_id', 'task_binding'))):
        session.state['status'] = 'waiting_seating'
        return True
    return False


def poll_selection(session):
    pending=session.seating_pending
    result=session.navigation.value.get('seating') or {}
    feedback = session.navigation.snapshot()
    # Human selection uses the task deadline. The independent model request still has its own timeout.
    deadline = float('inf') if pending.get('operator_mode') else pending['started']+T3_DECISION_TIMEOUT_S
    if not current_context(session,pending,feedback):
        result=dict(status='unavailable',reason='seating_proposal_expired_or_context_changed')
    elif time.monotonic()>=deadline:
        result=dict(status='unavailable',reason='seating_selection_timeout')
    elif result.get('selection_id')!=pending['selection_id'] or result.get('status')=='selecting':
        return
    session.state.update(status='ready',reason=None)
    goal=session.task_goals.current(pending['goal_id'])
    reason=result.get('reason')
    footprint_check = None
    rejected_pose = None
    if (result.get('status')=='unavailable' and
            result.get('proposal_phase') in ('observe','park') and result.get('proposed_pose') and
            matching_proposal(session,pending,result,feedback) and
            result.get('geometry_rejection',reason) in POSE_REJECTION_REASONS):
        rejected_pose = result['proposed_pose'], result.get('geometry_rejection',reason)
    if result.get('status') in ('selected','observation'):
        reason = None
        observing = result['status']=='observation'
        if not matching_proposal(session,pending,result,feedback):
            reason='seating_proposal_expired_or_context_changed'
        else:
            proposal_id = {key: result[key] for key in ('selection_id','task_binding','request_binding','sequence')}
            checked_result = session.navigation.client.exchange('agent_seating_recheck', proposal_id)
            session.navigation.tick()
            # Reuse the exact same map and body the runtime just checked. Rendering
            # another RGB and map here can outlive the one-shot parking approval.
            parking = checked_result.get('t3_parking') if not observing else None
            if not parking:
                session.prepare_current_images()
            feedback=session.navigation.snapshot()
            if time.monotonic()>=deadline:
                reason='seating_selection_timeout'
            elif (pending.get('operator_mode') and current_context(session,pending,feedback)
                  and _await_reselection(session, pending, checked_result)):
                return
            elif not checked_result.get('accepted') or checked_result.get('status')=='unavailable':
                reason=checked_result.get('reason') or checked_result.get('error') or 'seating_current_geometry_unavailable'
                geometry_reason = checked_result.get('geometry_rejection',reason)
                if (checked_result.get('accepted') and geometry_reason in POSE_REJECTION_REASONS and
                        matching_proposal(session,pending,checked_result,feedback) and
                        checked_result.get('request_binding')==result['request_binding']):
                    rejected_pose = result['pose'], geometry_reason
            elif (not matching_proposal(session,pending,checked_result,feedback) or
                  any(checked_result.get(key)!=result.get(key) for key in
                      ('request_binding','status','pose','sequence','source_stamp_s')) or
                  not 0<=feedback['stamp_s']-checked_result['geometry_stamp_s']<=1.5):
                reason='seating_proposal_expired_or_context_changed'
            else:
                result=checked_result
        if reason is None:
            if parking:
                view = None
                checked = result.get('parking_footprint_check') or {}
            else:
                view = session.spatial_view.record['view_id'] if session.spatial_view else None
                checked = session.check_candidate(result['pose'], view)
            if not footprint_approved(session,pending,result,checked):
                reason='seating_footprint_not_currently_free'
                footprint_check = dict(status=checked.get('status'), reason=checked.get('reason'),
                    static=checked.get('static_footprint', {}).get('status'),
                    local=checked.get('local_footprint', {}).get('status'))
                if pending.get('operator_mode') and footprint_check['status']=='available':
                    retry=session.navigation.client.exchange('agent_seating_reselect',proposal_id)
                    if _await_reselection(session, pending, retry):
                        return
                if footprint_check['status']=='available' and (
                        {footprint_check['static'],footprint_check['local']} & {'occupied','outside'}):
                    rejected_pose = result['pose'], (
                        f"seating_footprint_static_{footprint_check['static']}_local_{footprint_check['local']}")
            else:
                destination=dict(goal_id=pending['goal_id'],task_goal_binding=goal['binding'],place_id=pending['goal_id'],
                    pose=result['pose'],orientation_source='semantic',view_id=view,reference='base_link',
                    frame_id=session.catalog.value['frame_id'],requirement=goal['requirement'])
                if parking:
                    destination['t3_parking'] = parking
                if 'round_table' in pending:
                    destination['map_keepout_circle'] = table_keepout_circle(pending['round_table'])
                    if not observing and session.navigation.scope=='manual':
                        destination['use_local_approach'] = True
                outcome=session.skill.start(destination,session.state['revision'])
                if outcome['status'] in ('accepted','uncertain'):
                    if not observing:
                        goal['selected']=dict(copy.deepcopy(destination),handle=outcome['handle'],seating=copy.deepcopy(result))
                    session.observation=session.spatial_view=None
                    session.state['status']='waiting_navigation'
                    if outcome['status']=='accepted':
                        session.seating_active=dict(**pending,handle=copy.deepcopy(outcome['handle']))
                        if observing:
                            session.seating_active['observation_pose'] = result['pose']
                            goal.setdefault('seating_views',[]).append(result['pose'][:2])
                            session.conversation.notice('seating_observation_goal',pose=result['pose'])
                elif (parking and outcome['status']=='refused' and
                      outcome.get('reason')=='seating_parking_geometry_expired' and
                      not pending.get('parking_refresh')):
                    # The runtime explicitly rejected this goal before forwarding.
                    # Recheck the same proposal once on the next tick, never retry an uncertain ACK.
                    pending['parking_refresh'] = True
                    session.state.update(status='waiting_seating',reason='seating_parking_geometry_expired')
                    session._save('seating_parking_refresh',proposal_id)
                    return
                else:reason=outcome.get('reason') or 'seating_navigation_refused'
    if rejected_pose is not None:
        remember_rejected_pose(goal,*rejected_pose)
    if session.seating_active is None:
        cancel_selection(session,pending)
    else:
        session.seating_pending=None
    session.conversation.notice('seating_selection',goal_id=pending['goal_id'],selection_id=pending['selection_id'],
                                status=session.state['status'],reason=reason,
                                rejected_pose=None if rejected_pose is None else rejected_pose[0])
    session._save('seating_selection',dict(request=pending,result=result,reason=reason,
                                          footprint_check=footprint_check,rejected_pose=rejected_pose))


def cancel_selection(session,selection=None):
    value=selection or session.seating_active or session.seating_pending
    session.seating_active=None
    session.seating_pending=None
    if value:
        try:session.navigation.client.exchange('agent_seating_cancel',dict(selection_id=value['selection_id']))
        except (OSError,EOFError,ValueError):pass


def poll_observation_arrival(session, active):
    """Resume seating after reaching a view or stopping after a blocked approach."""
    skill = session.skill.record
    feedback = session.navigation.snapshot()
    if (not current_context(session,active,feedback) or skill.get('context_lost') or not skill.get('connected')):
        session.stop('needs_clarification','seating_observation_context_changed')
        return
    if skill['handle']==active['handle'] and skill['status']!='held':
        if 'blocked_cancel_stamp_s' in active:
            return
        observation = session.skill.current_planning_observation(feedback)
        blockage = skill.get('blockage') or {}
        confirmed = (skill['status']=='blocked' and blockage.get('current') is True and
                     observation is not None and observation['status']=='blocked' and
                     session.skill.blockage_matches_feedback(blockage,feedback))
        reason = session.state.get('reason')
        if observation is not None and observation['status']=='blocked':
            if observation['reason']=='start_footprint_occupied':
                reason = ('seating_observation_start_occupied' if confirmed
                          else 'seating_observation_reference_waiting')
            elif confirmed:
                active['blocked_cancel_stamp_s'] = feedback['stamp_s']
                skill['recovery_cancel_stamp_s'] = feedback['stamp_s']
                session.skill.cancel(reason='seating_observation_path_blocked')
                reason = 'seating_observation_reselect_after_stop'
        elif observation is not None and observation['status']=='clear' and skill['status']=='running':
            reason = None
        if reason != session.state.get('reason'):
            session.state['reason'] = reason
            session._save('seating_observation_reference',dict(goal_id=active['goal_id'],reason=reason,
                          planning_observation=observation))
        return
    proof = skill['completed'][-1] if skill['completed'] else {}
    reselecting = 'blocked_cancel_stamp_s' in active
    if reselecting:
        stopped = skill.get('recovery_stop') or {}
        if skill['status']!='cancelled' or stopped.get('handle')!=active['handle']:
            session.stop('needs_clarification','seating_observation_blocked_stop_unavailable')
            return
        if not session.observation_stop(feedback):
            return
    elif proof.get('handle')!=active['handle'] or (skill['status'] not in ('held','succeeded')):
        session.stop('needs_clarification','seating_observation_arrival_unavailable')
        return
    else:
        manual_evidence = feedback.get('manual_arrival_evidence') or feedback.get('manual_confirmation') or {}
        wait_started = active.setdefault('arrival_wait_started',time.monotonic())
        if (not session.observation_stop(feedback) or session.navigation.scope=='manual' and
                (feedback.get('manual_arrival_observation') is not True or manual_evidence.get('handle')!=active['handle'])):
            if time.monotonic()-wait_started>=8.:
                session.stop('needs_clarification','seating_observation_arrival_unavailable')
            return
    if 'wait_started' not in active:
        active['wait_started'] = time.monotonic()
        # Require a new RGB and scan after the arrival/stop measurement.
        active['after_s'] = feedback['stamp_s']
    after = active['after_s']
    binding = current_frame_binding(session.navigation,feedback,after_s=after)
    if not binding:
        if time.monotonic()-active['wait_started']>=8.:
            session.stop('needs_clarification','seating_waiting_for_new_view')
        return
    selection = {key: copy.deepcopy(active[key]) for key in ('instruction','task_binding','round_table','operator_mode') if key in active}
    selection['selection_id'] = uuid.uuid4().hex
    selection['observation_binding'] = binding
    goal = session.task_goals.current(active['goal_id'])
    selection['manual_observation'] = observation_history(goal, after)
    if not active.get('proposal_cancelled'):
        session.navigation.client.exchange('agent_seating_cancel',dict(selection_id=active['selection_id']))
        active['proposal_cancelled']=True
    started = time.monotonic()
    ack = session.navigation.client.exchange('agent_seating_select',selection)
    if (ack.get('error') in ('seating_waiting_for_new_view','seating_vehicle_stop_unavailable',
                            'seating_rgb_observation_expired','seating_selection_busy') and
            time.monotonic()-active['wait_started']<8.):
        return
    if (not ack.get('accepted') or ack.get('selection_id')!=selection['selection_id'] or
            ack.get('task_binding')!=selection['task_binding']):
        session.stop('needs_clarification',ack.get('error') or 'seating_observation_restart_refused')
        return
    session.seating_active = None
    session.seating_pending = dict(**selection,goal_id=active['goal_id'],revision=active['revision'],
                                   context=active['context'],environment_epoch=active.get('environment_epoch',0),
                                   started=started)
    session.state.update(status='waiting_seating',reason=None)
    event = 'seating_observation_reselected' if reselecting else 'seating_observation_arrived'
    session._save(event,dict(goal_id=active['goal_id'],pose=active['observation_pose'],after_s=active['after_s']))


def poll_navigation(session):
    active=session.seating_active
    if active is None:return
    if 'observation_pose' in active:
        poll_observation_arrival(session,active)
        return
    skill = session.skill.record
    feedback = session.navigation.snapshot()
    if not current_context(session,active,feedback) or skill['context_lost']:
        session.stop('needs_clarification','seating_parking_context_changed')
    elif skill['status'] not in ('running','blocked','holding') or skill['handle']!=active['handle']:
        cancel_selection(session)
