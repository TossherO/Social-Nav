"""Operator handoff while keeping the current mapped runtime alive."""
import copy
import math
import time

from ..tools.navigation import spatial_context
from ..passage_site import passage_exit_reached, passage_sites, passage_waiting_area, passage_waiting_pose

RELEASE_PROMPT_DELAY_S = 3.


def start(session, stage):
    requirement = stage['requirement']
    site = passage_sites(session.catalog)[requirement['target_id']]
    session.state['assisted_passage'] = dict(
        goal_id=requirement['goal_id'], target_id=site.target_id, target_name=site.name,
        exit_side=requirement.get('exit_side'), context=copy.deepcopy(session.skill.context),
        phase='releasing', release_started_mono=time.monotonic(), release_failed=False,
        release_stamp_s=None, ready_stamp_s=None, entry_pose=None, ready_arm_revision=None)
    session.presented_completion = session._pending_model_review = None
    session.state.update(status='waiting_passage', reason='assisted_passage_releasing')
    session._save('assisted_passage_entered')


def _stopped(session, passage, feedback):
    stamp = feedback.get('stop_measurement_stamp_s')
    return (feedback.get('stopped') is True and not feedback.get('input_stale') and
            not feedback.get('environment_fault') and feedback.get('localization_status') == 'valid' and
            feedback.get('origin_frame_id') == session.catalog.value['frame_id'] and
            feedback.get('origin_pose') is not None and (feedback.get('map_binding') or {}).get('valid') is True and
            spatial_context(feedback) == passage['context'] and
            type(stamp) in (int, float) and math.isfinite(stamp))


def _disarmed(feedback):
    return (feedback.get('chassis_state') == 'disarmed' and feedback.get('chassis_status_fresh') is True and
            type(feedback.get('chassis_arm_revision')) is int)


def operator_status(session, feedback):
    passage = session.state.get('assisted_passage')
    status = session.state['status']
    if not passage or status not in ('waiting_passage', 'paused', 'stopping'):
        return {}
    name = passage['target_name']
    if status == 'paused':
        hint = f'{name}人工通行已暂停。'
    elif status == 'stopping':
        hint = f'正在结束{name}人工通行。'
    elif passage['phase'] == 'releasing':
        hint = '正在清除导航目标并等待停稳。请等待手柄接管提示。'
        if passage.get('entry_invalid'):
            hint = f'尚未确认整车在{name}的等候侧停稳。请保持停稳并核对定位与通行方向。'
        if (session.navigation.scope == 'live' and not _disarmed(feedback) and
                (passage['release_failed'] or time.monotonic()-passage['release_started_mono'] >= RELEASE_PROMPT_DELAY_S)):
            hint = '请在当前 RViz 点击“取消 / 退出使能”，保持停稳。'
    elif feedback.get('chassis_state') in ('checking_stationary', 'arming'):
        hint = '底盘正在使能，请保持停稳。'
    elif session.navigation.scope == 'live' and feedback.get('chassis_state') == 'armed':
        revision = passage['ready_arm_revision']
        if revision is not None and feedback.get('chassis_arm_revision') == revision + 1:
            hint = f'底盘已重新使能，正在确认整车在{name}对侧停稳。'
        else:
            hint = f'请先在 RViz 退出使能，等整车在{name}对侧停稳后再使能。'
    elif passage['ready_arm_revision'] is not None:
        hint = f'整车已到{name}对侧并停稳。在 RViz 点击“轮椅使能”继续原任务。'
    else:
        hint = f'请用原车手柄通过{name}，整车通过后在对侧附近停稳。'
    return dict(operator_instruction=hint, passage_target_id=passage['target_id'], passage_target_name=name)


def event(session, name):
    state = session.state
    passage = state['assisted_passage']
    if name == 'resume' and state['status'] == 'paused':
        state.update(status='waiting_passage', reason='assisted_passage_'+passage['phase'])
    elif name == 'pause' and state['status'] == 'waiting_passage':
        passage['ready_arm_revision'] = None
        state.update(status='paused', reason='assisted_passage_paused')
    else:
        raise ValueError('当前人工通行阶段不接受此操作')
    session._save('user_event', dict(name=name))


def _complete(session, passage, feedback):
    proof = dict(source='localized_passage_stop', scope=session.navigation.scope, stopped=True, physical_acceptance=False,
                 target_id=passage['target_id'], exit_side=passage['exit_side'], context=passage['context'],
                 entry_pose=passage['entry_pose'], pose=feedback['origin_pose'], stamp_s=feedback['stamp_s'],
                 stop_measurement_stamp_s=feedback['stop_measurement_stamp_s'],
                 resumed_arm_revision=feedback.get('chassis_arm_revision') if passage['ready_arm_revision'] is not None else None)
    evidence = f"定位显示整车已通过{passage['target_name']}并停稳"
    session.state.pop('assisted_passage')
    session.state.update(status='ready', reason=None)
    session._complete_stage(passage['goal_id'], proof, dict(whole_vehicle_clear=True, stopped=True),
                            dict(source=proof['source'], evidence=evidence))
    session.conversation.notice('assisted_passage_completed', goal_id=passage['goal_id'], evidence=evidence)
    session._close_after_decision(passage['goal_id'], evidence)
    session._save('assisted_passage_completed', proof)


def tick(session):
    state = session.state
    passage = state['assisted_passage']
    if state['status'] == 'paused' and passage['phase'] != 'releasing':
        return
    navigation, skill = session.navigation, session.skill
    record = skill.record
    try:
        feedback = navigation.tick()
    except (OSError, EOFError, ValueError):
        passage['ready_arm_revision'] = None
        return
    stopping = state['status'] == 'stopping'
    stopped = _stopped(session, passage, feedback)
    if not stopped and not (stopping and feedback.get('stopped') is True and not feedback.get('input_stale')):
        passage['ready_arm_revision'] = None
        return
    site = passage_sites(session.catalog)[passage['target_id']]
    geometry = getattr(navigation, 'geometry', None)
    if passage['phase'] == 'releasing':
        if stopped and passage['entry_pose'] is None:
            pose = feedback['origin_pose']
            area = passage_waiting_area(site, pose, passage['exit_side'])
            passage['entry_invalid'] = not passage_waiting_pose(site, area, pose, geometry, minimum_clearance_m=.20)
            if passage['entry_invalid'] and not stopping:
                return
            passage['entry_pose'] = copy.deepcopy(pose)
        if navigation.scope == 'live':
            if not (_disarmed(feedback) and feedback.get('goal_idle') is True):
                if (stopped and passage['release_stamp_s'] is None and record['status'] != 'stopping' and
                        feedback.get('chassis_state') == 'armed' and feedback.get('chassis_status_fresh') is True and
                        (session._confirmed_live_hold(feedback) or feedback.get('idle_stop_observation') is True)):
                    passage['release_stamp_s'] = feedback['stop_measurement_stamp_s']
                    if record['handle'] is not None:
                        record.update(status='stopping', reason='assisted_passage_release')
                    try:
                        navigation.release_passage_execution(record['handle'], feedback)
                    except (OSError, EOFError, ValueError) as error:
                        passage['release_failed'] = True
                        session._save('assisted_passage_release_unconfirmed', dict(error_type=type(error).__name__))
                    else:
                        session._save('assisted_passage_release_requested')
                return
            stamp = passage['release_stamp_s']
            if stamp is not None and feedback['stop_measurement_stamp_s'] <= stamp:
                return
        elif record['handle'] is not None or navigation.value['control'].get('manual_preview'):
            return
        navigation.clear_passage_target()
        skill._clear_blockage()
        record.update(status='idle', handle=None, goal_id=None, place_id=None, selected_pose=None, reason=None,
                      pending_completion=None, stage_type='navigation', follow_ready=False, search_deadline_s=None)
        if stopping:
            state.update(status=state['stop_target'])
            session._save('task_stop_confirmed')
            return
        passage.update(phase='waiting', ready_stamp_s=feedback['stop_measurement_stamp_s'])
        if state['status'] != 'paused':
            state['reason'] = 'assisted_passage_waiting'
        session._save('assisted_passage_ready_for_operator')
        return
    if (stopping or feedback['stop_measurement_stamp_s'] <= passage['ready_stamp_s'] or
            not passage_exit_reached(site, passage['entry_pose'], feedback['origin_pose'], geometry,
                                     exit_side=passage['exit_side'])):
        passage['ready_arm_revision'] = None
        return
    if navigation.scope == 'manual':
        _complete(session, passage, feedback)
    elif not feedback.get('goal_idle') or not feedback.get('chassis_status_fresh'):
        passage['ready_arm_revision'] = None
    elif _disarmed(feedback):
        has_next = any(goal['requirement']['goal_id'] != passage['goal_id'] and
                       goal['status'] not in ('completed', 'skipped') for goal in session.task_goals.goals)
        if has_next:
            passage['ready_arm_revision'] = feedback['chassis_arm_revision']
        else:
            _complete(session, passage, feedback)
    elif (feedback.get('idle_stop_observation') is True and feedback.get('chassis_state') == 'armed' and
          passage['ready_arm_revision'] is not None and
          feedback.get('chassis_arm_revision') == passage['ready_arm_revision'] + 1):
        _complete(session, passage, feedback)
