"""Resume live task requirements, never transport handles or motion evidence."""
import copy
import math

from ..tools.navigation import NavigationSkill, spatial_context
from . import assisted_passage
from .route import visited_checkpoints
from .tasks import next_unfinished_goal


def can_restart(feedback, catalog, *, chassis_state='armed'):
    binding = feedback.get('map_binding') or {}
    pose = feedback.get('origin_pose')
    now = feedback.get('stamp_s')
    stamps = (feedback.get('stop_measurement_stamp_s'), feedback.get('origin_stamp_s'))
    return (feedback.get('goal_idle') is True and feedback.get('stopped') is True
            and feedback.get('chassis_state') == chassis_state and feedback.get('chassis_status_fresh') is True
            and not feedback.get('input_stale') and not feedback.get('environment_fault')
            and feedback.get('localization_status') == 'valid'
            and isinstance(pose, (list, tuple)) and len(pose) == 3
            and all(type(v) in (int, float) and math.isfinite(v) for v in (*pose, now, *stamps))
            and feedback.get('origin_frame_id') == catalog.value['frame_id']
            and binding.get('valid') is True and binding.get('map_id') == catalog.value.get('localization_map_id')
            and bool(binding.get('map_id')) and all(0 <= now - stamp <= .5 for stamp in stamps))


def checkpoint(session, stage, feedback):
    if not stage or stage['requirement']['kind'] != 'sequence' or not feedback.get('route_visits'):
        return
    handle = session.skill.record['handle']
    if not handle or feedback.get('handle') != handle or handle != (stage.get('selected') or {}).get('handle'):
        return
    checkpoints = stage['requirement']['checkpoints']
    visits = feedback['route_visits']
    if any(v.get('handle') != handle or v.get('index') != i for i, v in enumerate(visits)):
        return
    count = visited_checkpoints(stage.get('route_attempts', []), checkpoints, session.task_goals.checkpoint_met,
        context=spatial_context(feedback), handle=handle, current_visits=feedback['route_visits'],
        route_map_bindings=feedback.get('route_map_bindings'), start=stage.get('resume_checkpoint_count', 0))
    # The final checkpoint still needs fresh arrival and stop evidence.
    count = min(count, len(checkpoints)-1)
    if count > stage.get('verified_checkpoint_count', 0):
        stage['verified_checkpoint_count'] = count
        session._save('route_checkpoint_saved', dict(count=count, goal_id=stage['requirement']['goal_id']))


def reset_stage(session, reason):
    stage = next_unfinished_goal(session.task_goals.goals)
    feedback = session.navigation.snapshot()
    notice = dict(interruption_reason=reason, new_evidence_required=True)
    if session.navigation.scope == 'live' and can_restart(feedback, session.catalog):
        notice.update(stamp_s=feedback['stamp_s'], chassis_state='armed', stopped=True,
                      localization_status='valid', goal_idle=True,
                      guidance='中断原因是历史记录。恢复检查已通过，请根据当前观测重新决策，无需仅因上次中断再询问使能状态。')
    if session.direct and stage is None:
        session._reset_stage_context()
        session._enter_current_stage()
        session.conversation.notice('execution_resumed', **notice)
        return
    if stage is None:
        raise ValueError('没有待恢复的子任务')
    count = stage.get('verified_checkpoint_count', 0)
    fresh = session.task_goals._pending(stage['requirement'])
    for key in ('assisted_passage_for', 'elevator_departure_for', 'table_handoff'):
        if key in stage:
            fresh[key] = stage[key]
    stage.clear()
    stage.update(fresh)
    if count:
        stage.update(resume_checkpoint_count=count, verified_checkpoint_count=count)
    session._reset_stage_context()
    # Keep only the completed observation explicitly required by a remaining
    # follow stage in this same task. A resumed historical plan has no crops.
    sources = {g['requirement'].get('person_source_goal_id') for g in session.task_goals.goals
               if g['status'] == 'pending'}
    sources.intersection_update(g['requirement']['goal_id'] for g in session.task_goals.goals
                                if g['status'] == 'completed')
    session.saved_follow_references = {key: ref for key, ref in session.saved_follow_references.items()
                                       if ref.get('goal_id') in sources}
    session.seating_active = session.seating_pending = None
    if session.memory is not None:
        session.memory.invalidate(**spatial_context(session.navigation.snapshot()))
    session.conversation.notice('execution_resumed', goal_id=stage['requirement']['goal_id'],
                                verified_checkpoint_count=count, **notice)
    session._enter_current_stage()


def pause(session, reason, feedback, *, cancelling_action=False):
    s = session.state
    if (session.navigation.scope != 'live' or not (session.direct or next_unfinished_goal(session.task_goals.goals))
            or s.get('assisted_passage') or s.get('elevator_active') or s.get('waiting_floor_arm')
            or s['status'] in ('stopping','waiting_user','replacing','skipping')
            or s.get('pending_instruction') or s.get('pending_continue')):
        return False
    follow = feedback.get('follow_status') or {}
    stamp = follow.get('joystick_stamp_s')
    # T2 can retire its owner before the next Agent poll sees the joystick event.
    recorded_takeover = (feedback.get('chassis_reason') == 'operator_disarmed'
                         and session.skill.record['stage_type'] == 'follow'
                         and follow.get('handle') and follow['handle'] == session.skill.record['handle']
                         and follow.get('status') == 'failed'
                         and type(stamp) in (float,int) and 0 <= feedback['stamp_s'] - stamp <= .5)
    joystick = (s['status'] not in ('paused','needs_clarification')
                and reason == 'chassis_disarmed_or_status_unavailable'
                and (feedback.get('chassis_reason') == 'joystick_takeover' or recorded_takeover)
                and feedback.get('chassis_state') == 'disarmed' and feedback.get('chassis_status_fresh') is True)
    association = (reason == 'spatial_context_changed' and s['status'] not in ('paused','needs_clarification')
                   and session.skill.record['handle'] is not None
                   and feedback.get('handle') == session.skill.record['handle']
                   and feedback.get('status') not in ('preempted','interrupted','failed')
                   and feedback.get('chassis_state') == 'armed'
                   and feedback.get('chassis_status_fresh') is True
                   and (session.skill.context.get('map_binding') or {}).get('valid') is True
                   and not (feedback.get('map_binding') or {}).get('valid')
                   and _same_local(session, feedback))
    # Cancelling a direct movement retires that movement, not the user's instruction.
    cancelled_move = (session.direct and cancelling_action and s['status']=='waiting_navigation'
                      and reason=='chassis_disarmed_or_status_unavailable'
                      and feedback.get('chassis_reason')=='operator_disarmed'
                      and feedback.get('chassis_state')=='disarmed' and feedback.get('chassis_status_fresh') is True)
    s['recovery'] = dict(reason=reason, auto=joystick or association or cancelled_move, arm_revision=None,
                         interrupted_revision=feedback.get('chassis_arm_revision'),
                         serial_link_epoch=feedback.get('serial_link_epoch'),
                         context=copy.deepcopy(session.skill.context), stamp_s=feedback.get('stamp_s'))
    if reason == 'chassis_disarmed_or_status_unavailable' and (joystick or
            feedback.get('chassis_reason') == 'operator_disarmed'):
        passage = assisted_passage.interrupted_approach(session)
        if passage:
            s['recovery']['passage'] = passage
            assisted_passage.observe_crossing(session, passage, s['recovery']['context'], feedback)
    session.stop('paused', reason)
    return True


def _same_local(session, feedback):
    current = spatial_context(feedback)
    return (feedback.get('localization_status') == 'valid' and not feedback.get('input_stale')
            and not feedback.get('environment_fault') and feedback.get('source') == session.skill.initial.get('source')
            and all(current[k] == session.skill.context[k] for k in ('clock_domain','local_identity')))


def _check_rearm(session, recovery, feedback):
    """Require a deliberate re-arm after the original map and a new stop are visible."""
    from navigation.planning.inputs import same_association_lineage
    binding = feedback.get('map_binding') or {}
    previous = recovery['context']['map_binding']
    state = feedback.get('chassis_state')
    revision = feedback.get('chassis_arm_revision')
    interrupted = recovery['interrupted_revision']
    cancelled = feedback.get('operator_cancel_arm_revision')
    if (not _same_local(session, feedback) or type(revision) is not int
            or type(interrupted) is not int or revision < interrupted
            or (type(cancelled) is int and cancelled >= interrupted)
            or feedback.get('serial_link_epoch') != recovery['serial_link_epoch']
            or not previous or (not binding.get('valid') and recovery['reason'] != 'spatial_context_changed')
            or binding.get('map_id') not in (None, '', previous.get('map_id'))
            or (binding.get('valid') and binding != previous and not same_association_lineage(previous, binding))):
        recovery['auto'] = False
    elif state == 'disarmed' and feedback.get('chassis_reason') in ('operator_disarmed','joystick_takeover'):
        ready = (can_restart(feedback, session.catalog, chassis_state='disarmed')
                 and min(feedback['origin_stamp_s'],feedback['stop_measurement_stamp_s']) > recovery['stamp_s'])
        recovery['arm_revision'] = revision if ready else None
    elif (state == 'armed' and session.state['status'] == 'stopping'
          and revision == interrupted and recovery['arm_revision'] is None):
        return  # The cancellation has not reached the chassis yet.
    elif (state not in ('checking_stationary','arming','armed') or recovery['arm_revision'] is None
          or revision != recovery['arm_revision'] + 1 or not binding.get('valid')):
        recovery['auto'] = False


def poll(session, *, explicit=False):
    s = session.state
    recovery = s['recovery']
    try:
        feedback = session.navigation.tick()
    except (OSError, EOFError, ValueError):
        recovery['auto'] = False
        recovery['disconnected'] = True
        if explicit:
            raise ValueError('导航连接不可用，请重新连接后恢复') from None
        return
    recovery.pop('disconnected', None)
    if recovery.get('passage'):
        assisted_passage.observe_crossing(session, recovery['passage'], recovery['context'], feedback)
    if (feedback.get('environment_fault') or feedback.get('chassis_status_fresh') is not True or
            feedback.get('input_stale') or
            (not feedback.get('goal_idle') and (not feedback.get('handle') or
             feedback.get('handle') != session.skill.record['handle']))):
        recovery['auto'] = False
    elif recovery['auto']:
        _check_rearm(session, recovery, feedback)
    if s['status'] == 'stopping':
        # After takeover the runtime may have removed the owner before our
        # cancel arrived. An idle runtime and a new measured stop reconcile it.
        stamp = feedback.get('stop_measurement_stamp_s')
        if not (feedback.get('goal_idle') is True and feedback.get('stopped') is True
                and not feedback.get('input_stale') and type(stamp) in (float,int)
                and stamp > recovery['stamp_s'] and 0 <= feedback['stamp_s']-stamp <= .5):
            return
        session.skill.record.update(handle=None, status='cancelled', pending_completion=None)
        s.update(status='paused', stop_target=None)
        session._save('task_stop_confirmed')
    revision = feedback.get('chassis_arm_revision')
    if not explicit and not (recovery['auto'] and type(revision) is int and
                             type(recovery['arm_revision']) is int and revision > recovery['arm_revision']):
        return
    if not can_restart(feedback, session.catalog):
        if explicit:
            raise ValueError('恢复需要原地图定位有效、无活动目标、已停稳且已重新使能')
        return
    nav = session.navigation
    nav.handle = nav.request = None
    nav.cancel_requested = nav.follow_active = False
    previous = session.skill.record
    session.skill = NavigationSkill(nav, session.catalog, s['task_id'], session._save)
    session.skill.record.update(goal_revision=previous['goal_revision'], completed=previous['completed'])
    s.pop('recovery')
    s.update(status='ready', reason=None, stop_target=None, assistant_text=None)
    if recovery.get('enter_t3'):
        s.update(status='skipping',pending_skip_goal=recovery['enter_t3'])
        session._apply_skip()
    elif not assisted_passage.complete_interruption(session, recovery, feedback):
        reset_stage(session, recovery['reason'])
    session._save('task_resumed', dict(automatic=not explicit, reason=recovery['reason']))
