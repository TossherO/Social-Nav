"""Resume live task requirements, never transport handles or motion evidence."""
import copy
import math

from ..tools.navigation import NavigationSkill, spatial_context
from .route import visited_checkpoints
from .tasks import next_unfinished_goal


def can_restart(feedback, catalog):
    binding = feedback.get('map_binding') or {}
    pose = feedback.get('origin_pose')
    now = feedback.get('stamp_s')
    stamps = (feedback.get('stop_measurement_stamp_s'), feedback.get('origin_stamp_s'))
    return (feedback.get('goal_idle') is True and feedback.get('stopped') is True
            and feedback.get('chassis_state') == 'armed' and feedback.get('chassis_status_fresh') is True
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
    if stage is None:
        raise ValueError('没有待恢复的子任务')
    count = stage.get('verified_checkpoint_count', 0)
    fresh = session.task_goals._pending(stage['requirement'])
    for key in ('assisted_passage_for', 'elevator_departure_for'):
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
    session.conversation.notice('execution_resumed', reason=reason, goal_id=stage['requirement']['goal_id'],
                                verified_checkpoint_count=count, new_evidence_required=True)
    session._enter_current_stage()


def pause(session, reason, feedback):
    s = session.state
    if (session.navigation.scope != 'live' or not next_unfinished_goal(session.task_goals.goals)
            or s.get('assisted_passage') or s.get('elevator_active') or s.get('waiting_floor_arm')
            or s['status'] in ('stopping','waiting_user','replacing','skipping')
            or s.get('pending_instruction') or s.get('pending_continue')):
        return False
    joystick = (s['status'] not in ('paused','needs_clarification')
                and reason == 'chassis_disarmed_or_status_unavailable'
                and feedback.get('chassis_reason') == 'joystick_takeover'
                and feedback.get('chassis_state') == 'disarmed' and feedback.get('chassis_status_fresh') is True)
    s['recovery'] = dict(reason=reason, auto=joystick, arm_revision=feedback.get('chassis_arm_revision'),
                         context=copy.deepcopy(session.skill.context), stamp_s=feedback.get('stamp_s'))
    session.stop('paused', reason)
    return True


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
    if (feedback.get('environment_fault') or feedback.get('chassis_status_fresh') is not True or
            spatial_context(feedback) != recovery['context'] or feedback.get('input_stale') or
            (feedback.get('chassis_state') != 'armed' and feedback.get('chassis_reason') != 'joystick_takeover') or
            (not feedback.get('goal_idle') and (not feedback.get('handle') or
             feedback.get('handle') != session.skill.record['handle']))):
        recovery['auto'] = False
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
    reset_stage(session, recovery['reason'])
    session._save('task_resumed', dict(automatic=not explicit, reason=recovery['reason']))
