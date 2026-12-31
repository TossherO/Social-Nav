"""Operator handoff while keeping the current mapped runtime alive."""
import copy
import math
import time

from ..tools.navigation import IntentRejected, spatial_context
from ..passage_site import passage_exit_reached, passage_sites, passage_waiting_area, passage_waiting_pose

RELEASE_PROMPT_DELAY_S = 3.


def start(session, stage, *, follow=None, entry_pose=None, approach_id=None, ending_follow=None, entry_stop_stamp=None):
    requirement = stage['requirement']
    crossing = requirement if follow is None else follow
    site = passage_sites(session.catalog)[crossing['target_id']]
    session.state['assisted_passage'] = dict(
        goal_id=requirement['goal_id'], target_id=site.target_id, target_name=site.name,
        exit_side=crossing.get('exit_side'), context=copy.deepcopy(session.skill.context),
        phase='releasing', release_started_mono=time.monotonic(), release_failed=False,
        release_stamp_s=entry_stop_stamp, stopped_entry=entry_stop_stamp is not None,
        ready_stamp_s=None, entry_pose=copy.deepcopy(entry_pose), ready_arm_revision=None)
    if follow is not None:
        session.state['assisted_passage']['follow'] = copy.deepcopy(follow)
    if stage.get('resume_after_passage'):
        session.state['assisted_passage']['resume_after_passage'] = True
    if approach_id is not None:
        session.state['assisted_passage']['approach_id'] = approach_id
    if ending_follow:
        session.state['assisted_passage']['ending_follow'] = ending_follow
    session.presented_completion = session._pending_model_review = None
    session.state.update(status='waiting_passage', reason='assisted_passage_releasing')
    session._save('assisted_passage_entered')


def _stopped(session, context, feedback):
    stamp = feedback.get('stop_measurement_stamp_s')
    return (feedback.get('stopped') is True and not feedback.get('input_stale') and
            not feedback.get('environment_fault') and feedback.get('localization_status') == 'valid' and
            feedback.get('origin_frame_id') == session.catalog.value['frame_id'] and
            feedback.get('origin_pose') is not None and (feedback.get('map_binding') or {}).get('valid') is True and
            spatial_context(feedback) == context and
            type(stamp) in (int, float) and math.isfinite(stamp))


def _disarmed(feedback):
    return (feedback.get('chassis_state') == 'disarmed' and feedback.get('chassis_status_fresh') is True and
            type(feedback.get('chassis_arm_revision')) is int)


def _recover_waiting_map(session, passage, feedback):
    """Refresh only the association generation of a released, idle manual crossing."""
    from navigation.planning.inputs import same_association_lineage

    previous = passage['context']
    current = spatial_context(feedback)
    if (session.skill.context != previous or current == previous or
            not _disarmed(feedback) or feedback.get('goal_idle') is not True or
            session.skill.record['handle'] is not None or session.skill.record['context_lost'] or
            current['local_identity'] != previous['local_identity'] or
            current['clock_domain'] != previous['clock_domain'] or
            not same_association_lineage(previous['map_binding'], current['map_binding']) or
            current['map_binding']['association_generation'] <= previous['map_binding']['association_generation'] or
            not _stopped(session, current, feedback)):
        return
    now = feedback['stamp_s']
    stamps = (feedback.get('origin_stamp_s'), feedback.get('association_measurement_stamp_s'),
              feedback['stop_measurement_stamp_s'])
    if any(type(t) not in (float, int) or not passage['ready_stamp_s'] < t <= now or now - t > .5 for t in stamps):
        return
    passage.setdefault('entry_context', previous)
    passage.update(context=current, ready_arm_revision=None)
    session.skill.context = current
    session.skill.record['association_epoch'] += 1
    session._clear_spatial_evidence()
    session.monitor.reset_runtime()
    if session.memory is not None:
        session.memory.invalidate(**current)
    session._save('assisted_passage_association_recovered')


def take_over_approach(session, stage, feedback, *, stopped_entry=False):
    """Release an entrance approach on joystick takeover or a fresh stop in the waiting area."""
    ending = None
    retired = False
    joystick = feedback.get('chassis_reason') == 'joystick_takeover'
    if stopped_entry:
        record = session.skill.record
        handle = record['handle']
        if (not handle or handle != feedback.get('handle') or handle != (stage.get('selected') or {}).get('handle')
                or record['status'] not in ('running','blocked') or not record['connected']
                or feedback.get('chassis_state') != 'armed' or not feedback.get('chassis_status_fresh')
                or not _stopped(session, session.skill.context, feedback)
                or not 0 <= feedback['stamp_s'] - feedback['stop_measurement_stamp_s'] <= .5):
            return False
    if stage['requirement'].get('follow_until_door'):
        record = session.skill.record
        handle = record['handle']
        selected = stage.get('selected') or {}
        follow = feedback.get('follow_status') or {}
        lost = follow.get('joystick_stamp_s')
        retired = (not stopped_entry and follow.get('status') == 'failed' and record['follow_ready'] and
                   follow.get('reason') == 'follow_owner_arming_or_agent_heartbeat_lost' and
                   type(lost) in (float,int) and 0 <= feedback['stamp_s'] - lost <= .5)
        joystick = joystick or retired
        if (not handle or handle != selected.get('handle') or follow.get('handle') != handle
                or record['stage_type'] != 'follow' or record['status'] != 'running'
                or selected.get('follow_reference_id') != (session.follow_reference or {}).get('reference_id')
                or not (follow.get('status') == 'running' and follow.get('target_identity') or retired)):
            return False
        ending = dict(goal_id=stage['requirement']['goal_id'],handle=handle,
                      reference_id=selected['follow_reference_id'])
        stages = session.task_goals.goals
        stage = stages[stages.index(stage)+1]
    stamp = feedback.get('origin_stamp_s')
    if (not stage.get('assisted_passage_for') or
            not (stopped_entry or _disarmed(feedback) and joystick) or
            session.state['status'] not in ('ready', 'waiting_navigation', 'waiting_monitor', 'waiting_observation') or
            session.skill.record['status'] not in ('running', 'held', 'blocked', 'idle') or
            session.skill.record['context_lost'] or session.skill.record['association_waiting'] or
            feedback.get('environment_fault') or spatial_context(feedback) != session.skill.context or
            type(stamp) not in (float, int) or not 0 <= feedback['stamp_s'] - stamp <= .5):
        return False
    area = session._passage_waiting_area(stage, feedback)
    site = passage_sites(session.catalog)[area['target_id']]
    pose = feedback.get('origin_pose')
    if not passage_waiting_pose(site, area, pose, getattr(session.navigation, 'geometry', None),
                                minimum_clearance_m=.50 if stopped_entry else .20, takeover=not stopped_entry):
        return False
    crossing = next(g for g in session.task_goals.goals if g['requirement']['goal_id'] == stage['assisted_passage_for'])
    if stopped_entry:
        try:
            session.navigation.release_passage_execution(handle, feedback)
        except (OSError, EOFError, ValueError):
            session.stop('needs_clarification','assisted_passage_release_unconfirmed')
            return True
        record.update(status='stopping', reason='assisted_passage_release')
    elif session.skill.record['handle'] is not None and not retired:
        session.skill.cancel(reason='assisted_passage_release')
    start(session, crossing, entry_pose=pose, approach_id=stage['requirement']['goal_id'], ending_follow=ending,
          entry_stop_stamp=feedback['stop_measurement_stamp_s'] if stopped_entry else None)
    return True


def reuse_waiting_stop(session, stage, feedback):
    """Only the generated approach can be satisfied by a measured stop on the entry side."""
    if (session.navigation.scope != 'live' or not stage.get('assisted_passage_for') or
            session.skill.record['context_lost'] or session.skill.record['association_waiting'] or
            not _stopped(session, session.skill.context, feedback) or
            not 0 <= feedback['stamp_s'] - feedback['stop_measurement_stamp_s'] <= .5):
        return False
    if not session._confirmed_live_hold(feedback):
        return False
    area = session._passage_waiting_area(stage, feedback)
    site = passage_sites(session.catalog)[area['target_id']]
    pose = feedback['origin_pose']
    if not passage_waiting_pose(site, area, pose, getattr(session.navigation, 'geometry', None)):
        return False
    proof = dict(source='localized_waiting_stop', pose=pose, stopped=True, scope='live',
                 stop_measurement_stamp_s=feedback['stop_measurement_stamp_s'], context=session.skill.context)
    session._complete_stage(stage['requirement']['goal_id'], proof, dict(stopped=True, entry_side=True),
                            dict(source=proof['source']))
    session.state['assisted_passage']['entry_pose'] = copy.deepcopy(pose)
    session._save('assisted_passage_waiting_stop_reused', proof)
    return True


def maybe_start_follow(session, stage, feedback, *, takeover=False):
    if session.navigation.scope != 'live' or stage is None or session.state['status'] not in (
            'ready', 'waiting_navigation', 'waiting_observation', 'waiting_monitor'):
        return False
    requirement = stage['requirement']
    crossing = requirement.get('follow_passage')
    if crossing is None or stage.get('follow_passage_proof') is not None:
        return False
    record = session.skill.record
    selected = stage.get('selected') or {}
    handle = record['handle']
    follow = feedback.get('follow_status') or {}
    report = follow.get('passage') or {}
    if (handle is None or record['status'] not in ('running', 'blocked') or record['context_lost'] or
            handle != follow.get('handle') or handle != selected.get('handle') or
            handle.get('goal_id') != requirement['goal_id'] or handle.get('task_id') != session.state['task_id'] or
            handle.get('plan_revision') != session.state['revision'] or
            handle.get('task_goal_binding') != stage['binding'] or
            report.get('target_id') != crossing['target_id'] or not report.get('reference_id') or
            report['reference_id'] != selected.get('follow_reference_id') or
            report['reference_id'] != (session.follow_reference or {}).get('reference_id')):
        return False
    site = passage_sites(session.catalog).get(report['target_id'])
    exit_side = report.get('exit_side')
    stamp, now = report.get('stamp_s'), feedback.get('stamp_s')
    if (site is None or type(stamp) not in (int, float) or type(now) not in (int, float)
            or not 0 <= now-stamp <= .5):
        return False
    pose = feedback['origin_pose']
    if takeover:
        entry = feedback.get('joystick_passage_entry')
        if (not _disarmed(feedback) or feedback.get('input_stale') or feedback.get('environment_fault')
                or feedback.get('localization_status') != 'valid' or spatial_context(feedback) != session.skill.context
                or feedback.get('origin_frame_id') != session.catalog.value['frame_id']
                or not (feedback.get('map_binding') or {}).get('valid')):
            return False
        if entry and feedback.get('follow_passage_observer') == handle['call_id']:
            pose, exit_side = entry['pose'], entry['exit_side']
        elif (feedback.get('chassis_reason')!='joystick_takeover' or follow.get('status')!='running'
              or report.get('phase') not in ('approach','stopping','ready')):
            return False
    elif (report.get('phase') != 'ready' or exit_side not in site.exit_sides or
          not _stopped(session, session.skill.context, feedback) or
          feedback.get('chassis_state') != 'armed' or feedback.get('chassis_status_fresh') is not True):
        return False
    area = passage_waiting_area(site, pose, exit_side)
    if not passage_waiting_pose(site, area, pose, getattr(session.navigation, 'geometry', None), minimum_clearance_m=.20):
        return False
    exit_side = next(side for side in site.exit_sides if side != area['current_side'])
    if crossing.get('exit_side') not in (None,exit_side):
        return False
    if takeover:
        try:
            session.navigation.take_over_follow_passage(handle)
        except (OSError, EOFError, ValueError):
            return False
    start(session, stage, entry_pose=pose, follow=dict(target_id=site.target_id, exit_side=exit_side,
                                                       reference_id=report['reference_id'], handle=handle))
    if takeover:
        session.state['assisted_passage'].update(joystick=True,release_stamp_s=now)
        record.update(status='waiting_passage', reason='assisted_passage_release')
        session._save('assisted_follow_joystick_takeover')
    return True


def _follow_report_matches(passage, feedback, phase):
    expected = passage['follow']
    follow = feedback.get('follow_status') or {}
    report = follow.get('passage') or {}
    return (follow.get('handle') == expected['handle'] and report.get('phase') == phase and
            all(report.get(key) == expected[key] for key in ('target_id', 'exit_side', 'reference_id')))


def _follow_observing(passage, feedback):
    return (feedback.get('follow_passage_observer') == passage['follow']['handle']['call_id'] and
            (feedback.get('follow_status') or {}).get('status') == 'observing_passage' and
            _follow_report_matches(passage, feedback, 'observing'))


def operator_status(session, feedback):
    passage = session.state.get('assisted_passage')
    status = session.state['status']
    if not passage or status not in ('waiting_passage', 'paused', 'stopping'):
        return {}
    name = passage['target_name']
    if status == 'paused':
        hint = f'{name}人工通行已暂停。'
    elif status == 'stopping':
        if passage.get('interrupted') or passage.get('resume_failed'):
            hint = '原跟随任务已中断。请保持停稳。'
        else:
            hint = f'正在结束{name}人工通行。'
    elif feedback.get('chassis_reason') == 'chassis_serial_reconnecting' or passage.get('reconnecting'):
        hint = '底盘串口正在重连。请保持停稳，连接恢复后再核对通行状态。'
    elif (passage['phase'] == 'waiting' and session.navigation.scope == 'live' and
          not passage.get('follow') and spatial_context(feedback) != passage['context']):
        hint = '地图关联已变化。请保持停稳并退出使能，等待原地图恢复。若已更换地图或重启定位，请取消并重新发起任务。'
    elif passage['phase'] == 'releasing':
        hint = '正在清除导航目标并等待停稳。请等待手柄接管提示。'
        if passage.get('approach_id') or passage.get('joystick'):
            hint = '已手柄接管，正在核对原导航目标已撤销。'
        if passage.get('entry_invalid'):
            hint = f'尚未确认整车在{name}的等候侧停稳。请保持停稳并核对定位与通行方向。'
        if (session.navigation.scope == 'live' and not _disarmed(feedback) and
                (passage['release_failed'] or time.monotonic()-passage['release_started_mono'] >= RELEASE_PROMPT_DELAY_S)):
            hint = '请在当前 RViz 点击“取消 / 退出使能”，保持停稳。'
            if passage.get('follow'):
                hint += '此操作会中断本次自动续跟。'
    elif feedback.get('chassis_state') in ('checking_stationary', 'arming'):
        hint = '底盘正在使能，请保持停稳。'
    elif passage.get('same_side') and passage['ready_arm_revision'] is not None:
        hint = f'仍在{name}入口侧。可手动通过后停稳，或在此重新使能以恢复入口导航。'
    elif session.navigation.scope == 'live' and feedback.get('chassis_state') == 'armed':
        revision = passage['ready_arm_revision']
        if revision is not None and feedback.get('chassis_arm_revision') == revision + 1:
            hint = f'底盘已重新使能，正在确认整车在{name}对侧停稳。'
        else:
            hint = f'请先在 RViz 退出使能，等整车在{name}对侧停稳后再使能。'
            if passage.get('follow'):
                hint = f'重新使能时尚未确认整车在{name}对侧停稳。请在 RViz 退出使能，原跟随任务将中断。'
    elif passage['ready_arm_revision'] is not None:
        continuation = '自动继续跟随同一人' if passage.get('follow') else '继续原任务'
        hint = f'整车已到{name}对侧并停稳。在 RViz 点击“轮椅使能”{continuation}。'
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


def interrupted_approach(session):
    """Match only the current approach and its immediately adjacent crossing."""
    goals = session.task_goals.goals
    i = next((i for i, g in enumerate(goals) if g['status'] not in ('completed', 'skipped')), len(goals))
    if i >= len(goals):
        return
    stage = goals[i]
    req = stage['requirement']
    result = dict(binding=stage['binding'])
    if not stage.get('assisted_passage_for'):
        i += 1
        if req.get('wait_after'):
            return
        if req.get('follow_until_door'):
            selected = stage.get('selected') or {}
            ref = selected.get('follow_reference_id')
            handle = selected.get('handle')
            if (not ref or ref != (session.follow_reference or {}).get('reference_id')
                    or not handle or handle != session.skill.record['handle']):
                return
            result['ending_follow'] = dict(goal_id=req['goal_id'], handle=handle, reference_id=ref)
        else:
            # Only an unconstrained region visit can be proved while driving through.
            fields = {'kind', 'floor_id', 'description', 'goal_id', 'target_id'}
            if req['kind'] == 'region' and set(req) <= fields:
                region = req['target_id']
            elif (req['kind'] == 'sequence' and set(req) <= fields | {'checkpoints'}
                  and stage.get('verified_checkpoint_count', 0) == len(req['checkpoints']) - 1):
                region = req['checkpoints'][-1]
            else:
                return
            if not isinstance(region, str) or region not in session.catalog.regions:
                return
            result.update(route_id=req['goal_id'], region=region)
    if i + 1 >= len(goals):
        return
    approach, crossing = goals[i:i+2]
    target = crossing['requirement']
    site = passage_sites(session.catalog).get(target.get('target_id'))
    if (not site or target.get('stage_type') != 'assisted_passage'
            or approach.get('assisted_passage_for') != target['goal_id']
            or any(g['status'] != 'pending' or g['requirement'].get('floor_id', 'floor1') != 'floor1'
                   for g in (stage, approach, crossing))):
        return
    return dict(result, goal_id=target['goal_id'], approach_id=approach['requirement']['goal_id'],
                target_id=site.target_id, target_name=site.name, exit_side=target.get('exit_side'))


def observe_crossing(session, p, context, feedback):
    """Keep bounded evidence while the operator drives, including across serial outages."""
    pose, stamp = feedback.get('origin_pose'), feedback.get('origin_stamp_s')
    if (spatial_context(feedback) != context or feedback.get('localization_status') != 'valid'
            or not (feedback.get('map_binding') or {}).get('valid')
            or feedback.get('origin_frame_id') != session.catalog.value['frame_id']
            or feedback.get('input_stale') or feedback.get('environment_fault')
            or not isinstance(pose,(list,tuple)) or len(pose) != 3
            or not all(type(v) in (float,int) and math.isfinite(v) for v in pose)
            or type(stamp) not in (int,float) or not 0 <= feedback['stamp_s'] - stamp <= .5):
        p.pop('previous', None)
        p.pop('crossed_s', None)
        return
    site = passage_sites(session.catalog)[p['target_id']]
    along, normal = site.coordinates(pose)
    if 'entry_pose' not in p:
        area = passage_waiting_area(site, pose, p['exit_side'])
        if (not _disarmed(feedback) or not passage_waiting_pose(site, area, pose,
                getattr(session.navigation,'geometry',None), minimum_clearance_m=.20, takeover=True)
                or ('region' in p and not session.task_goals.checkpoint_met(p['region'], pose[:2]))):
            return
        p.update(entry_pose=list(pose), entry_stamp_s=stamp)
    entry_side = site.side(site.coordinates(p['entry_pose'])[1])
    previous = p.get('previous')
    if previous and stamp <= previous[0]:
        return
    p['previous'] = (stamp, along, normal)
    if site.side(normal) == entry_side:
        p.pop('crossed_s', None)
    elif previous and site.side(previous[2]) == entry_side and normal != previous[2]:
        # Intersect adjacent measured positions with the finite passage segment.
        _, x, y = previous
        if (stamp - previous[0] <= .5 and math.hypot(along-x, normal-y) <= .8
                and abs(x - y*(along-x)/(normal-y)) <= math.dist(*site.segment)/2):
            p['crossed_s'] = stamp


def complete_interruption(session, recovery, feedback):
    p = recovery.get('passage')
    if not p or 'crossed_s' not in p:
        return False
    site = passage_sites(session.catalog)[p['target_id']]
    if (session.skill.context != recovery['context'] or spatial_context(feedback) != session.skill.context
            or feedback['stop_measurement_stamp_s'] <= p['crossed_s']
            or feedback['origin_stamp_s'] < p['crossed_s']
            or not passage_exit_reached(site, p['entry_pose'], feedback['origin_pose'],
                                        session.navigation.geometry, exit_side=p['exit_side'], crossed_segment=True)):
        return False
    first = p.get('route_id') or p.get('ending_follow', {}).get('goal_id') or p['approach_id']
    if session.task_goals.current(first)['binding'] != p['binding']:
        return False
    p.update(context=session.skill.context, ready_arm_revision=feedback['chassis_arm_revision'])
    _complete(session, p, feedback)
    return True


def _complete(session, passage, feedback):
    proof = dict(source='localized_passage_stop', scope=session.navigation.scope, stopped=True, physical_acceptance=False,
                 target_id=passage['target_id'], exit_side=passage['exit_side'], context=passage['context'],
                 entry_pose=passage['entry_pose'], pose=feedback['origin_pose'], stamp_s=feedback['stamp_s'],
                 stop_measurement_stamp_s=feedback['stop_measurement_stamp_s'],
                 resumed_arm_revision=feedback.get('chassis_arm_revision') if passage['ready_arm_revision'] is not None else None)
    if 'entry_context' in passage:
        proof['entry_context'] = passage['entry_context']
    if 'crossed_s' in passage:
        proof['crossed_s'] = passage['crossed_s']
    if 'entry_stamp_s' in passage:
        proof['entry_stamp_s'] = passage['entry_stamp_s']
    if 'route_id' in passage:
        session.task_goals.complete(passage['route_id'], dict(proof, source='manual_route_handoff'),
                                    dict(final_region_visited=True), dict(evidence='人工接管后经过目标区域进入通行段'))
    evidence = f"定位显示整车已通过{passage['target_name']}并停稳"
    ending = passage.get('ending_follow')
    if ending:
        session.task_goals.complete(ending['goal_id'], dict(proof, source='manual_follow_handoff', **ending),
                                    dict(operator_took_over=True), dict(evidence='跟随至北门后由手柄接管通过'))
        session.follow_reference = session.follow_loss = None
    if passage.get('approach_id'):
        entry = '入口等候范围内已停稳并完成交接' if passage.get('stopped_entry') else '人工衔接完成，未核定入口停车'
        session.task_goals.complete(passage['approach_id'], dict(proof, source='manual_approach_handoff'),
                                    dict(whole_vehicle_clear=True), dict(evidence=entry))
        session.monitor.reset_runtime()
    session.state.pop('assisted_passage', None)
    session.state.update(status='ready', reason=None)
    session._complete_stage(passage['goal_id'], proof, dict(whole_vehicle_clear=True, stopped=True),
                            dict(source=proof['source'], evidence=evidence))
    session.conversation.notice('assisted_passage_completed', goal_id=passage['goal_id'], evidence=evidence)
    session._close_after_decision(passage['goal_id'], evidence)
    session._save('assisted_passage_completed', proof)


def _resume_follow(session, passage, feedback):
    expected = passage['follow']
    stage = session.task_goals.current(passage['goal_id'])
    old = expected['handle']
    selected = stage['selected']
    if (old != session.skill.record['handle'] or old != selected['handle'] or
            expected['reference_id'] != selected['follow_reference_id'] or
            expected['reference_id'] != (session.follow_reference or {}).get('reference_id') or
            old['task_id'] != session.state['task_id'] or old['plan_revision'] != session.state['revision'] or
            old['task_goal_binding'] != stage['binding']):
        return
    stamp = feedback['stop_measurement_stamp_s']
    if stamp <= passage.get('resume_attempt_stamp_s', passage['ready_arm_stop_stamp_s']):
        return
    passage['resume_attempt_stamp_s'] = stamp
    result = session.skill.start_follow(passage['goal_id'], None, session.state['revision'], stage['requirement'],
                                        resume_from=old)
    if result['status'] == 'refused':
        if result.get('reason') == 'follow_passage_resume_observation_pending':
            return
        passage['resume_failed'] = True
        session.state.update(status='stopping', stop_target='needs_clarification',
                             reason='assisted_follow_passage_resume_refused')
        session._save('assisted_follow_passage_resume_refused', result)
        return
    if result['status'] == 'uncertain':
        passage['resume_failed'] = True
        session.state.update(status='stopping', stop_target='needs_clarification',
                             reason='assisted_follow_passage_resume_unconfirmed')
        session._save('assisted_follow_passage_resume_unconfirmed', result)
        return
    selected['handle'] = copy.deepcopy(result['handle'])
    proof = dict(source='localized_passage_stop', target_id=passage['target_id'], exit_side=passage['exit_side'],
                 old_handle=old, handle=result['handle'], reference_id=expected['reference_id'],
                 entry_pose=passage['entry_pose'], pose=feedback['origin_pose'], context=passage['context'],
                 stop_measurement_stamp_s=stamp, resumed_arm_revision=feedback['chassis_arm_revision'])
    stage['follow_passage_proof'] = copy.deepcopy(proof)
    session.state.pop('assisted_passage')
    session.state.update(status='waiting_navigation', reason='assisted_follow_passage_resuming')
    session.observation = session.spatial_view = None
    session._clear_candidates()
    session.monitor.reset_runtime()
    session.conversation.notice('assisted_follow_passage_completed', goal_id=passage['goal_id'],
                                evidence='定位显示整车已通过路口1护线槽并停稳，已恢复同一人物的跟随请求。')
    session._save('assisted_follow_passage_completed', proof)


def _release_follow(session, passage, feedback, site, geometry):
    stamp = feedback['stop_measurement_stamp_s']
    if (passage['release_stamp_s'] is not None or
            stamp <= passage.get('takeover_attempt_stamp_s', -math.inf) or
            not _follow_report_matches(passage, feedback, 'ready')):
        return
    pose = feedback['origin_pose']
    area = passage_waiting_area(site, pose, passage['exit_side'])
    if not passage_waiting_pose(site, area, pose, geometry, minimum_clearance_m=.20):
        return
    passage['takeover_attempt_stamp_s'] = stamp
    try:
        session.navigation.take_over_follow_passage(passage['follow']['handle'])
    except IntentRejected as error:
        if str(error) == 'follow_passage_takeover_observation_pending':
            return
        passage['interrupted'] = True
        session.state.update(status='stopping', stop_target='needs_clarification',
                             reason='assisted_follow_passage_release_refused')
        session._save('assisted_follow_passage_release_refused', dict(reason=str(error)))
    except (OSError, EOFError, ValueError) as error:
        passage.update(release_stamp_s=stamp, release_failed=True)
        session._save('assisted_passage_release_unconfirmed', dict(error_type=type(error).__name__))
    else:
        passage.update(release_stamp_s=stamp, entry_pose=copy.deepcopy(pose))
        session.skill.record.update(status='waiting_passage', reason='assisted_passage_release')
        session._save('assisted_passage_release_requested')


def tick(session):
    state = session.state
    passage = state['assisted_passage']
    paused_waiting = state['status'] == 'paused' and passage['phase'] != 'releasing'
    if paused_waiting and not passage.get('follow'):
        return
    navigation, skill = session.navigation, session.skill
    record = skill.record
    try:
        feedback = navigation.tick()
    except (OSError, EOFError, ValueError):
        passage['ready_arm_revision'] = None
        return
    stopping = state['status'] == 'stopping'
    following = passage.get('follow')
    if navigation.scope == 'live' and not following and not stopping:
        if (feedback.get('chassis_reason') == 'chassis_serial_reconnecting' or
                feedback.get('chassis_state') == 'unavailable'):
            passage.update(reconnecting=True, ready_arm_revision=None)
            return
        if passage.get('reconnecting'):
            if not feedback.get('chassis_status_fresh'):
                return
            passage.pop('reconnecting')
        if passage['phase'] == 'waiting':
            _recover_waiting_map(session, passage, feedback)
    stopped = _stopped(session, passage['context'], feedback)
    if following and not stopping and not feedback.get('input_stale'):
        follow = feedback.get('follow_status') or {}
        if (passage['phase']=='releasing' and not passage.get('joystick') and
                feedback.get('joystick_passage_entry') and _follow_observing(passage, feedback)):
            # The runtime may have transferred ownership just as the Agent
            # entered the normal stopped handoff.
            passage['joystick'] = True
            navigation.cancel_requested = True
        ended = follow.get('handle') == following['handle'] and follow.get('status') in ('failed', 'preempted')
        observing_lost = (passage['phase'] == 'waiting' and 'follow_passage_observer' in feedback and
                          feedback['follow_passage_observer'] != following['handle']['call_id'])
        if ended or observing_lost:
            passage['interrupted'] = True
            state.update(status='stopping', stop_target='needs_clarification', reason='assisted_follow_passage_interrupted')
            session._save('assisted_follow_passage_interrupted', dict(reason=follow.get('reason'), handle=following['handle']))
            stopping = True
    if paused_waiting and not stopping:
        return
    if following and stopping:
        released = (feedback.get('goal_idle') is True and not feedback.get('input_stale') and
                    'follow_passage_observer' in feedback and feedback['follow_passage_observer'] is None and
                    not _follow_observing(passage, feedback))
        if not released and not passage.get('cancel_requested'):
            passage['cancel_requested'] = True
            try:
                navigation.cancel_follow_passage(following['handle'])
            except (OSError, EOFError, ValueError) as error:
                session._save('assisted_follow_passage_cancel_unconfirmed', dict(error_type=type(error).__name__))
            return
        if released and feedback.get('stopped') is True:
            navigation.clear_passage_target()
            record.update(status='idle', handle=None, pending_completion=None)
            state.pop('assisted_passage')
            state.update(status=state['stop_target'])
            session._save('task_stop_confirmed')
        return
    if not following and passage.get('entry_pose') is not None and passage['phase'] == 'waiting':
        observe_crossing(session, passage, passage['context'], feedback)
    early = passage.get('approach_id')
    moving_entry = (early and not passage.get('stopped_entry')) or passage.get('joystick')
    released_moving = (moving_entry and passage['phase']=='releasing' and not stopping and
                       _disarmed(feedback) and feedback.get('goal_idle') is True)
    if not stopped and not released_moving and not (stopping and feedback.get('stopped') is True and not feedback.get('input_stale')):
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
            released = (_disarmed(feedback) and feedback.get('goal_idle') is True and
                        (not following or _follow_observing(passage, feedback)))
            if not released:
                if following:
                    if (stopped and feedback.get('chassis_state') == 'armed' and
                            feedback.get('chassis_status_fresh') is True):
                        _release_follow(session, passage, feedback, site, geometry)
                    return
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
            if stamp is not None and not released_moving and feedback['stop_measurement_stamp_s'] <= stamp:
                return
        elif record['handle'] is not None or navigation.value['control'].get('manual_preview'):
            return
        if not following:
            navigation.clear_passage_target()
            skill._clear_blockage()
            record.update(status='idle', handle=None, goal_id=None, place_id=None, selected_pose=None, reason=None,
                          pending_completion=None, stage_type='navigation', follow_ready=False, search_deadline_s=None)
        else:
            record.update(status='waiting_passage', reason='assisted_passage_waiting')
        if stopping:
            state.update(status=state['stop_target'])
            session._save('task_stop_confirmed')
            return
        passage.update(phase='waiting', ready_stamp_s=feedback['stamp_s'] if moving_entry else feedback['stop_measurement_stamp_s'])
        if state['status'] != 'paused':
            state['reason'] = 'assisted_passage_waiting'
        session._save('assisted_passage_ready_for_operator')
        return
    same_side = False
    if early:
        stamps = (feedback.get('origin_stamp_s'), feedback.get('stop_measurement_stamp_s'))
        if not all(type(t) in (int,float) and t > passage['ready_stamp_s'] and
                   0 <= feedback['stamp_s']-t <= .5 for t in stamps):
            passage['ready_arm_revision'] = None
            return
        area = passage_waiting_area(site, passage['entry_pose'], passage['exit_side'])
        same_side = passage_waiting_pose(site, area, feedback['origin_pose'], geometry,
                                         minimum_clearance_m=.20, takeover=bool(moving_entry))
        if same_side != passage.get('same_side', False):
            passage.update(same_side=same_side, ready_arm_revision=None)
    if (stopping or feedback['stop_measurement_stamp_s'] <= passage['ready_stamp_s'] or
            following and not _follow_observing(passage, feedback) or
            (not same_side and not passage_exit_reached(site, passage['entry_pose'], feedback['origin_pose'],
                                                       geometry, exit_side=passage['exit_side'],
                                                       crossed_segment='crossed_s' in passage))):
        passage['ready_arm_revision'] = None
        return
    if navigation.scope == 'manual':
        _complete(session, passage, feedback)
    elif not feedback.get('goal_idle') or not feedback.get('chassis_status_fresh'):
        passage['ready_arm_revision'] = None
    elif _disarmed(feedback):
        if following:
            runtime_stop = ((feedback.get('follow_status') or {}).get('passage') or {}).get('exit_stop_stamp_s')
            if (type(runtime_stop) not in (int, float) or
                    not passage['ready_stamp_s'] < runtime_stop <= feedback['stop_measurement_stamp_s']):
                passage['ready_arm_revision'] = None
                return
        ending_id = (passage.get('ending_follow') or {}).get('goal_id')
        has_next = any(goal['requirement']['goal_id'] not in (passage['goal_id'], early, ending_id) and
                       goal['status'] not in ('completed', 'skipped') for goal in session.task_goals.goals)
        if following or has_next or same_side or passage.get('resume_after_passage'):
            passage['ready_arm_revision'] = feedback['chassis_arm_revision']
            passage['ready_arm_stop_stamp_s'] = feedback['stop_measurement_stamp_s']
        else:
            _complete(session, passage, feedback)
    elif (feedback.get('idle_stop_observation') is True and feedback.get('chassis_state') == 'armed' and
          passage['ready_arm_revision'] is not None and
          feedback.get('chassis_arm_revision') == passage['ready_arm_revision'] + 1):
        if early and feedback['stop_measurement_stamp_s'] <= passage['ready_arm_stop_stamp_s']:
            return
        if same_side:
            from .recovery import reset_stage
            state.pop('assisted_passage')
            state.update(status='ready', reason=None)
            reset_stage(session, 'resumed_on_entry_side')
            session._save('assisted_passage_approach_resumed')
        elif following:
            if not passage.get('resume_failed'):
                _resume_follow(session, passage, feedback)
        else:
            _complete(session, passage, feedback)
