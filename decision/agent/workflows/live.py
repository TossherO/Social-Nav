"""Explicit live Agent: goal intents only; the operator separately arms the chassis."""
import json
from pathlib import Path
import queue
import time
from ..adapters.runtime import LiveRuntimeClient
from ..adapters.shadow import RuntimeLiveNavigation
from ..core.assisted_passage import operator_status
from ..core.session import AgentSession
from ..core.store import Store, shared_budget
from ..core.tasks import next_unfinished_goal
from ..tools.places import Catalog
from .common import emit, make_loop, model_options
from .interaction import Console


def cleanup_goal(navigation, skill, *, timeout_s=2.):
    result = dict(requested=False, stop_observed=False)
    # A held arrival already cleared the motion goal, but still owns the
    # arming revision. Explicitly cancel it on exit to disarm the chassis.
    held = (skill.record['status'] == 'held' or
            skill.record['status']=='failed' and getattr(navigation,'follow_active',False))
    if navigation.handle is not None and (not navigation.cancel_requested or held):
        try:
            navigation.cancel(navigation.handle)
            result['requested'] = True
            deadline = time.monotonic()+timeout_s
            while time.monotonic() < deadline:
                state = navigation.tick()
                if state.get('stop_observation'):
                    result['stop_observed'] = True
                    break
                time.sleep(.05)
        except (OSError, EOFError, ValueError) as error:
            result['error_type'] = type(error).__name__
    return result


def run(args):
    model_options(args)
    if args.duration <= 0:
        raise ValueError('Positive duration required')
    catalog = Catalog.load(args.catalog, condition=args.map_condition)
    catalogs = configs = None
    if getattr(args,'cross_floor',False):
        if catalog.value['floor_id']!='floor2':
            raise ValueError('该自主跨楼层流程从二楼开始，并需要启用模型')
        from .floor_handoff import observation_owner, source_execution_options
        from .manual import floor_catalogs_for_manual
        observation_owner(args.runtime_socket,execute=True)
        source_execution_options(args.runtime_socket)
        catalogs,configs=floor_catalogs_for_manual(catalog)
    navigation = RuntimeLiveNavigation(catalog, LiveRuntimeClient(args.runtime_socket))
    state = navigation.snapshot()
    deadline = time.monotonic()+3.
    while (state.get('origin_pose') is None and not state.get('input_stale') and
           state.get('localization_status') == 'valid' and time.monotonic() < deadline):
        time.sleep(.05)
        state = navigation.tick()
    if (state.get('input_stale') or state.get('localization_status') != 'valid' or
            state.get('origin_pose') is None or state.get('origin_frame_id') != catalog.value['frame_id']):
        raise ValueError('Current mapped localization and observation are required')
    if state.get('chassis_state') != 'armed' or not state.get('chassis_status_fresh'):
        raise ValueError('Operator must arm the chassis before starting Agent execution')
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    store = Store(output/'session.sqlite')
    actor = None
    equipment = None
    recorder = None
    try:
        gui = getattr(args, 'gui_commands', False)
        session = AgentSession(args.instruction,catalog,navigation,store,use_memory=not args.no_memory,
                               floor_catalogs=catalogs)
        if configs is not None:
            from ..core.reuse import catalog_assets
            from .floor_handoff import ElevatorRide
            store.event('task_asset_provenance',dict(floors=catalog_assets(catalogs)))
            equipment=ElevatorRide(configs,args.runtime_socket,output)
            session.elevator=equipment
        transient=queue.Queue(maxsize=32)

        def transient_sink(value):
            try:transient.put_nowait(value)
            except queue.Full:pass

        actor = make_loop(args,session,output/'session.sqlite',
                          transient_sink=transient_sink if gui and equipment else None)
        if getattr(args,'record_bag',False):
            from .task_bag import TaskBagRecorder
            recorder=TaskBagRecorder(output,session,emit,output_root=args.bag_output_root,
                                     include_rgb=not getattr(args,'bag_without_rgb',False))
            actor.before_request=recorder.before_request
            session.elevator_start_ready=lambda:recorder.before_request(actor)
        last_status = -float('inf')
        last_phase = None

        def report(current_actor):
            nonlocal last_status,last_phase,navigation
            if recorder is not None:recorder.update()
            if not (gui or equipment):return
            phase=equipment.transition.status if equipment and equipment.transition else None
            if phase!=last_phase:
                emit(dict(event='elevator_transient_clear'))
                last_phase=phase
            while True:
                try:value=transient.get_nowait()
                except queue.Empty:break
                if phase and value.get('phase')==phase:
                    emit(dict(event='elevator_transient',data={k:v for k,v in value.items() if k!='phase'}))
            if session.navigation is not navigation:
                navigation=session.navigation
                emit(dict(event='destination_localization_available',floor_id=session.catalog.value['floor_id'],
                          runtime_socket=equipment.socket_path))
            now = time.monotonic()
            if now - last_status < .5:
                return
            last_status = now
            feedback = navigation.snapshot()
            current = next_unfinished_goal(session.task_goals.goals)
            requirement = {} if current is None else current['requirement']
            record = session.skill.record
            if session.state.get('elevator_active'):
                emit(dict(event='live_status',task_id=session.state['task_id'],revision=session.state['revision'],
                    goal_id=requirement.get('goal_id'),goal_description=requirement.get('description'),
                    floor_id=requirement.get('floor_id'),call_id=None,status=session.state['status'],
                    reason=session.state.get('reason'),navigation_status='elevator',localization_status='unavailable',
                    input_stale=True,model_busy=current_actor.model.busy,**equipment.gui_status()))
                return
            route_count = feedback.get('route_count')
            visited = feedback.get('route_visited_count')
            if record['status'] == 'held':
                completed = next((item for item in reversed(record['completed'])
                    if item.get('handle') == record.get('handle') and item.get('goal_id') == requirement.get('goal_id')), {})
                if completed.get('route_visits'):
                    visited = route_count = len(completed['route_visits'])
            emit(dict(event='live_status', task_id=session.state['task_id'], revision=session.state['revision'],
                status=session.state['status'], reason=session.state.get('reason'),
                goal_id=requirement.get('goal_id'), goal_description=requirement.get('description'),
                assisted_passage_for=None if current is None else current.get('assisted_passage_for'),
                floor_id=session.catalog.value.get('floor_id'), call_id=(record.get('handle') or {}).get('call_id'),
                navigation_status=record['status'], blockage=record.get('blockage'), stage_type=record.get('stage_type'),
                model_busy=current_actor.model.busy, monitor=session.monitor.snapshot(),
                localization_status=feedback.get('localization_status'), input_stale=feedback.get('input_stale'),
                origin_pose=feedback.get('origin_pose'), source_stamp_s=feedback.get('origin_stamp_s'),
                stopped=feedback.get('stopped'), chassis_state=feedback.get('chassis_state'),
                planning_status=feedback.get('planning_status'), planning_reason=feedback.get('planning_reason'),
                route_count=route_count, route_visited_count=visited, **operator_status(session, feedback)))

        actor.run(console=Console(structured=gui) if args.interactive else None,
                  on_tick=report if gui or equipment or recorder else None, timeout_s=args.duration, emit=emit)
        cleanup = cleanup_goal(session.navigation, session.skill)
        store.event('live_goal_cleanup', cleanup)
        result = dict(scope='live_localization_based', task=session.state, exit_reason=actor.exit_reason,
                      decision_turns=actor.requests, physical_acceptance=False,
                      arrival_evidence='localization_estimate_not_independent_chassis_acceptance',cleanup=cleanup)
        budget = shared_budget()
        result['api_budget'] = budget.summary()
        budget.close()
        (output/'summary.json').write_text(json.dumps(result, ensure_ascii=False, indent=2)+'\n')
        emit(dict(scope=result['scope'], status=session.state['status'], exit_reason=actor.exit_reason,
                  physical_acceptance=False))
        return result
    finally:
        if recorder:
            recorder.close()
        if actor:
            actor.close()
        if equipment:
            equipment.close()
        store.close()
