"""Single-trial launcher. Device imports require an explicit live backend and arming."""
import fcntl
import time
from types import SimpleNamespace
import uuid

from ..core.loop import AgentLoop
from ..workflows.common import emit,make_loop
from .batch import resolve,batch,reviewed_reuse
from .capture import Stream,AuditStore,Capture,TrialConsole,initial_observation
from .data import ROOT,digest,load,save,require,version
from .plans import snapshot,check,compatible_pose
from .session import TrialSession
from .offline import transmissions,plan_only,shared_plans


def histories(root):
    rows=[load(p) for p in (root/'runs').glob('*/run.json')]
    return {r['run_id']:r for r in sorted(rows,key=lambda r:r['started_wall_s'])}


def inspect(root,slot_id,backend,profile=None,plan_path=None):
    rev=version()
    slot,public,cat=resolve(root,slot_id,backend,profile,rev['agent'])
    return with_plan(root,slot,public,cat,backend,plan_path,rev)


def with_plan(root,slot,public,cat,backend,plan_path,rev):
    plan=None
    remaining=public['budget']
    if slot['plan_source']=='shared':
        if plan_path is None:
            if slot['task'].startswith('FG'):
                files=shared_plans(root/'planning'/slot['task'],public)
            else:
                files=[root/'runs'/rid/'plan.json' for rid,r in histories(root).items()
                       if r['slot_id']==slot['task']+'-full' and r['backend']==backend
                       and r['public'].get('start_revision')==public.get('start_revision')]
            files=[p for p in files if p.exists()]
            require(files,'请先运行 '+slot['task']+' 的完整策略以取得共同计划')
            plan_path=files[0]
        plan=load(plan_path)
        src=plan['source_run_or_planning_id']
        require(len(src)==32 and all(c in '0123456789abcdef' for c in src),'计划来源错误')
        if slot['task'].startswith('FG'):
            original=root/'planning'/slot['task']/src/'plan.json'
        else:
            original=root/'runs'/src/'plan.json'
            parent=load(original.parent/'run.json')
            require(parent['slot_id']==slot['task']+'-full' and parent['backend']==backend,
                    '共同计划来源场次不符')
            if plan['planner_rev']!=public['planner_rev']:
                require(parent['run_id']==src and reviewed_reuse(
                    root,parent,slot['slot_id'],rev['agent'],plan['plan_digest']),'历史计划尚未针对当前代码版本核对')
                public=dict(public,planner_rev=plan['planner_rev'])
                require(public==parent['public'],'历史计划的任务、地图、起点或运行配置已变化')
        require(load(original)==plan,'共同计划并非本批次原始快照')
        remaining=check(plan,public,cat,public['start'])
    else:
        require(plan_path is None,'此策略不能导入计划')
    return slot,public,cat,plan,remaining,rev


def start_navigation(backend,catalog,socket,confirm,*,record_only=False):
    if backend=='mock':
        from .fixtures import TestNavigation
        require(not socket and not confirm,'测试禁止真实设备选项')
        return TestNavigation()
    require(backend=='live' and confirm and socket,'实机需显式提供 --confirm-live 和 --runtime-socket')
    from ..adapters.runtime import LiveRuntimeClient
    from ..adapters.shadow import RuntimeLiveNavigation
    from ..core.recovery import can_restart
    nav=RuntimeLiveNavigation(catalog,LiveRuntimeClient(socket))
    state=nav.tick()
    if record_only:
        require(state.get('chassis_state') in ('armed','disarmed') and
                can_restart(state,catalog,chassis_state=state['chassis_state']),'请确认停稳、定位有效、无活动目标')
    else:
        require(can_restart(state,catalog),'需人工使能、确认停稳、定位有效、无活动目标')
    return nav


def scripted(profile,shared):
    from .fixtures import call,point
    # This fixed protocol probe intentionally does not solve any of the research tasks.
    steps=[]
    if profile in ('full','incremental') and not shared:
        steps.append(call('record_task',goals=[point()],**(dict(last_stage=True) if profile=='incremental' else {})))
    steps.extend([call('navigate',point_id='invalid_test_point'),call('navigate',point_id='elevator')])
    if profile in ('basic','model_only'):
        if profile=='model_only':
            steps.append(call('complete_subtask',evidence='模拟回执'))
        steps.append(call('finish_task',status='succeeded',evidence='模拟停稳'))
    else:
        steps.append(call('complete_subtask',evidence='模拟停稳'))
    return steps


def remember_start(root,task,nav,cat,*,reset=False):
    """Freeze one real departure observation for paired planning and offline C."""
    from ..tools.observations import ObservationSet
    from ..core.recovery import can_restart
    from ..adapters.shadow import mapped_origin
    cfg,_,_=batch(root)
    scene=cfg['scenarios'][task]
    if scene['start'] is not None and not reset:
        return scene['start']
    obs=initial_observation(nav)
    state=nav.tick()
    pose=mapped_origin(cat,obs.record)['origin_pose']
    chassis=state.get('chassis_state')
    require(chassis in (('armed','disarmed') if reset else ('armed',)) and
            can_restart(state,cat,chassis_state=chassis) and compatible_pose(pose,state['origin_pose'],cfg['limits']),
            '首帧与实时定位不一致，请确认定位并停稳')
    path=root/'starts'/task/(uuid.uuid4().hex+'.sqlite')
    db=ObservationSet(path,create=True)
    try:
        db.add(obs)
    finally:
        db.close()
    if reset:
        if scene['start'] is not None:
            previous={k:scene.get(k) for k in ('start','observation_db','observation_seq','start_revision')}
            scene.setdefault('previous_starts',[]).append(previous)
        scene['start_revision']=path.stem
    scene.update(start=pose,observation_db=str(path.relative_to(ROOT) if path.is_relative_to(ROOT) else path),
                 observation_seq=1)
    save(root/'batch.json',cfg,replace=True)
    return pose


def trial(root,slot_id,*,backend,profile=None,plan_path=None,api_config=None,socket=None,
          confirm=False,external=None,recording='rgb',fixture=None,obstruction=None,report=emit):
    test=backend=='mock'
    require(test or fixture is None and obstruction is None,'实机禁用回放动作')
    require(not test or not external,'测试禁用外部录包')
    require(recording in ('off','sensors','rgb') and (not external or recording=='rgb'),'录制选项冲突')
    root_runs=root/'runs'
    root_runs.mkdir(exist_ok=True)
    with (root_runs/'.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        rev=version()
        slot,public,cat=resolve(root,slot_id,backend,profile,rev['agent'])
        k=slot['task']
        dedicated=k.startswith('FG')
        nav=start_navigation(backend,cat,socket,confirm)
        arm=None
        if not test:
            arm=nav.snapshot().get('chassis_arm_revision')
            if not dedicated and slot['plan_source']=='shared':
                require(public['start'] is not None,'请先运行 '+k+' 的完整策略以取得共同计划')
            public['start']=remember_start(root,k,nav,cat)
            if dedicated and plan_path is None and not shared_plans(root/'planning'/k,public):
                require(compatible_pose(nav.snapshot()['origin_pose'],public['start'],public['tolerances']),
                        '请回到当前实验起点再生成共同计划')
                report(dict(event='planning_shared'))
                plan_path=plan_only(root,slot,public,cat,'hosted',api_config)
        slot,public,cat,plan,remaining,rev=with_plan(root,slot,public,cat,backend,plan_path,rev)
        if not test:
            from ..core.recovery import can_restart
            state=nav.tick()
            require(can_restart(state,cat) and state.get('chassis_arm_revision')==arm,'准备期间使能或定位已改变')
            if plan:
                check(plan,public,cat,state['origin_pose'])
        rid=uuid.uuid4().hex
        folder=root_runs/rid
        folder.mkdir()
        config=dict(run_id=rid,**slot,backend=backend,public=public,version=rev,
                    started_wall_s=time.time(),remaining=remaining,recording=recording,runtime_socket=str(socket) if socket else None,
                    arm_revision=arm,
                    plan_digest=plan['plan_digest'] if plan else None,plan_source_id=plan['source_run_or_planning_id'] if plan else None)
        save(folder/'run.json',config)
        cfg,_,_=batch(root)
        save(folder/'site.json',dict(annotations=cat.annotations(),field=cfg['scenarios'][slot['task']]['field'],
                                 criterion=digest(load(root/'review/criteria.json')[slot['task']])))
        report(dict(event='effective_config',run_id=rid,profile=slot['profile'],
                    backend=backend,budget=remaining,config_digest=digest(config),output=str(folder)))
        if obstruction:
            nav.obstruction=obstruction
        return execute(folder,config,nav,cat,plan,api_config,external,fixture,report)


def execute(folder,config,nav,cat,plan,api_config,external,fixture,report):
    mock=config['backend']=='mock'
    public=config['public']
    remaining=config['remaining']
    profile=config['profile']
    clock=(lambda:nav.t) if mock else time.perf_counter
    stream=Stream(folder/'timeline.jsonl',clock)
    store=AuditStore(folder/'session.sqlite',stream)
    actor=capture=None
    cleanup={}
    result=dict(run_id=config['run_id'],status='aborted',backend=config['backend'],profile=profile)
    def freeze(session,proposal,stages,specs):
        if profile!='full':
            return
        cost=dict(calls=transmissions(store),seconds=clock()-received)
        value=snapshot(config['run_id'],public,proposal,stages,specs,cost,start,session.state['clarifications'])
        save(folder/'plan.json',value)
        stream.put('execution_ready',plan_digest=value['plan_digest'])
    try:
        pending=SimpleNamespace(navigation=nav,store=store,state=dict(revision=1,status='preparing'))
        capture=Capture(folder,pending,report,external,config['recording'])
        stream.sample(nav)
        capture.start()
        state=nav.tick()
        if not mock:
            from ..core.recovery import can_restart
            require(can_restart(state,cat) and state.get('chassis_arm_revision')==config['arm_revision'],'录制准备期间控制权或定位已改变')
        start=state['origin_pose']
        if not compatible_pose(start,public['start'],public['tolerances']):
            report(dict(event='start_mismatch',reference=public['start'],actual=start))
        result['actual_start']=start
        if plan:
            check(plan,public,cat,start)
        require(not stream.failure,'采集日志不可写')
        stream.sample(nav)
        stream.put('capture_ready',state=capture.state,pose=start)
        received=clock()
        stream.put('instruction_received',instruction=public['instruction'])
        session=TrialSession(public['instruction'],cat,nav,store,profile=profile,authority=public['authority'],
                             freeze=freeze,clock=clock,max_gap=public['tolerances']['gap_s'])
        capture.session=session
        if mock:
            from .fixtures import fixture_work
            from ..workflows.drivers import SimulationDriver
            steps=scripted(profile,plan) if fixture is None else fixture
            actor=AgentLoop(session,fixture_work(store.path,steps),max_requests=remaining['calls'])
            driver=SimulationDriver(nav,max_s=remaining['seconds'],fast=True)
            console=None
        else:
            opts=SimpleNamespace(api_config=api_config,model=public['model'],cache_mode='implicit',
                planning_thinking_mode=public['efforts'][0],execution_thinking_mode=public['efforts'][1],
                monitor_thinking_mode=public['efforts'][2],max_requests=remaining['calls'])
            actor=make_loop(opts,session,store.path)
            actor.before_request=session.ready_for_request
            from ..workflows.live import live_status
            console=TrialConsole(stream)
            driver=None
        if plan:
            session.load_plan(plan)
            stream.put('execution_ready',plan_digest=plan['plan_digest'])
        elif profile=='basic':
            stream.put('execution_ready')
        last=-1.
        def sample(loop):
            nonlocal last
            stream.sample(nav)
            capture.update()
            if clock()-last>=.5:
                last=clock()
                if not mock:
                    report(live_status(actor))
                    return
                report(dict(event='trial_state',run_id=config['run_id'],clock_s=clock()-received,
                            requests=actor.requests,action=session.skill.record['status'],recording=capture.state,
                            goal=(session.current() or {}).get('requirement',{}).get('goal_id'),
                            status=session.state['status'],model_busy=actor.model.busy))
        timeout=remaining['seconds']-(0 if plan else clock()-received)
        require(timeout>0,'准备耗尽本场时间，不下发动作')
        actor.run(console=console,on_tick=sample,driver=driver,timeout_s=timeout,emit=report)
        stream.put('agent_terminal',status=session.state['status'],reason=actor.exit_reason)
        result.update(status=session.state['status'],exit_reason=actor.exit_reason,requests=actor.requests)
    finally:
        try:
            if actor is not None and not mock:
                from ..workflows.live import cleanup_goal
                cleanup=cleanup_goal(nav,session.skill)
            if actor:
                actor.close()
            stream.sample(nav)
            stream.put('device_exit',cleanup=cleanup,stopped=nav.snapshot().get('stopped'))
        finally:
            if capture:
                result['capture']=capture.close()
            try:
                result.update(cleanup=cleanup,actual_calls=transmissions(store))
                store.close()
            finally:
                result['stream']=stream.close()
                save(folder/'summary.json',result)
    return result
