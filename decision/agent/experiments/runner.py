"""Single-trial launcher. Device imports require an explicit live backend and arming."""
import copy
import fcntl
import time
from types import SimpleNamespace
import uuid

from ..core.loop import AgentLoop
from ..workflows.common import emit,make_loop
from .batch import resolve,batch
from .capture import Stream,AuditStore,Capture,TrialConsole
from .data import digest,load,save,require,version
from .plans import snapshot,check,compatible_pose
from .session import TrialSession
from .offline import transmissions


def histories(root):
    return {p.parent.name:load(p) for p in sorted((root/'runs').glob('*/run.json'))}


def inspect(root,slot_id,purpose,backend,profile=None,plan_path=None,*,implicit=True):
    rev=version()
    slot,public,cat=resolve(root,slot_id,purpose,backend,profile,rev['agent'])
    if purpose=='formal':
        require(not any(r['purpose']=='formal' and r['slot_id']==slot_id for r in histories(root).values()),
                '已尝试正式运行，请核对原记录，必要时按补采流程处理')
    plan=None
    remaining=public['budget']
    if slot['plan_source']=='shared':
        if plan_path is None and implicit:
            if slot['task'].startswith('FG'):
                files=sorted((root/'planning'/slot['task']).glob('*/plan.json'))
            else:
                files=[root/'runs'/rid/'plan.json' for rid,r in histories(root).items()
                       if r['slot_id']==slot['task']+'-full' and r['purpose']==purpose]
            files=[p for p in files if p.exists()]
            require(len(files)==1,'未找到唯一共同计划，请指定 --plan')
            plan_path=files[0]
        require(plan_path is not None,'需要共同计划')
        plan=load(plan_path)
        remaining=check(plan,public,cat,public['start'])
        src=plan['source_run_or_planning_id']
        require(len(src)==32 and all(c in '0123456789abcdef' for c in src),'计划来源错误')
        if slot['task'].startswith('FG'):
            original=root/'planning'/slot['task']/src/'plan.json'
        else:
            original=root/'runs'/src/'plan.json'
            parent=load(original.parent/'run.json')
            require(parent['slot_id']==slot['task']+'-full' and parent['backend']==backend
                    and (parent['purpose']==purpose or {parent['purpose'],purpose}<={'formal','supplement'}),
                    '共同计划来源场次不符')
        require(load(original)==plan,'共同计划并非本批次原始快照')
    else:
        require(plan_path is None,'此策略不能导入计划')
    return slot,public,cat,plan,remaining,rev


def start_navigation(backend,catalog,socket,confirm):
    if backend=='mock':
        from .fixtures import TestNavigation
        require(not socket and not confirm,'测试禁止真实设备选项')
        return TestNavigation()
    require(backend=='live' and confirm and socket,'实机需显式提供 --confirm-live 和 --runtime-socket')
    from ..adapters.runtime import LiveRuntimeClient
    from ..adapters.shadow import RuntimeLiveNavigation
    from ..core.recovery import can_restart
    nav=RuntimeLiveNavigation(catalog,LiveRuntimeClient(socket))
    require(can_restart(nav.tick(),catalog),'需人工使能、确认停稳、定位有效、无活动目标')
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


def trial(root,slot_id,*,purpose,backend,profile=None,plan_path=None,api_config=None,socket=None,
          confirm=False,external=None,attempt_of=None,reason=None,fixture=None,obstruction=None,report=emit):
    slot,public,cat,plan,remaining,rev=inspect(root,slot_id,purpose,backend,profile,plan_path)
    test=backend=='mock'
    require(test or fixture is None and obstruction is None,'实机禁用回放动作')
    require(not test or not external,'测试禁用外部录包')
    if backend=='live':
        require(confirm and socket,'实机需显式提供 --confirm-live 和 --runtime-socket')
    root_runs=root/'runs'
    root_runs.mkdir(exist_ok=True)
    with (root_runs/'.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        prior=histories(root)
        if purpose=='supplement':
            require(attempt_of in prior and prior[attempt_of]['slot_id']==slot_id and
                    prior[attempt_of]['purpose'] in ('formal','supplement') and reason,'补采需提供原编号和原因')
        else:
            require(not attempt_of and not reason,'只有补采可以指定原场次')
        if purpose=='formal':
            require(not any(r['purpose']=='formal' and r['slot_id']==slot_id for r in prior.values()),'已有尝试，请使用补采')
        if purpose in ('formal','supplement'):
            for old in prior.values():
                if old['task']==slot['task'] and old['purpose'] in ('formal','supplement'):
                    require(old['public']==public and old['version']==rev,'冻结后配置或代码改变，请新建批次')
        rid=uuid.uuid4().hex
        folder=root_runs/rid
        folder.mkdir()
        config=dict(run_id=rid,**slot,purpose=purpose,backend=backend,public=public,version=rev,
                    started_wall_s=time.time(),remaining=remaining,attempt_of=attempt_of,reason=reason,
                    plan_digest=plan['plan_digest'] if plan else None,plan_source_id=plan['source_run_or_planning_id'] if plan else None)
        save(folder/'run.json',config)
        cfg,_,_=batch(root)
        save(folder/'site.json',dict(annotations=cat.annotations(),field=cfg['scenarios'][slot['task']]['field'],
                                 settings_ref=cfg['scenarios'][slot['task']]['settings_ref'],
                                 criterion=digest(load(root/'review/criteria.json')[slot['task']])))
        report(dict(event='effective_config',run_id=rid,profile=slot['profile'],purpose=purpose,
                    backend=backend,budget=remaining,config_digest=digest(config),output=str(folder)))
        try:
            nav=start_navigation(backend,cat,socket,confirm)
        except Exception as exc:
            save(folder/'summary.json',dict(run_id=rid,backend=backend,status='incomplete',
                                           error=type(exc).__name__,exit_reason='navigation_not_ready'))
            raise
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
        capture=Capture(folder,pending,report,external)
        stream.sample(nav)
        capture.start()
        state=nav.tick()
        if not mock:
            from ..core.recovery import can_restart
            require(can_restart(state,cat),'录制准备期间控制权或定位已改变')
        start=state['origin_pose']
        require(compatible_pose(start,public['start'],public['tolerances']),'实际起点不符')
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
