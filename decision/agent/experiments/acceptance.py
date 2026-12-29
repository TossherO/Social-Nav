"""Repeatable software acceptance; assertions exercise production adapters at the test boundaries."""
import json
import math
from pathlib import Path
import sqlite3
import traceback
from unittest.mock import patch

from . import batch,offline,review,report,runner
from .data import compact,load,save,require
from .fixtures import point,call
from .timeline import analyse


def audit_requests(folder,profile):
    conn=sqlite3.connect((folder/'session.sqlite').as_uri()+'?mode=ro',uri=True)
    try:
        requests=[json.loads(r[0])['request'] for r in conn.execute(
            "select value from events where kind='api_request' order by seq")]
        require(requests and conn.execute('select count(*) from request_images').fetchone()[0]>0,'图像缺失')
        for req in requests:
            text=compact(req)
            require(not any(k in text for k in ('criterion_id','expected_route','scenario_rev','pair_id','reviewer',
                     'R11-full','FG2-full','〔共同终点〕')),'模型输入泄露')
            if profile in ('basic','model_only'):
                names=[x['function']['name'] for x in req['tools']]
                require('record_task' not in names and 'record_monitor_review' not in names,'工具泄露')
                require('completion_evidence' not in text and 'task_monitor' not in text,'提示泄露')
                if profile=='basic':
                    require('registered_task_plan' not in text and 'selected_goal' not in text,'基础版计划泄露')
            if profile=='incremental':
                for tool in req['tools']:
                    f=tool['function']
                    if f['name']=='record_task':
                        require(f['parameters']['properties']['goals']['maxItems']==1,'不能提前提交')
    finally:
        conn.close()


def check_pairing(root,backup):
    cfg,slots,pairs=batch.batch(root)
    counts={}
    for p in pairs:
        require(p['full']!=p['control'],'重复角色')
        counts[p['full']]=counts.get(p['full'],0)+1
    require(len(slots)==42+int(backup) and len(pairs)==24 and len([n for n in counts.values() if n==2])==6-int(backup),
            '配对数不符')
    for group,n in [('R',6),('B',3),('FG',3)]:
        require(sum(slots[p['full']]['order']<slots[p['control']]['order'] for p in pairs
                    if p['comparison']==group)==n,'顺序不平衡')
    return len(slots)


def perform(root,slot,actions=None,blocked=False,expect='succeeded'):
    result=runner.trial(root,slot,backend='mock',purpose='test',fixture=actions,report=lambda value:None,
                        obstruction='route_blocked' if blocked else None)
    folder=root/'runs'/result['run_id']
    require(result['status']==expect,f'{slot} {result["status"]} {folder}')
    require(result['stream']['drops']==0 and not result['stream']['failure'],'采集失败')
    trace=analyse(folder,load(folder/'run.json'))
    require(trace['calls'] and trace['start'] is not None and trace['events'],'缺少请求或事件')
    require(any(r['kind']=='motion' and r['t_run_s']<trace['start'] for r in trace['stream']),'首条指令之前未开始采集')
    audit_requests(folder,result['profile'])
    if blocked:
        require(any(e['kind']=='navigation_blocked' for e in trace['events']),'受阻回执缺失')
        require(any(e['kind']=='task_monitor_event' for e in trace['events'])==(result['profile']=='full'),'监测来源有误')
    return trace


def run(base):
    base.mkdir(parents=True,exist_ok=False)
    outcomes=[]
    root=base/'mock'
    def step(name,work):
        try:
            details=work()
            outcomes.append(dict(name=name,status='passed',details=details))
        except Exception:
            outcomes.append(dict(name=name,status='failed',trace=traceback.format_exc()))
        save(base/'checks.json',outcomes,replace=True)
        print(compact(dict(check=name,status=outcomes[-1]['status'])),flush=True)

    def arrangements():
        default=batch.init(root,True)
        backup=batch.init(base/'backup',True,True)
        check_pairing(root,False)
        check_pairing(base/'backup',True)
        default['batch']='mock'
        backup['batch']='backup'
        return dict(default=default,backup=backup)

    def probe():
        for slot in ('R1-full','R1-basic','R1-incremental'):
            trace=perform(root,slot)
            states=[v['value']['status'] for v in trace['events'] if v['kind']=='model_action_applied']
            require('accepted' in states and ('unavailable' in states or 'refused' in states),'未覆盖拒绝和提交')
        return '3 runs, one shared registration'

    def reroute():
        for profile in ('full','model_only'):
            actions=runner.scripted(profile,profile=='model_only')
            i=3 if profile=='full' else 2
            actions[i:i]=[call('cancel_navigation'),call('navigate',point_id='elevator')]
            perform(root,'R11-'+profile,actions,blocked=True)
        return 'same pre-execution plan, separate sessions'

    def shared():
        spec=batch.resolve(root,'FG2-full','test','mock')
        path=offline.plan_only(root,*spec,'mock',None)
        for profile in ('model_only','full'):
            perform(root,'FG2-'+profile)
        return str(path.relative_to(base))

    def stages():
        first=point()
        second=point('second','lobby_entrance')
        finish=call('complete_subtask',evidence='模拟停稳')
        go=call('navigate',point_id='elevator')
        go2=call('navigate',point_id='lobby_entrance')
        result=perform(root,'B4-incremental',[call('record_task',goals=[first]),go,finish,
                       call('record_task',goals=[second],last_stage=True),go2,finish])
        events=[x['kind'] for x in result['events'] if x['kind'] in ('stage_advanced','plan_accepted')]
        require(events==['plan_accepted','stage_advanced']*2,'提前规划或提前结束')
        wait=dict(goal_id='clock',stage='observation',description='独立等待',wait_s=20)
        result=perform(root,'B4-full',[call('record_task',goals=[first,wait,second]),go,finish,
                        call('wait_for_event',event='monitor'),finish,go2,finish])
        due=[x for x in result['events'] if x['kind']=='timed_review_due']
        require(len(due)==1 and due[0]['value']['elapsed_s']>=20,'计时提前或重复')
        reverse=dict(point('back'),heading_from=dict(goal_id='g1',offset_rad=math.pi))
        trace=perform(root,'B6-full',[call('record_task',goals=[first,second,reverse]),go,finish,go2,finish,
                                  call('navigate'),finish])
        angles=[v['value']['measured_pose'][2] for v in trace['events'] if v['kind']=='stage_advanced']
        require(len(angles)==3 and abs(abs(angles[0]-angles[2])-math.pi)<1e-5,'末段非反向')
        return dict(stage_events=events,elapsed_s=due[0]['value']['elapsed_s'],angles=angles)

    def validation():
        offline.prepare(root)
        first=offline.evaluate(root,'mock',None,['C-R1-V0'])
        second=offline.evaluate(root,'mock',None)
        require(first['written']==3 and second['written']==105 and not second['errors'],'首稿续跑错误')
        require(offline.evaluate(root,'mock',None)['written']==0,'重复抽取')
        results,_=report.offline_rows(root,{})
        require(len(results)==108 and len({r['draft_id'] for r in results})==36,'初稿数错误')
        return dict(drafts=36,branches=108)

    def fill():
        _,slots,_=batch.batch(root)
        used={r['slot_id'] for r in runner.histories(root).values()}
        for ident,slot in slots.items():
            if ident in used or ident=='R2-basic':
                continue
            if slot['task'].startswith('FG') and not list((root/'planning'/slot['task']).glob('*/plan.json')):
                spec=batch.resolve(root,ident,'test','mock')
                offline.plan_only(root,*spec,'mock',None)
            perform(root,ident)
        return len(runner.histories(root))

    def repeat():
        perform(root,'R2-basic',[call('finish_task',status='failed',evidence='测试失败')],expect='failed')
        file=base/'pending.json'
        review.export(root,file)
        rows=load(file)
        picked=next(x for x in rows if x['criterion_id']=='critical')
        picked.update(verdict='not_triggered',evidence_ref='timeline.jsonl',reason='软件测试',reviewer='fixture',
                      reviewed_at='2026-12-29T00:00:00+08:00')
        vote=base/'test-review.json'
        judgments=[picked]
        for row in rows:
            if row['source_type']=='plan':
                # Artificial judgments for exercising the complete four-cell matrix.
                n=int(row['source_id'].split('-R')[1].split('-')[0])
                valid={'direct':n%2==0,'self':n%4<2,'feedback':True}[row['criterion_id']]
                row.update(verdict='pass' if valid else 'fail',labels=[] if valid else ['tool','parameter'],
                           evidence_ref=row['location'],reason='合成复核，仅验证统计',
                           reviewer='fixture',reviewed_at=picked['reviewed_at'])
                judgments.append(row)
        for cid in ('interventions','wrong_end','wrong_progress','proposal'):
            item=next(r for r in rows if r['criterion_id']==cid)
            item.update(verdict='fail',count=1 if cid!='proposal' else None,evidence_ref=item['location'],
                        labels=['parameter','tool'] if cid=='proposal' else [],
                        reason='合成计数',reviewer='fixture',reviewed_at=picked['reviewed_at'])
            judgments.append(item)
        save(vote,judgments)
        review.accept(root,vote)
        try:
            review.accept(root,vote)
        except ValueError:
            pass
        else:
            raise AssertionError('重复裁定未拒绝')
        for name,change in [('wrong_batch',dict(batch_id='wrong')),('unknown_id',dict(review_id='unknown'))]:
            bad=base/(name+'.json')
            save(bad,[dict(picked,revision=2,**change)])
            try:
                review.accept(root,bad)
            except ValueError:
                continue
            raise AssertionError('非法复核未拒绝')
        a=report.summarize(root)
        b=report.summarize(root)
        require(a==b and a['valid_pairs']==24 and a['c_observed']==108 and a['included']==42 and
                len(a['reused'])==6 and a['roles']==48,'重复统计或配对错误')
        require(report.offline_rows(root,review.latest(root))[0][0]['valid'] is not None,'人工判据没有生效')
        _,stats=report.offline_rows(root,review.latest(root))
        require(stats[1]['damaged']==9 and stats[2]['corrected']==18 and stats[0]['mean_additional_calls']==0,
                '合成复核矩阵不闭合')
        return a

    def deny(*args,**kw):
        raise AssertionError('测试禁止连接外部服务')
    with patch('socket.socket.connect',deny),patch('decision.agent.core.model.credentials_for',deny),\
         patch('decision.agent.adapters.runtime.LiveRuntimeClient.__init__',deny):
        for name,work in [('schedule',arrangements),('registration_and_direct',probe),('shared_blockage',reroute),
                          ('dedicated_plan',shared),('stage_clock_heading',stages),('three_way',validation),
                          ('remaining_slots',fill),('review_and_recalculate',repeat)]:
            step(name,work)
        def checks():
            import unittest
            suite=unittest.defaultTestLoader.loadTestsFromName('tests.experiments.test_agent')
            result=unittest.TextTestRunner(verbosity=1).run(suite)
            require(result.wasSuccessful() and not result.skipped,'专项测试未完整通过')
            return result.testsRun
        step('contracts',checks)
        def normal():
            import unittest
            suite=unittest.defaultTestLoader.loadTestsFromName('tests.agent.test_registration.RegistrationContractTests')
            result=unittest.TextTestRunner(verbosity=1).run(suite)
            require(result.wasSuccessful() and not result.skipped,'普通登记测试未通过')
            return result.testsRun
        step('normal_session',normal)
    failed=[x['name'] for x in outcomes if x['status']=='failed']
    result=dict(passed=len(outcomes)-len(failed),failed=failed,report='checks.json',device_tested=False)
    save(base/'acceptance.json',result)
    return result
