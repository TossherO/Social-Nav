"""Planning only. No runtime socket, execution loop, navigation submission or automatic retry."""
import copy
import json
import fcntl
from time import perf_counter

import jsonschema
from ..core.store import Store
from ..tools.observations import ObservationSet
from .batch import batch, catalog_for, public_input
from .data import ROOT, compact, digest, load, save, require, version
from .plans import normalized, compatible_pose, snapshot
from .session import TrialSession

BRANCHES=('direct','self','feedback')
REVIEW='检查这份初稿能否满足用户原始要求并符合工具约定。无需修改调用 keep_plan，否则一次调用 record_task 提交完整修订稿。'


def preplanning_navigation(cfg,k,cat):
    if cfg['test']:
        from .fixtures import TestNavigation
        return TestNavigation()
    from ..adapters.shadow import SavedShadowNavigation
    sc=cfg['scenarios'][k]
    require(sc.get('observation_db') and type(sc.get('observation_seq')) is int,'需配置已冻结的出发前观察与序号')
    observations=ObservationSet(ROOT/sc['observation_db'])
    try:
        return SavedShadowNavigation(cat,observations.read(sc['observation_seq']))
    finally:
        observations.close()


def planning_input(cfg,k,cat,public,nav):
    f=nav.snapshot()
    require(compatible_pose(f.get('origin_pose'),public['start'],public['tolerances']),'规划输入起点不符')
    if cfg['test']:
        return digest(['test',public['start']])
    require(nav.current.record['rgb']['status']=='valid','缺少有效的出发前 RGB')
    return digest(nav.current.record)


def prepare(root):
    cfg,_,_=batch(root)
    samples=load(root/'offline/samples.json')
    review=load(root/'review/criteria.json')
    require(set(samples)=={f'C-R{i}-V{j}' for i in range(1,13) for j in range(3)},'需要 36 条候选')
    frozen={}
    source=version()['agent']
    for key,item in samples.items():
        require(key in review and key.split('-')[1]==item['base'],'题目与评分卡不对应')
        k=item['base']
        cat=catalog_for(cfg,k)
        public=public_input(cfg,k,cat,source=source,planning=True)
        text=item['instruction'].replace('〔共同终点〕',cfg['scenarios'][k]['field'].get('endpoint') or '〔共同终点〕')
        require(text.strip() and '〔' not in text,'候选指令有空值')
        public.update(instruction=text,dialogue=item['dialogue'])
        nav=preplanning_navigation(cfg,k,cat)
        frozen[key]=dict(public=public,observation=planning_input(cfg,k,cat,public,nav),base=k,
                         review_rev=digest(review[key]))
    save(root/'offline/frozen.json',dict(samples=frozen,digest=digest(frozen),inputs=digest(samples)))
    return dict(frozen=len(frozen),digest=digest(frozen))


def raw_reply(store):
    row=store.db.execute("SELECT value FROM events WHERE kind='api_response' ORDER BY seq DESC LIMIT 1").fetchone()
    return json.loads(row[0])['message'] if row else None


def transmissions(store):
    attempts=set()
    for kind,raw in store.db.execute("SELECT kind,value FROM events WHERE kind IN ('api_response','api_failure')"):
        value=json.loads(raw)
        if value.get('timing',{}).get('transport_started_s') is not None:
            attempts.add(value['call_id'])
    return len(attempts)


def diagnose(cat,public,proposal):
    if not isinstance(proposal,list):
        return dict(accepted=False,error='未提交可解析的登记计划')
    try:
        _,stages,conditions=normalized(cat,proposal,[public['instruction'],*(x['answer'] for x in public.get('dialogue',[]))],
                                       public['authority'].get('reading_stops'))
        return dict(accepted=True,stages=[s['requirement'] for s in stages],conditions=conditions)
    except (ValueError,KeyError,TypeError,jsonschema.ValidationError) as exc:
        return dict(accepted=False,error=str(exc).splitlines()[0][:500])


def propose(cfg,item,cat,folder,*,branch=None,draft=None,api_config=None,planning=False):
    """Keep the visible transcript before any acceptance/error is given to the first proposal."""
    name=branch or 'draft'
    path=folder/(name+'.sqlite')
    require(not path.exists(),'存在未完成的请求记录，先检查并另开批次，避免重复调用')
    public=item['public']
    k=item['base']
    nav=preplanning_navigation(cfg,k,cat)
    require(planning_input(cfg,k,cat,public,nav)==item['observation'],'冻结观察发生变化')
    store=Store(path)
    start=perf_counter()
    try:
        session=TrialSession(public['instruction'],cat,nav,store,profile='full',authority=public['authority'])
        session.state['clarifications']=public.get('dialogue',[])
        for pair in public.get('dialogue',[]):
            session.conversation.notice('clarification',**pair)
        if branch:
            session.revision_text=REVIEW
            session.conversation.introduction=copy.deepcopy(draft['messages'])
            session.conversation.notice('initial_submission',raw=draft['raw'])
            if branch=='feedback':
                session.conversation.notice('validation',diagnostic=draft['diagnosis']['error'])
        payload={'messages':[]}
        for turn in range(1 if branch else public['budget']['calls']):
            if perf_counter()-start>public['budget']['seconds']:
                break
            payload=session.prompt()
            phase='registration'
            payload['decision_phase']=phase
            reply=None
            error=None
            row=store.db.execute('SELECT COALESCE(MAX(seq),0) FROM events').fetchone()[0]
            try:
                if cfg['test']:
                    from .fixtures import TestModel,call,point
                    def respond(_request):
                        if branch=='self' and 'missing_annotation' not in compact(draft['raw']):
                            return call('keep_plan')
                        goal=point()
                        if not branch and not planning and int(digest(public['instruction'])[:2],16)%3==0:
                            goal['target']['id']='missing_annotation'
                        return call('record_task',goals=[goal])
                    reply=TestModel(store,respond,phase,public['efforts'][0]).decide(payload,
                            observation=session.observation,spatial_view=session.spatial_view)
                else:
                    from ..core.model import api_work
                    reply=api_work(api_config,path,payload,session.observation,session.spatial_view,
                                model_name=public['model'],thinking_mode=public['efforts'][0],decision_phase=phase)
            except Exception as exc:
                error=type(exc).__name__
            raw=raw_reply(store) if store.db.execute(
                "SELECT 1 FROM events WHERE kind='api_response' AND seq>?",(row,)).fetchone() else None
            action=reply.action if reply else None
            tool=action['tool'] if action else None
            if (not branch and tool in ('lookup_places','query_map','observe_scene','ask_user') and
                    turn+1<public['budget']['calls']):
                if tool=='ask_user':
                    if not public.get('dialogue'):
                        break
                    result=dict(status='answered',answer=public['dialogue'][-1]['answer'])
                else:
                    result=session.call(tool,**action['arguments'])
                session.conversation.commit(reply,result)
                continue
            keep=tool=='keep_plan' and branch is not None
            proposal=draft['proposal'] if keep else (action['arguments']['goals'] if tool=='record_task' else None)
            diagnosis=diagnose(session.catalog,public,proposal)
            if reply and reply.argument_error:
                diagnosis=dict(accepted=False,error=reply.argument_error['detail'])
            return dict(messages=payload['messages'],raw=raw,proposal=proposal,diagnosis=diagnosis,keep=keep,
                        technical_missing=raw is None,error=error,calls=transmissions(store),
                        seconds=perf_counter()-start,log=path.name)
        return dict(messages=payload['messages'],raw=raw_reply(store),proposal=None,keep=False,
                    diagnosis=diagnose(cat,public,None),technical_missing=False,error='no_submission',
                    calls=transmissions(store),seconds=perf_counter()-start,log=path.name)
    finally:
        asset=getattr(nav,'_asset',None)
        if asset:asset.close()
        store.close()


def authorize(cfg,model_backend):
    require(model_backend==('mock' if cfg['test'] else 'hosted'),'显式模型来源与批次不一致')


def evaluate(root,model_backend,api_config,samples=None):
    cfg,_,_=batch(root)
    authorize(cfg,model_backend)
    with (root/'offline/.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        return _evaluate(root,cfg,api_config,samples)


def _evaluate(root,batch_config,api_config,samples):
    frozen=load(root/'offline/frozen.json')
    require(frozen['digest']==digest(frozen['samples']) and frozen['inputs']==digest(load(root/'offline/samples.json')),
            '冻结输入已改变')
    selected=samples or list(frozen['samples'])
    cards=load(root/'review/criteria.json')
    current=version()['agent']
    written=0
    errors={}
    for key in selected:
        require(key in frozen['samples'],'未知样本')
        item=frozen['samples'][key]
        require(digest(cards[key])==item['review_rev'],'冻结后评分卡已改变')
        k=item['base']
        # A later field reset must not replace the observation used by frozen C samples.
        cfg=batch_config
        scene=cfg['scenarios'][k]
        revision=item['public'].get('start_revision')
        if revision!=scene.get('start_revision'):
            previous=next((v for v in scene.get('previous_starts',[]) if v.get('start_revision')==revision),None)
            require(previous is not None,'找不到离线冻结时的起点记录')
            cfg=dict(cfg,scenarios={**cfg['scenarios'],k:{**scene,**previous}})
        cat=catalog_for(cfg,k)
        public=public_input(cfg,k,cat,source=current,planning=True)
        require(all(item['public'][n]==v for n,v in public.items() if n!='instruction'),'冻结版本或配置不一致')
        folder=root/'offline/plans'/key
        folder.mkdir(parents=True,exist_ok=True)
        try:
            p=folder/'draft.json'
            if not p.exists():
                value=propose(cfg,item,cat,folder,api_config=api_config)
                save(p,dict(value,draft_id=digest([key,frozen['digest'],value])))
            draft=load(p)
            check={k:v for k,v in draft.items() if k!='draft_id'}
            require(draft['draft_id']==digest([key,frozen['digest'],check]),'初稿摘要不符')
            for branch in BRANCHES:
                target=folder/(branch+'.json')
                if target.exists():
                    previous=load(target)
                    require(previous['draft_id']==draft['draft_id'] and previous['branch']==branch,'分支初稿不一致')
                    if previous['technical_missing']:
                        errors[key]='transport_missing'
                    continue
                ask=not draft['technical_missing'] and (branch=='self' or
                         branch=='feedback' and not draft['diagnosis']['accepted'])
                result=(propose(cfg,item,cat,folder,branch=branch,draft=draft,api_config=api_config)
                        if ask else dict(draft,calls=0,seconds=0))
                save(target,dict(result,draft_id=draft['draft_id'],branch=branch,requested=ask))
                if result['technical_missing']:
                    errors[key]='transport_missing'
                written+=1
            if draft['technical_missing']:
                errors[key]='initial_transport_missing'
        except (OSError,KeyError,ValueError) as exc:
            errors[key]=str(exc)
    return dict(selected=len(selected),written=written,errors=errors)


def shared_plans(base,public):
    return [p for p in sorted(base.glob('*/plan.json'))
            if load(p).get('start_revision')==public.get('start_revision')]


def plan_only(root,slot,public,cat,model_backend,api_config):
    from uuid import uuid4
    cfg,_,_=batch(root)
    authorize(cfg,model_backend)
    k=slot['task']
    require(k in ('FG1','FG2','FG6'),'共用主实验的场次须直接使用原始完整侧登记')
    base=root/'planning'/k
    base.mkdir(parents=True,exist_ok=True)
    with (base/'.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        require(not shared_plans(base,public),'已冻结首份合法计划，请直接导入。更换条件需新建批次')
        folder=base/uuid4().hex
        folder.mkdir()
        return _generate_plan(cfg,k,public,cat,folder,api_config)


def _generate_plan(cfg,k,public,cat,folder,api_config):
    nav=preplanning_navigation(cfg,k,cat)
    item=dict(base=k,public=public,observation=planning_input(cfg,k,cat,public,nav))
    save(folder/'input.json',item)
    value=propose(cfg,item,cat,folder,api_config=api_config,planning=True)
    save(folder/'proposal.json',value)
    require(value['diagnosis']['accepted'],'此次提案不满足装载条件，详情见 '+str(folder))
    _,stages,conditions=normalized(cat.bind_start(nav.snapshot(),folder.name),value['proposal'],[public['instruction']],
                                   public['authority'].get('reading_stops'))
    result=snapshot(folder.name,public,value['proposal'],stages,conditions,
                    dict(calls=value['calls'],seconds=value['seconds']),nav.snapshot()['origin_pose'],[])
    save(folder/'plan.json',result)
    return folder/'plan.json'
