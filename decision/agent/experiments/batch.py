"""Paired trial scheduling and operator-owned field settings, separate from decision inputs."""
import math
from collections import Counter

from ..core.model_settings import DEFAULT_MODEL, default_efforts, validate_effort
from .. import floor_files
from .data import HERE, ROOT, digest, load, require, save, table, version

PROFILES={'F':'full','A':'basic','I':'incremental','M':'model_only'}
ORDERS='FAI AF AIF IAF FA AF FA FMA AF FA AFM FAM'.split()
REFERENCES={'B1':'R1','B2':'R3','B3':'R4','FG3':'R11','FG4':'R12','FG5':'R8'}
# Only fields used by geometry checks or by the task itself.
FIELD={'R1':['door_lines','outside_restroom'],'R2':['circle_center','outer_band_m'],'R4':['exhibits'],'R5':['entrance'],
       'R6':['central_area'],'R7':['inside_north_gate'],'R9':['endpoint','lane_lines'],
       'R10':['shop_areas'],'R11':['door_lines'],'B4':['door_lines'],
       'B7':['circle_center','outer_band_m','door_lines'],
       'FG1':['resume_limit_s'],'FG2':['resume_limit_s']}
R6_DOORS=[f'电梯口{i}' for i in range(1,5)]
NAMES={'R1':['门1','门6','洗手间门口'],'R2':['圆形区域'],'R3':[f'门{i}' for i in range(1,8)],
       'R5':['食堂门'],'R6':['一楼大厅',*R6_DOORS],'R7':['北门','南门'],'R8':['电梯等候区','电梯口1','电梯口2'],
       'R9':['停车区','路径1','路径2'],'R10':['食堂门口区域'],'R11':['门1','门2','停靠点1','中转等候区','电梯等候区'],
       'R12':['停靠点1','电梯等候区'],'B4':['门1','门2','中转等候区','停靠点1'],'B5':['中转等候区','停靠点1'],
       'B6':['电梯等候区','停靠点1'],'B7':['门1','中转等候区','圆形区域','电梯等候区'],
       **{key:['停靠点1','中转等候区'] for key in ('FG1','FG2','FG6')}}
LIMITS=dict(start_m=.25,start_rad=.2,position_m=.3,heading_rad=.25,stop_m_s=.04,stop_rad_s=.06,
            moving_m_s=.08,moving_rad_s=.12,hold_s=.2,gap_s=.5,sync_s=.1)


def schedule(backup=False):
    groups={f'R{i}':s for i,s in enumerate(ORDERS,1)}
    groups.update(B4='FI',B5='FI',B6='IF',FG1='MF',FG2='MF',FG6='MF')
    if backup:
        groups.update(R4='AF',B7='IF')
    slots=[]
    for task,order in groups.items():
        for key in order:
            source=('none' if key=='A' else 'shared' if key=='M' or task.startswith('FG') else 'fresh')
            slots.append(dict(slot_id=task+'-'+PROFILES[key],task=task,profile=PROFILES[key],
                              plan_source=source,order=len(slots)+1))
    pairs=[]
    for prefix,count,control in [('R',12,'basic'),('B',6,'incremental'),('FG',6,'model_only')]:
        for i in range(1,count+1):
            pair=prefix+str(i)
            task='B7' if backup and pair=='B3' else REFERENCES.get(pair,pair)
            pairs.append(dict(comparison=prefix,pair_id=pair,task=task,full=task+'-full',control=task+'-'+control))
    return slots,pairs


def init(root,test=False,backup=False,*,model=DEFAULT_MODEL,efforts=None,seconds=600):
    root.mkdir(parents=True,exist_ok=False)
    slots,pairs=schedule(backup)
    target=load(HERE/'configs/tasks.json')
    from uuid import uuid4
    settings=dict(batch_id=uuid4().hex,test=test,backup=backup,model=model,efforts=list(efforts or default_efforts(model)),
                  budget=dict(calls=64,seconds=seconds),cache='implicit',
                  limits=LIMITS.copy(),scenarios={})
    cards={}
    for item in slots:
        k=item['task']
        if k in cards:
            continue
        spec=target['tasks'][k]
        floor1=k in ('R5','R6','R7','R9','R10')
        catalog=str(floor_files('floor1' if floor1 else 'floor2')[1].relative_to(ROOT))
        field=dict.fromkeys(FIELD.get(k,[]))
        if test and k=='R9':
            field['endpoint']='模拟大厅门口'
        settings['scenarios'][k]=dict(instruction=spec['instruction'],catalog=catalog,
              start=[4,4,0] if test else None,field=field,observation_db=None,observation_seq=None)
        cards[k]=dict(title=spec['title'],operation=spec['operation'],conditions=spec['check'])
    samples={}
    for k,(v1,v2,rule) in target['variants'].items():
        for i,text in enumerate([target['tasks'][k]['instruction'],v1,v2]):
            key=f'C-{k}-V{i}'
            dialogue=[dict(question='在哪里等？',answer='北门，在里面等就行。')] if k=='R7' else []
            samples[key]=dict(base=k,instruction=text,dialogue=dialogue)
            cards[key]=dict(conditions=target['tasks'][k]['check'] if i==0 else rule,variant=i,instruction=text,
                            checks=['原话的全部要求和先后关系','阶段与工具是否合适','观察、等待或澄清条件','出发前可确定的参数'])
    save(root/'batch.json',settings)
    save(root/'review'/'criteria.json',cards)
    save(root/'offline'/'samples.json',samples)
    save(root/'manifest'/'schedule.json',dict(slots=slots,pairs=pairs))
    table(root/'manifest'/'slots.csv',slots)
    table(root/'manifest'/'pairs.csv',pairs)
    return dict(batch=str(root),test=test,slots=len(slots),pairs=len(pairs),roles=len(pairs)*2,
                profiles=dict(Counter(x['profile'] for x in slots)),samples=len(samples),
                missing={k:missing(settings,k) for k in settings['scenarios'] if not test})


def batch(root):
    config=load(root/'batch.json')
    require(type(config['test']) is bool and type(config['backup']) is bool,'批次类型错误')
    slots,pairs=schedule(config['backup'])
    require(load(root/'manifest/schedule.json')==dict(slots=slots,pairs=pairs),'清单和批次不一致')
    return config,{x['slot_id']:x for x in slots},pairs


def missing(config,k):
    if config['test']:
        return []
    field=config['scenarios'][k]['field']
    return [f'scenarios.{k}.field.{name}' for name in ('endpoint','shop_areas','exhibits')
            if name in FIELD.get(k,[]) and not field.get(name)]


def positive(value):
    return type(value) in (float,int) and math.isfinite(value) and value>0


def catalog_for(cfg,task):
    from ..tools.places import Catalog
    if cfg['test']:
        return Catalog.load(HERE.parent/'configs/simulation.json')
    return Catalog.for_agent(ROOT/cfg['scenarios'][task]['catalog'])


def validate_field(task,field,places,regions):
    def xy(p):
        return isinstance(p,list) and len(p)==2 and all(type(v) in (float,int) and math.isfinite(v) for v in p)
    for name in ('outside_restroom','entrance','central_area','inside_north_gate'):
        if name in field:
            points=field[name]
            require(isinstance(points,list) and len(points)>=3 and all(map(xy,points)) and
                    abs(sum(a[0]*b[1]-a[1]*b[0] for a,b in zip(points,points[1:]+points[:1])))>1e-6,
                    name+' 需填写非退化地图多边形')
    if 'resume_limit_s' in field:
        require(positive(field['resume_limit_s']),'resume_limit_s 必须为正数')
    if task in ('R2','B7') and ('circle_center' in field or 'outer_band_m' in field):
        band=field.get('outer_band_m')
        require(xy(field.get('circle_center')) and isinstance(band,list) and len(band)==2 and
                all(map(positive,band)) and band[0]<band[1],'需确认圆心和内外半径')
    if task=='R9':
        require(field['endpoint'] in places or field['endpoint'] in regions,'共同终点必须是地图可见名称')
    doors={'R1':{'门1','门6'},'B7':{'门1'}}.get(task,{'门1','门2'})
    for name,keys in [('door_lines',doors),('lane_lines',{'路径1','路径2'})]:
        if name in field:
            lines=field[name]
            require(isinstance(lines,dict) and keys<=lines.keys() and all(isinstance(line,list) and
                len(line)==2 and all(map(xy,line)) and line[0]!=line[1] for line in lines.values()),
                name+' 需要每条线两端的地图坐标')


def public_input(cfg,k,cat,*,source=None,planning=False):
    sc=cfg['scenarios'][k]
    test=cfg['test']
    errors=missing(cfg,k)
    require(not errors,', '.join(errors))
    limits=cfg['limits']
    require(all(positive(limits.get(n)) for n in LIMITS) and limits['stop_m_s']<limits['moving_m_s']
            and limits['stop_rad_s']<limits['moving_rad_s'] and limits['heading_rad']<=math.pi and
            limits['start_rad']<=math.pi,'停稳、起步或角度单位不合法')
    start=sc['start']
    if planning or start is not None:
        require(isinstance(start,list) and len(start)==3 and all(type(x) in (int,float) and math.isfinite(x)
                for x in start),'请先采集有效的出发位姿 x,y,yaw')
    require(type(cfg['budget']['calls']) is int and cfg['budget']['calls']>0 and positive(cfg['budget']['seconds']),
            '调用或时限预算无效')
    require(len(cfg['efforts'])==3 and cfg['cache']=='implicit','模型或采集配置不兼容')
    for effort in cfg['efforts']:
        validate_effort(cfg['model'],effort)
    places={x['name']:x for x in cat.places.values()}
    regions={x['name']:x for x in cat.regions.values()}
    field=sc['field']
    authority={}
    if not test:
        from ..core.reuse import catalog_assets
        require(cat.value['scope']=='development_prior','正式场次不能使用模拟地图')
        if not planning:
            validate_field(k,{n:v for n,v in field.items() if v is not None},places,regions)
        elif k=='R9':
            require(field['endpoint'] in places or field['endpoint'] in regions,'共同终点必须是地图可见名称')
        if k in ('B6','FG6'):
            require(len((places.get('停靠点1') or {}).get('pose') or [])==3,'必须标注停靠点1朝向')
        missing_names=set(NAMES.get(k,[]))-set(places)-set(regions)
        require(not missing_names,'未找到可见标注 '+str(sorted(missing_names)))
        if k=='R4':
            require(isinstance(field['exhibits'],list) and set(field['exhibits'])<=set(cat.regions),'展区需使用区域 ID')
        if k=='R12':
            authority.update(center=places['停靠点1']['pose'][:2],radius_m=1.)
        if k=='R8':
            authority.update(allowed_areas=[regions['电梯等候区']['polygon']])
        if k=='R10':
            require(isinstance(field['shop_areas'],list) and set(field['shop_areas'])<=set(cat.regions),'shop_areas 填写用户允许搜索的区域 ID')
            authority.update(allowed_areas=[cat.regions[r]['polygon'] for r in field['shop_areas']])
        assets=catalog_assets({cat.value['floor_id']:cat})
    else:
        assets=cat.value
    instruction=sc['instruction'].replace('〔共同终点〕',field.get('endpoint') or '〔共同终点〕')
    require(instruction.strip() and '〔' not in instruction,'需指定真实共同终点')
    revision={'start_revision':sc['start_revision']} if sc.get('start_revision') else {}
    return dict(instruction=instruction,catalog_rev=digest(cat.value),authority=authority,
                **revision,
                test=test,map_id=digest(assets),model=cfg['model'],efforts=cfg['efforts'],start=sc['start'],
                planner_rev=source or version()['agent'],budget=cfg['budget'],tolerances=limits,
                scenario_rev=digest([sc['instruction'],field,assets,limits,cfg['model'],cfg['efforts'],cfg['budget']]))


def resolve(root,slot_id,backend,profile=None,source=None):
    cfg,slots,_=batch(root)
    require(slot_id in slots,'未知试次')
    slot=slots[slot_id]
    require(profile is None or profile==slot['profile'],'策略与清单不匹配')
    require(backend==('mock' if cfg['test'] else 'live'),'模拟和实机记录必须分开')
    cat=catalog_for(cfg,slot['task'])
    public=public_input(cfg,slot['task'],cat,source=source)
    return slot,public,cat
