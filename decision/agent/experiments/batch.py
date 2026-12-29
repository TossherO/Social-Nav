"""Paired trial scheduling and operator-owned field settings, separate from decision inputs."""
import math
from collections import Counter
from pathlib import Path

from ..core.model_settings import DEFAULT_MODEL, default_efforts, validate_effort
from ..tools.places import Catalog
from .data import HERE, ROOT, digest, load, require, save, table, version

PROFILES={'F':'full','A':'basic','I':'incremental','M':'model_only'}
ORDERS='FAI AF AIF IAF FA AF FA FMA AF FA AFM FAM'.split()
REFERENCES={'B1':'R1','B2':'R3','B3':'R4','FG3':'R11','FG4':'R12','FG5':'R8'}
FIELD={'R2':['circle_center','outer_band_m'],'R4':['exhibits'],'R5':['entrance'],
       'R6':['central_area'],'R7':['inside_north_gate'],'R8':['visibility_check'],
       'R9':['endpoint','lane_lines','clearance_rule'],'R10':['shop_areas','open_rule'],
       'R11':['door_lines','blocked_trigger'],'R12':['occupancy_trigger'],'B4':['door_lines'],
       'B5':['continue_delay_s'],'B6':['visibility_check'],'B7':['circle_center','outer_band_m','door_lines'],
       'FG1':['gesture_delay_s','resume_limit_s'],'FG2':['resume_limit_s'],'FG6':['heading_reference']}
NAMES={'R1':['电梯口1','停靠点1','中转等候区'],'R2':['圆形区域'],'R3':['停靠点1','中转等候区','电梯等候区'],
       'R5':['食堂门'],'R6':['一楼大厅','北门'],'R7':['北门','南门'],'R8':['电梯等候区','电梯口1','电梯口2'],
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


def init(root,test=False,backup=False):
    root.mkdir(parents=True,exist_ok=False)
    slots,pairs=schedule(backup)
    target=load(HERE/'configs/tasks.json')
    from uuid import uuid4
    settings=dict(batch_id=uuid4().hex,test=test,backup=backup,model=DEFAULT_MODEL,efforts=list(default_efforts(DEFAULT_MODEL)),
                  budget=dict(calls=64,seconds=600),cache='implicit',rgb=True,
                  limits=LIMITS if test else dict.fromkeys(LIMITS),scenarios={})
    cards={}
    for item in slots:
        k=item['task']
        if k in cards:
            continue
        spec=target['tasks'][k]
        floor1=k in ('R5','R6','R7','R9','R10')
        catalog=('outputs/decision/agent/floor1_outdoors/floor1_catalog.json' if floor1
                 else 'outputs/decision/agent/floor2/floor2_catalog.json')
        field=dict.fromkeys(FIELD.get(k,[]))
        if test and k=='R9':
            field['endpoint']='模拟大厅门口'
        settings['scenarios'][k]=dict(instruction=spec['instruction'],catalog=catalog,
              start=[4,4,0] if test else None,field=field,approved_by='fixture' if test else None,
              state='approved' if test else 'draft',observation_db=None,observation_seq=None,
              required_names=NAMES.get(k,[]),settings_ref=None if test else
              dict.fromkeys(('runtime','sensors','clock','model_service','control','trial_record')))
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
                missing={k:missing(settings,k,False) for k in settings['scenarios'] if not test})


def batch(root):
    config=load(root/'batch.json')
    require(type(config['test']) is bool and type(config['backup']) is bool,'批次类型错误')
    slots,pairs=schedule(config['backup'])
    require(load(root/'manifest/schedule.json')==dict(slots=slots,pairs=pairs),'清单和批次不一致')
    return config,{x['slot_id']:x for x in slots},pairs


def missing(config,k,formal=True,planning=False):
    if config['test']:
        return []
    sc=config['scenarios'][k]
    errors=[f'limits.{key}' for key in LIMITS if not positive(config['limits'].get(key))]
    errors += [f'scenarios.{k}.{field}' for field in ('catalog','start') if not sc.get(field)]
    refs=sc.get('settings_ref') or {}
    required=('model_service',) if planning else ('runtime','sensors','clock','model_service','control','trial_record')
    for name in required:
        if not isinstance(refs,dict) or not isinstance(refs.get(name),str) or not refs[name].strip():
            errors.append(f'scenarios.{k}.settings_ref.{name}')
    needed=FIELD.get(k,[]) if not planning else {'R4':['exhibits'],'R9':['endpoint'],'R10':['shop_areas']}.get(k,[])
    errors += [f'scenarios.{k}.field.{field}' for field in needed if not sc['field'].get(field)]
    if sc['state'] not in (('approved',) if formal else ('approved','pilot')):
        errors.append(f'scenarios.{k}.state')
    if formal and not sc.get('approved_by'):
        errors.append(f'scenarios.{k}.approved_by')
    return errors


def positive(value):
    return type(value) in (float,int) and math.isfinite(value) and value>0


def catalog_for(cfg,task):
    if cfg['test']:
        return Catalog.load(HERE.parent/'configs/simulation.json')
    return Catalog.for_agent(ROOT/cfg['scenarios'][task]['catalog'])


def validate_field(task,field,places,regions):
    def xy(p):
        return isinstance(p,list) and len(p)==2 and all(type(v) in (float,int) and math.isfinite(v) for v in p)
    for name in ('entrance','central_area','inside_north_gate'):
        if name in field:
            points=field[name]
            require(isinstance(points,list) and len(points)>=3 and all(map(xy,points)) and
                    abs(sum(a[0]*b[1]-a[1]*b[0] for a,b in zip(points,points[1:]+points[:1])))>1e-6,
                    name+' 需填写非退化地图多边形')
    for name in ('continue_delay_s','gesture_delay_s','resume_limit_s'):
        if name in field:
            require(positive(field[name]),name+' 必须为正数')
    if task in ('R2','B7'):
        band=field['outer_band_m']
        require(xy(field['circle_center']) and isinstance(band,list) and len(band)==2 and
                all(map(positive,band)) and band[0]<band[1],'需确认圆心和内外半径')
    if task=='R9':
        require(field['endpoint'] in places or field['endpoint'] in regions,'共同终点必须是地图可见名称')
    for name,keys in [('door_lines',{'门1'} if task=='B7' else {'门1','门2'}),('lane_lines',{'路径1','路径2'})]:
        if name in field:
            lines=field[name]
            require(isinstance(lines,dict) and keys<=lines.keys() and all(isinstance(line,list) and
                len(line)==2 and all(map(xy,line)) and line[0]!=line[1] for line in lines.values()),
                name+' 需要每条线两端的地图坐标')


def public_input(cfg,k,cat,*,formal=True,source=None,planning=False):
    sc=cfg['scenarios'][k]
    test=cfg['test']
    errors=missing(cfg,k,formal,planning)
    require(not errors,', '.join(errors))
    limits=cfg['limits']
    require(all(positive(limits.get(n)) for n in LIMITS) and limits['stop_m_s']<limits['moving_m_s']
            and limits['stop_rad_s']<limits['moving_rad_s'] and limits['heading_rad']<=math.pi and
            limits['start_rad']<=math.pi,'停稳、起步或角度单位不合法')
    require(len(sc['start'])==3 and all(type(x) in (int,float) and math.isfinite(x) for x in sc['start']),'起点需要 x,y,yaw')
    require(type(cfg['budget']['calls']) is int and cfg['budget']['calls']>0 and positive(cfg['budget']['seconds']),
            '调用或时限预算无效')
    require(len(cfg['efforts'])==3 and cfg['cache']=='implicit' and cfg['rgb'] is True,'模型或采集配置不兼容')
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
            validate_field(k,field,places,regions)
        elif k=='R9':
            require(field['endpoint'] in places or field['endpoint'] in regions,'共同终点必须是地图可见名称')
        if k in ('B6','FG6'):
            require(len((places.get('停靠点1') or {}).get('pose') or [])==3,'必须标注停靠点1朝向')
        missing_names=(set(sc['required_names'])|set(NAMES.get(k,[])))-set(places)-set(regions)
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
    return dict(instruction=instruction,catalog_rev=digest(cat.value),authority=authority,
                test=test,map_id=digest(assets),model=cfg['model'],efforts=cfg['efforts'],start=sc['start'],
                planner_rev=source or version()['agent'],budget=cfg['budget'],tolerances=limits,
                scenario_rev=digest([sc,assets,limits,cfg['model'],cfg['efforts'],cfg['budget']]))


def resolve(root,slot_id,purpose,backend,profile=None,source=None):
    cfg,slots,_=batch(root)
    require(slot_id in slots,'未知试次')
    slot=slots[slot_id]
    require(profile is None or profile==slot['profile'],'策略与清单不匹配')
    require((cfg['test'] and backend=='mock' and purpose=='test') or
            (not cfg['test'] and backend=='live' and purpose in ('pilot','formal','supplement')),
            '批次、用途、设备不一致')
    cat=catalog_for(cfg,slot['task'])
    public=public_input(cfg,slot['task'],cat,formal=purpose!='pilot',source=source)
    return slot,public,cat
