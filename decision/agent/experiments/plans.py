"""Freeze only validated, pre-execution proposals. Runtime state is never deserialized."""
import copy
import math
import uuid

from ..core.tasks import TaskGoals
from ..passage_site import RIDGE_ID, passage_sites
from navigation.planning.regions import inside
from ..tools.framework import validate_call
from .data import digest, require
from .protocol import separate, validate_extended


def platform_departure(catalog):
    start=catalog.places.get('mission_start',{}).get('pose')
    platform=catalog.regions.get('platform')
    return bool(start and platform and RIDGE_ID in passage_sites(catalog)
                and inside(start[:2],platform['polygon']))


def dining_destination(catalog,xy):
    entrance=catalog.places.get('p-02-3',{}).get('pose')
    area=catalog.regions.get('a-08')
    return bool((entrance and math.dist(xy[:2],entrance[:2])<=2.)
                or (area and inside(xy[:2],area['polygon'])))


def normalized(catalog, proposal, user_messages, reading_stops=None):
    action=dict(tool='record_task',arguments=dict(goals=proposal))
    validate_extended(action,lambda x:validate_call(x,model_schema=True))
    clean,meta=separate(action)
    conditions=meta['conditions']
    goals=clean['arguments']['goals']
    if reading_stops:
        require([g['stage'] for g in goals]==['point','region','observation']
                and [g.get('target',{}).get('id') for g in goals[:2]]==reading_stops
                and not conditions and not any(g.get('conditions') or g.get('monitor') for g in goals),
                '请依次登记停靠点1、中转等候区和光照比较。两处朝向及是否返回由执行时决定')
    seen=set()
    for goal in goals:
        ident=goal['goal_id']
        require(goal['stage'] in ('point','region','reference','sequence','route','observation','assisted_passage'),
                '仅支持同层导航、观察与人工通行')
        if goal['stage']=='assisted_passage':
            require(goal.get('target',{}).get('id')==RIDGE_ID and goal.get('exit_side') in (None,'northwest'),
                    '实验仅支持从高台方向人工通过路口1地面凸起')
        extra=conditions.get(ident,{})
        if 'heading_from' in extra:
            require(extra['heading_from']['goal_id'] in seen,'heading_from must reference a previous navigation stop')
        if 'wait_s' in extra:
            require(not goal.get('monitor'),'timed wait has its own trigger')
        if goal['stage'] not in ('observation','assisted_passage'):
            seen.add(ident)
    registry=TaskGoals(catalog)
    registry.record(goals,user_messages=user_messages)
    platform=platform_departure(catalog)
    crossings=[g for g in goals if g['stage']=='assisted_passage']
    if crossings:
        require(platform and len(crossings)==1,'仅从室外高台出发时可登记一次路口1人工通行')
        require(goals[-1]['stage']!='assisted_passage','通过凸起后仍需登记原目的地')
    if platform:
        for entry in registry.goals:
            req=entry['requirement']
            if req.get('stage_type')=='assisted_passage':
                break
            targets=[req['target_id'], *req.get('checkpoints',[])]
            if (any(t in ('p-02-3','a-08') for t in targets) or
                    ('position' in req and dining_destination(catalog,req['position']))):
                raise ValueError('高台前往食堂一侧须先登记 assisted_passage，target.id=a-06，再保留原终点。')
    return goals,registry.goals,conditions


def angle(value):
    return math.atan2(math.sin(value),math.cos(value))


def compatible_pose(a,b,limits):
    return (a is not None and b is not None and len(a)==len(b)==3
            and math.dist(a[:2],b[:2])<=limits['start_m']
            and abs(angle(a[2]-b[2]))<=limits['start_rad'])


def snapshot(source, public, proposal, stages, conditions, budget, pose, dialogue):
    body=dict(schema_version=1,instruction=public['instruction'],known_dialogue=copy.deepcopy(dialogue),
              initial_pose_ref=pose,map_id=public['map_id'],catalog_rev=public['catalog_rev'],
              stages=[copy.deepcopy(s['requirement']) for s in stages],
              constraints=public['authority'],unresolved_refs=conditions,proposal=copy.deepcopy(proposal),
              monitor_specs=[s['requirement'].get('monitor') for s in stages],
              planner_rev=public['planner_rev'],budget_used=budget,limits=public['budget'],
              scenario_rev=public['scenario_rev'],test=public['test'])
    if public.get('start_revision'):
        body['start_revision']=public['start_revision']
    return dict(plan_id=uuid.uuid4().hex,source_run_or_planning_id=source,plan_digest=digest(body),**body)


def check(plan, public, catalog, pose):
    cost=plan['budget_used']
    require(set(cost)=={'calls','seconds'} and type(cost['calls']) is int
            and type(cost['seconds']) in (float,int)
            and 0<=cost['calls']<public['budget']['calls']
            and 0<=cost['seconds']<public['budget']['seconds'],'共同计划预算不足或字段错误')
    require(compatible_pose(pose,plan['initial_pose_ref'],public['tolerances']),'共同计划起点不一致')
    require(plan['known_dialogue']==public.get('dialogue',[]),'澄清答复不一致')
    _,stages,conditions=normalized(catalog,plan['proposal'],[public['instruction'],*(
        x['answer'] for x in plan['known_dialogue'])],public['authority'].get('reading_stops'))
    expected=snapshot(plan['source_run_or_planning_id'],public,plan['proposal'],stages,conditions,cost,
                      plan['initial_pose_ref'],plan['known_dialogue'])
    expected['plan_id']=plan['plan_id']
    require(expected==plan and plan['plan_id'] and plan['source_run_or_planning_id'],
            '计划字段、摘要、地图或版本不一致')
    return dict(calls=public['budget']['calls']-cost['calls'],seconds=public['budget']['seconds']-cost['seconds'])
