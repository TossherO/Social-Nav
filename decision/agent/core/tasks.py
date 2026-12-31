"""Ordered navigation requirements and evidence; never dispatches tool calls."""
import copy
import math
import re
import unicodedata
import numpy as np
from navigation.planning.regions import inside, distance_to_region
from navigation.control.tracking import load_config
from perception.environment.context import fingerprint
from ..passage_site import NORTH_DOOR_ID, RIDGE_ID, RAMP_ID, passage_sites, transit_ramp
from ..tools.framework import GOAL_VALIDATOR, REGISTRATION_GOAL_VALIDATOR
from .elevator_links import LIVE_ELEVATOR_DEPARTURES

DEFAULT_NEARBY_STOP_DISTANCE_M = .75
EXACT_POINT_TOLERANCE_M = 1e-6
ELEVATOR_WAITING_GOAL_ID = 'elevator-waiting-area'
LEGACY_PASSAGE_WAITING_GOAL_IDS = {NORTH_DOOR_ID: 'north-door-waiting-area'}


def review_allows_adjustment(requirement, result):
    """An inconclusive view can justify another viewpoint for a reference target."""
    return (result in ('not_satisfied', 'partly_satisfied') or
            result == 'unknown' and requirement.get('kind') == 'reference')


def _system_goal_id_matches(goal_id, base_id):
    return goal_id == base_id or (goal_id.startswith(base_id+'-') and goal_id[len(base_id)+1:].isdigit())


def _verify_dining_passage(goals, initial_floor):
    """Check each explicitly registered north door–junction 1–cafeteria leg in either direction."""
    previous = None
    junction = ridge = False
    for goal in goals:
        requirement = goal['requirement']
        stage = requirement.get('stage_type')
        if requirement.get('floor_id', initial_floor) != 'floor1' or stage == 'elevator':
            previous = None
            junction = ridge = False
            continue
        target = requirement['target_id']
        if (stage == 'assisted_passage' and target == RIDGE_ID or
                (requirement.get('follow_passage') or {}).get('target_id') == RIDGE_ID):
            ridge = True
        elif target in (NORTH_DOOR_ID, RIDGE_ID) and stage != 'assisted_passage':
            continue
        for site in (target, *requirement.get('checkpoints', [])):
            if site == 'a-04-1':
                junction = True
            elif site in (NORTH_DOOR_ID, 'p-02-3'):
                if previous is not None and site != previous and junction and not ridge:
                    raise ValueError('经路口1连接北门与食堂的路线缺少地面凸起人工通行阶段')
                previous = site
                junction = ridge = False


def user_quoted(quote, messages):
    return bool(quote and quote.strip()) and any(quote in message for message in messages)


def _explicit_follow_passage(quote, messages):
    if not user_quoted(quote, messages):
        return False
    clause = ''.join(unicodedata.normalize('NFKC', quote).lower().split())
    site = re.search(r'路口[1一](?!\d)|[1一]号路口|护线槽|a-06|junction1(?!\d)|cableprotector', clause)
    if site is None:
        return False
    if re.search(r'不(?:要|再|用|必)(?:过|穿越|跟|继续)|别(?:过|跟|继续)|停止跟|结束跟|改(?:为)?跟|换(?:个|一个)?人|'
                 r'另[一1]?(?:个|位|名)人|别人|其他人|someoneelse|anotherperson|stopfollowing|donotcross', clause):
        return False
    crossing = r'过|穿越|cross|through'
    span = r'[^。！？!?；;，,]{0,16}'
    after_site = clause[site.end():]
    if not re.search(fr'(?:{crossing}){span}$', clause[:site.start()]):
        match = re.match(fr'{span}(?:{crossing})', after_site)
        if match is None:
            return False
        after_site = after_site[match.end():]
    # Continuation can omit the person or refer back to the original person.
    # A new descriptive target requires a separate follow stage.
    return bool(re.search(
        r'(?:继续|接着|接续|恢复)(?:自动|直接)?跟(?:随|着)?'
        r'(?=$|[，。！？；,.!?;]|他|她|同一|这个|那个人|该人|原|之前|先前|刚才|已选|到|去|直到|直至|前往)|'
        r'(?:continue|resume)(?:to)?follow(?:ing)?(?=$|[,.!?;]|him|her|them|thesame)|'
        r'keepfollowing(?=$|[,.!?;]|him|her|them|thesame)', after_site))


def next_unfinished_goal(goals):
    return next((goal for goal in goals if goal['status'] not in ('completed','skipped')), None)


def normalize_registration(goal):
    """Normalize model goals once. Reused plans already contain internal requirements."""
    if 'stage' not in goal:
        return copy.deepcopy(goal)
    REGISTRATION_GOAL_VALIDATOR.validate(goal)
    stage=goal['stage']
    navigation=stage in ('point','region','reference','route','sequence')
    target=goal.get('target',{})
    if not navigation and stage != 'assisted_passage' and target:
        raise ValueError('A skill stage cannot supply a navigation target')
    if stage=='sequence':
        if set(target)!={'checkpoints'}:
            raise ValueError('Sequence target requires only ordered checkpoints')
    elif stage=='point':
        if set(target) not in ({'id'},{'position'}):
            raise ValueError('Point target requires exactly one annotation ID or user-specified position')
    elif stage=='region':
        if set(target)!={'id'}:
            raise ValueError('Region target requires one annotated region ID')
    elif stage in ('reference','route'):
        if set(target)-{'id'}:
            raise ValueError('Reference or route target may contain only an annotation ID')
    elif stage == 'assisted_passage':
        if set(target) != {'id'}:
            raise ValueError('Assisted passage requires only a registered passage target ID')
    result=dict(goal_id=goal['goal_id'],kind=stage if navigation else 'skill',
                target_id=target.get('id',''),description=goal['description'])
    if not navigation:result['stage_type']=stage
    for key in ('position','checkpoints'):
        if key in target:result[key]=copy.deepcopy(target[key])
    for key in ('floor_id','to_floor','exit_side','follow_passage','follow_until_door','person_source_goal_id','table_id','monitor','execution_notes'):
        if key in goal:result[key]=copy.deepcopy(goal[key])
    conditions=goal.get('conditions',{})
    for key in ('initial_yaw','required_yaw','facing','max_distance_m','nearby_stop','robot_inside_region_id','target_stopped','target_seated','wait_after'):
        if key in conditions:result[key]=copy.deepcopy(conditions[key])
    for item in conditions.get('visual',[]):
        key='semantic_conditions' if item['priority']=='required' else 'visual_preferences'
        result.setdefault(key,[]).append(item['description'])
        if len(result[key])>8:
            raise ValueError('At most eight visual conditions are supported per priority')
    return result


def angle_error(a, b):
    return abs(math.atan2(math.sin(a-b), math.cos(a-b)))


def goal_requires_heading(requirement, *, visual_adjustment=False):
    return (requirement.get('stage_type')=='seating' or
            TaskGoals.heading_field(requirement, visual_adjustment=visual_adjustment) in requirement or
            any(requirement.get(key) for key in ('facing','semantic_conditions','visual_preferences')))


class TaskGoals:
    visual_adjustment_limit = 2

    @staticmethod
    def monitor_for(requirement):
        if requirement.get('target_seated'):
            monitor = dict(requirement.get('monitor',{}))
            region = requirement.get('robot_inside_region_id')
            if region:
                monitor.setdefault('continuous_region_id',region)
            if monitor.get('continuous_region_id'):
                monitor.setdefault('review_mode','after_result')
            else:
                monitor.setdefault('interval_s',5.)
            return monitor
        if 'monitor' in requirement:
            return requirement['monitor']
        interval={'follow':15.,'elevator':5.}.get(requirement.get('stage_type'))
        return {} if interval is None else dict(interval_s=interval)

    def execution_plan(self):
        plans=[]
        for goal in self.goals:
            req=goal['requirement']
            stage=req.get('stage_type','navigation')
            if stage=='navigation':
                tools=['navigate_route' if req['kind'] in ('route','sequence') else 'navigate']
                tools.append('cancel_navigation')
                if req['kind'] in ('point','region','reference') and (req.get('semantic_conditions') or req.get('visual_preferences')):
                    tools.append('record_monitor_review')
            elif stage=='elevator':
                tools=['record_elevator_observation','restart_map_localization']
            elif stage=='observation':
                tools=['observe_scene']
                if any(g['requirement'].get('person_source_goal_id') == req['goal_id'] for g in self.goals):
                    tools.append('select_follow_target')
            elif stage=='follow':
                tools=['start_local_task'] if req.get('person_source_goal_id') else ['select_follow_target','start_local_task']
            elif stage=='assisted_passage':
                tools=[]
            else:
                tools=['start_local_task']
            if stage != 'assisted_passage':
                tools.append('complete_subtask')
            plan=dict(req,stage_type=stage,execution_tools=tools,monitor=self.monitor_for(req))
            if goal.get('elevator_departure_for'):
                plan['source']='system_elevator_waiting_area'
            if goal.get('assisted_passage_for'):
                plan['assisted_passage_for']=goal['assisted_passage_for']
            plans.append(plan)
        return plans

    def __init__(self, catalog, *, floor_catalogs=None, live_elevator=False, assisted_passage_enabled=True,
                 follow_passage_enabled=False):
        self.catalog = catalog
        self.floor_catalogs = dict(floor_catalogs or {catalog.value.get('floor_id'):catalog})
        self.live_elevator = live_elevator
        self.assisted_passage_enabled = assisted_passage_enabled
        self.follow_passage_enabled = follow_passage_enabled
        if self.floor_catalogs.get(catalog.value.get('floor_id')) is not catalog:
            raise ValueError('Current catalog must be registered under its floor identity')
        if any(floor!=item.value.get('floor_id') for floor,item in self.floor_catalogs.items()):
            raise ValueError('Floor catalog identity does not match its registration')
        self.goals = []
        self.settings = load_config()
        # Task-level interpretation is shared across execution modes. The
        # navigation controller keeps its own independent arrival tolerance.
        self.settings['goal_position_tolerance_m'] = .20

    def record(self, goals, *, user_messages=()):
        self.catalog.require_complete()
        if self.goals:
            raise ValueError('Task requirements already recorded; replace the instruction before changing them')
        if not isinstance(goals, list) or not 1 <= len(goals) <= 32:
            raise ValueError('Use one to sixteen ordered requirements')
        normalized=[]
        for index,goal in enumerate(goals):
            try:normalized.append(normalize_registration(goal))
            except (ValueError,KeyError,TypeError) as error:
                raise ValueError(f'goals[{index}]: {error}') from error
        ids = set()
        active_floor=self.catalog.value.get('floor_id')
        for index,goal in enumerate(normalized):
            try:
                active_floor=self._validate_requirement(goal,active_floor,ids)
                if 'person_source_goal_id' in goal and (goal.get('stage_type') != 'follow' or not any(
                        g['goal_id'] == goal['person_source_goal_id'] and g.get('stage_type') == 'observation'
                        for g in normalized[:index])):
                    raise ValueError('person_source_goal_id 必须引用此前保存人物的 observation 阶段')
                if 'wait_after' in goal and not user_quoted(goal['wait_after'],user_messages):
                    raise ValueError('wait_after must quote an explicit wait instruction from the user')
                if 'nearby_stop' in goal and not user_quoted(goal['nearby_stop']['instruction_quote'],user_messages):
                    raise ValueError('nearby_stop must quote an explicit nearby parking permission from the user')
                if 'follow_passage' in goal and not _explicit_follow_passage(
                        goal['follow_passage']['instruction_quote'], user_messages):
                    raise ValueError('follow_passage requires a verbatim user instruction to follow through the junction 1 passage')
            except ValueError as error:
                raise ValueError(f'goals[{index}]: {error}') from error
        registered = []
        imported_approaches = 0
        for goal in normalized:
            source = goal.get('floor_id')
            region = LIVE_ELEVATOR_DEPARTURES.get((source, goal.get('to_floor')))
            if goal.get('stage_type') == 'elevator' and region is not None:
                approach = dict(kind='region',target_id=region,floor_id=source,description='乘梯前到来源楼层电梯等候区停稳')
                previous = registered[-1]['requirement'] if registered else {}
                previous_id = previous.get('goal_id','')
                canonical_id = _system_goal_id_matches(previous_id, ELEVATOR_WAITING_GOAL_ID)
                if canonical_id and previous == dict(approach,goal_id=previous_id):
                    # Imported canonical plans already contain this system stage.
                    imported_approaches += 1
                    if self.live_elevator:
                        registered[-1]['elevator_departure_for'] = goal['goal_id']
                elif self.live_elevator and ((previous.get('floor_id'),previous.get('kind'),previous.get('target_id')) !=
                                             (source,'region',region)):
                    approach_id = ELEVATOR_WAITING_GOAL_ID
                    suffix = 2
                    while approach_id in ids:
                        approach_id = f'{ELEVATOR_WAITING_GOAL_ID}-{suffix}'
                        suffix += 1
                    ids.add(approach_id)
                    registered.append(dict(self._pending(dict(approach,goal_id=approach_id)),
                                           elevator_departure_for=goal['goal_id']))
            if goal.get('stage_type') == 'assisted_passage':
                floor = goal.get('floor_id', self.catalog.value.get('floor_id'))
                site = passage_sites(self.floor_catalogs[floor])[goal['target_id']]
                base_id = f'{site.target_id}-waiting-area'
                legacy_id = LEGACY_PASSAGE_WAITING_GOAL_IDS.get(site.target_id)
                approach = dict(kind='reference', target_id=site.target_id, floor_id=floor,
                                description=f'在{site.name}当前一侧的安全等候位置停稳，准备人工通行')
                previous = registered[-1]['requirement'] if registered else {}
                previous_id = previous.get('goal_id', '')
                canonical_id = (_system_goal_id_matches(previous_id, base_id) or
                                legacy_id is not None and _system_goal_id_matches(previous_id, legacy_id))
                if canonical_id and previous == dict(approach, goal_id=previous_id):
                    imported_approaches += 1
                    registered[-1]['assisted_passage_for'] = goal['goal_id']
                else:
                    approach_id = base_id
                    suffix = 2
                    while approach_id in ids:
                        approach_id = f'{base_id}-{suffix}'
                        suffix += 1
                    ids.add(approach_id)
                    registered.append(dict(self._pending(dict(approach, goal_id=approach_id)),
                                           assisted_passage_for=goal['goal_id']))
            registered.append(self._pending(goal))
        if len(normalized) - imported_approaches > 16:
            raise ValueError('Use one to sixteen ordered requirements')
        for index, entry in enumerate(registered):
            req = entry['requirement']
            if req.get('target_seated'):
                following = registered[index+1]['requirement'] if index+1 < len(registered) else {}
                if (req.get('stage_type')!='follow' or req.get('target_stopped') or req.get('follow_until_door')
                        or following.get('stage_type')!='seating' or following.get('table_id')):
                    raise ValueError('target_seated 要求跟随后紧接未指定 table_id 的停靠任务，不能同时登记 target_stopped')
            if 'follow_until_door' not in req:
                continue
            quote = req['follow_until_door']
            if (req.get('stage_type') != 'follow' or not user_quoted(quote, user_messages)
                    or not re.search(r'跟[^。；]*北门|follow.*north (?:door|gate)', quote, re.I)
                    or any(key in req for key in ('follow_passage','wait_after','semantic_conditions',
                                                  'robot_inside_region_id','target_stopped','visual_preferences','monitor'))
                    or index+1 >= len(registered) or not registered[index+1].get('assisted_passage_for')
                    or registered[index+1]['requirement']['target_id'] != NORTH_DOOR_ID):
                raise ValueError('follow_until_door 仅限跟随到北门即结束，下一项须为北门人工通行，不能附加其他结束条件')
        floor1 = self.floor_catalogs.get('floor1')
        if floor1 is not None and RIDGE_ID in passage_sites(floor1):
            _verify_dining_passage(registered, self.catalog.value.get('floor_id'))
        self.goals = registered
        return self.snapshot()

    @staticmethod
    def _pending(requirement):
        return dict(requirement=copy.deepcopy(requirement), binding=fingerprint(requirement),
                    status='pending', selected=None, completion=None)

    def _validate_requirement(self,goal,active_floor,ids):
        GOAL_VALIDATOR.validate(goal)
        if goal['goal_id'] in ids:
            raise ValueError('Duplicate task goal identity')
        ids.add(goal['goal_id'])
        if len(self.floor_catalogs)>1 and 'floor_id' not in goal:
            raise ValueError('Cross-floor task stages require explicit floor identities')
        floor=goal.get('floor_id',active_floor)
        if floor!=active_floor or floor not in self.floor_catalogs:
            raise ValueError('Task stage must follow the current floor and known transitions')
        catalog=self.floor_catalogs[floor]
        catalog.require_complete()
        regions = goal.get('monitor',{}).get('region_ids',[])
        if len(set(regions)) != len(regions) or any(region not in catalog.regions for region in regions):
            raise ValueError(f"Goal {goal['goal_id']} monitor.region_ids must identify distinct regions on its floor")
        monitor=goal.get('monitor',{})
        if ('continuous_region_id' in monitor) != ('review_mode' in monitor):
            raise ValueError('Continuous regional review requires both continuous_region_id and review_mode')
        if monitor.get('continuous_region_id') is not None and monitor['continuous_region_id'] not in catalog.regions:
            raise ValueError('Continuous review requires a region on the current floor')
        if goal.get('stage_type')=='elevator' and set(goal.get('monitor',{}))-{'focus','interval_s'}:
            raise ValueError('Elevator monitoring supports independent frame events and interval_s while localization is paused')
        target = goal['target_id']
        sites = passage_sites(catalog)
        if transit_ramp(catalog) and (goal.get('robot_inside_region_id') == RAMP_ID or
                goal['kind'] == 'region' and target == RAMP_ID or
                goal['kind'] == 'sequence' and goal.get('checkpoints', [])[-1:] == [RAMP_ID]):
            raise ValueError('坡道只能途经，请把坡道与下一处平地合为一个 sequence，禁止在坡道上结束阶段')
        if 'follow_passage' in goal and (not self.follow_passage_enabled or RIDGE_ID not in sites):
            raise ValueError('follow_passage requires live OSNet following at the mapped junction 1 passage')
        if 'table_id' in goal:
            if goal.get('stage_type') != 'seating':
                raise ValueError('table_id is only available for a seating stage')
            if goal['table_id'] not in catalog.places:
                raise ValueError('seating_table_not_annotated')
        if goal['kind'] != 'skill' and goal.get('stage_type', 'navigation') != 'navigation':
            raise ValueError('Non-navigation stage types require kind=skill')
        if goal['kind'] == 'skill':
            stage = goal.get('stage_type')
            if ((stage != 'assisted_passage' and target) or
                    stage not in ('follow', 'observation', 'seating', 'elevator', 'assisted_passage') or
                    any(key in goal for key in ('position', 'required_yaw', 'facing',
                                                'max_distance_m', 'checkpoints'))):
                raise ValueError('A skill stage requires its stage_type and an empty target, without navigation geometry')
            if stage == 'assisted_passage':
                if not self.assisted_passage_enabled or target not in sites:
                    raise ValueError('Assisted passage requires a registered site on the official stitched map and a live or manual session')
                if goal.get('exit_side') is not None and goal['exit_side'] not in sites[target].exit_sides:
                    raise ValueError('The requested exit side is not defined for this passage')
                if any(key in goal for key in ('semantic_conditions', 'visual_preferences', 'robot_inside_region_id')):
                    raise ValueError('Use a separate task stage for conditions after assisted passage')
            if stage == 'elevator':
                destination=goal.get('to_floor')
                if len(self.floor_catalogs)<2 or destination not in self.floor_catalogs or destination==floor:
                    raise ValueError('Elevator transition requires a different registered destination floor')
                if self.live_elevator:
                    region = LIVE_ELEVATOR_DEPARTURES.get((floor, destination))
                    if region is None:
                        raise ValueError('This elevator direction is unavailable in live execution')
                    if region not in catalog.regions:
                        raise ValueError('Live elevator departure requires the annotated source waiting area')
                if goal.get('semantic_conditions') or goal.get('visual_preferences'):
                    raise ValueError('Record additional visual requirements as a separate task stage')
            elif 'to_floor' in goal:
                raise ValueError('Only an elevator stage may name a destination floor')
        elif goal['kind'] == 'region':
            if target not in catalog.regions or 'position' in goal:
                raise ValueError('Region requirements use an annotated region, not a selected position')
        elif goal['kind'] == 'route':
            if 'circuit' in goal and target not in catalog.regions:
                raise ValueError('A circuit needs the annotated region it surrounds')
            if 'position' in goal or target and target not in catalog.regions and target not in catalog.places:
                raise ValueError('Route reference must be a known annotation or empty')
        elif goal['kind'] == 'sequence':
            if target or 'position' in goal or not goal.get('checkpoints'):
                raise ValueError('Sequence uses ordered annotated checkpoints and an empty target')
            if not isinstance(goal['checkpoints'][-1],str):
                raise ValueError('A sequence must end at one specified destination')
            for checkpoint in goal['checkpoints']:
                for ident in ([checkpoint] if isinstance(checkpoint,str) else checkpoint['any_of']):
                    if ident not in catalog.regions and (ident not in catalog.places or
                            catalog.places[ident].get('pose') is None):
                        raise ValueError('Sequence checkpoint is not bound in this map')
        elif goal['kind'] == 'reference':
            if 'position' in goal:
                raise ValueError('Reference requirements do not fix the selected position')
            if target and target not in catalog.regions and (target not in catalog.places or
                    catalog.places[target].get('pose') is None):
                raise ValueError('Reference is not bound in this map')
            if not target and not goal.get('semantic_conditions') and not goal.get('visual_preferences'):
                raise ValueError('An unnamed reference needs an observable original task condition or visual preference')
            if 'max_distance_m' in goal and not target:
                raise ValueError('A geometric distance needs an annotated reference')
        elif target:
            if target not in catalog.places or catalog.places[target].get('pose') is None:
                raise ValueError('Point is not bound in this map')
            if 'position' in goal and not np.allclose(goal['position'], catalog.places[target]['pose'][:2], atol=1e-9):
                raise ValueError('Explicit position contradicts the named point')
        elif 'position' not in goal:
            raise ValueError('An unnamed point requires a user-specified position')
        if goal['kind'] in ('point', 'region', 'route') and target in sites:
            raise ValueError('Use reference for stopping near a passage and assisted_passage for crossing it')
        if goal['kind'] == 'sequence' and any(
                sites.keys() & set(checkpoint['any_of'] if isinstance(checkpoint, dict) else (checkpoint,))
                for checkpoint in goal['checkpoints']):
            raise ValueError('Split assisted passage from the navigation sequence and preserve the remaining ordered destinations')
        if goal.get('checkpoints') and goal['kind'] != 'sequence':
            raise ValueError('Checkpoints apply only to sequences')
        if 'max_distance_m' in goal and goal['kind'] != 'reference':
            raise ValueError('Distance applies only to references')
        if 'nearby_stop' in goal and goal['kind'] != 'point':
            raise ValueError('Nearby parking permission applies only to a point')
        if 'initial_yaw' in goal and goal['kind'] != 'point':
            raise ValueError('Initial yaw applies only to a point')
        if goal.get('facing') and goal['facing'] not in catalog.regions and (goal['facing'] not in catalog.places or
                                   catalog.places[goal['facing']].get('pose') is None):
            raise ValueError('Facing condition needs a bound annotated point or region')
        if goal['kind']!='skill' and 'to_floor' in goal:
            raise ValueError('Only an elevator stage may name a destination floor')
        completion_floor = goal.get('to_floor', floor)
        if 'target_stopped' in goal and goal.get('stage_type')!='follow':
            raise ValueError('target_stopped requires a follow stage')
        region_id = goal.get('robot_inside_region_id')
        if region_id is not None and region_id not in self.floor_catalogs[completion_floor].regions:
            raise ValueError(f'Completion region {region_id!r} does not exist on floor {completion_floor!r}')
        values = [*goal.get('position', []), self.nearby_stop_distance(goal),
                  *(goal[key] for key in ('initial_yaw','required_yaw','max_distance_m') if key in goal)]
        if not all(math.isfinite(v) for v in values):
            raise ValueError('Requirements must be finite')
        if ('initial_yaw' in goal and 'required_yaw' in goal and
                angle_error(goal['initial_yaw'],goal['required_yaw'])>self.settings['goal_yaw_tolerance_rad'] and
                not (goal.get('semantic_conditions') or goal.get('visual_preferences'))):
            raise ValueError('Use separate stages for different initial and final yaws without visual adjustment')
        return completion_floor

    def current(self, goal_id):
        current = next_unfinished_goal(self.goals)
        if current is None or current['requirement']['goal_id'] != goal_id:
            raise ValueError('Only the next uncompleted task goal can be selected or checked')
        floor=current['requirement'].get('floor_id')
        if current.get('destination_localization'):
            floor=current['requirement']['to_floor']
        if floor is not None and floor!=self.catalog.value.get('floor_id'):
            raise ValueError('Current task stage belongs to another floor')
        return current

    def point_xy(self, requirement):
        target_id = requirement['target_id']
        return self.catalog.places[target_id]['pose'][:2] if target_id else requirement['position']

    @staticmethod
    def nearby_stop_distance(requirement):
        permission = requirement.get('nearby_stop')
        return permission.get('max_distance_m',DEFAULT_NEARBY_STOP_DISTANCE_M) if permission else 0.

    def visual_adjustment_state(self, goal):
        review = goal.get('visual_review')
        selected = goal.get('selected') or {}
        adjustments = goal.get('visual_adjustments',[])
        current_review = review if review and review['handle']==selected.get('handle') else None
        return dict(remaining=max(0,self.visual_adjustment_limit-len(adjustments)),
                    tried_poses=copy.deepcopy(goal.get('visual_tried_poses',[])),
                    review=copy.deepcopy(current_review))

    @staticmethod
    def heading_field(requirement, *, visual_adjustment=False):
        if 'initial_yaw' in requirement and not visual_adjustment:
            return 'initial_yaw'
        return 'required_yaw'

    def yaw_met(self, pose, yaw):
        return len(pose)==3 and angle_error(pose[2],yaw)<=self.settings['goal_yaw_tolerance_rad']

    def geometry(self, requirement, pose, selected=None):
        if np.shape(pose) not in ((2,),(3,)) or not np.isfinite(pose).all():
            raise ValueError('Expected a finite base_link XY or XY/yaw goal')
        if requirement['kind'] == 'point':
            distance = math.dist(pose[:2],self.point_xy(requirement))
            position_met = distance <= self.settings['goal_position_tolerance_m']
            if selected and selected.get('nearby_stop'):
                position_met = distance <= self.nearby_stop_distance(requirement)
        elif requirement['kind']=='region':
            position_met = inside(pose[:2], self.catalog.regions[requirement['target_id']]['polygon'])
        elif requirement['kind']=='route':
            position_met = True
        elif requirement['kind']=='sequence':
            position_met = self.checkpoint_met(requirement['checkpoints'][-1],pose[:2])
        else:
            # This requirement supplies semantic context, not an implicit radius
            # or an assertion that the chosen coordinate satisfies the task.
            position_met = True
            if 'max_distance_m' in requirement:
                target = requirement['target_id']
                distance = (distance_to_region(pose[:2],self.catalog.regions[target]['polygon']) if target in self.catalog.regions else
                            float(np.linalg.norm(np.asarray(pose[:2])-self.catalog.places[target]['pose'][:2])))
                position_met = distance <= requirement['max_distance_m']
        heading = self.heading_field(requirement, visual_adjustment=bool(selected and selected.get('initial_yaw_released')))
        yaw_met = heading not in requirement or self.yaw_met(pose,requirement[heading])
        # A named object or area can be behind a wall. Its center alone does
        # not define the direction the user means at this particular pose.
        facing_met = None if requirement.get('facing') else True
        return dict(position_met=bool(position_met), facing_met=facing_met, **{f'{heading}_met':bool(yaw_met)})

    def checkpoint_met(self, checkpoint, point):
        if isinstance(checkpoint,dict):
            return any(self.checkpoint_met(ident,point) for ident in checkpoint['any_of'])
        if checkpoint in self.catalog.regions:
            return inside(point,self.catalog.regions[checkpoint]['polygon'])
        return float(np.linalg.norm(np.asarray(point)-self.catalog.places[checkpoint]['pose'][:2])) <= self.settings['goal_position_tolerance_m']

    def select(self, goal_id, pose, orientation_source, view_id, *, nearby_stop=None, visual_adjustment=False):
        self.catalog.require_complete()
        current = self.current(goal_id)
        if current['requirement'].get('stage_type', 'navigation') != 'navigation':
            return dict(status='refused', reason='stage_skill_not_available',
                        stage_type=current['requirement']['stage_type'])
        requirement = current['requirement']
        selection = dict(nearby_stop=nearby_stop, initial_yaw_released=visual_adjustment)
        checks = self.geometry(requirement, pose, selection)
        if any(value is False for value in checks.values()):
            return dict(status='refused', reason='selected_pose_violates_task_requirement', checks=checks)
        allowed = self.orientation_sources(requirement, visual_adjustment=visual_adjustment)
        if len(pose)==3 and orientation_source not in allowed:
            return dict(status='refused',reason='orientation_source_disagrees_with_registered_requirement',
                        allowed_orientation_sources=allowed)
        selected = dict(goal_id=goal_id, task_goal_binding=current['binding'],
                        place_id=current['requirement']['target_id'] or goal_id, pose=list(pose),
                        reference='base_link', frame_id=self.catalog.value['frame_id'],
                        orientation_source=orientation_source, view_id=view_id,
                        requirement=copy.deepcopy(current['requirement']))
        if nearby_stop:
            selected['nearby_stop'] = nearby_stop
        if visual_adjustment and 'initial_yaw' in requirement:
            selected['initial_yaw_released'] = True
        current['selected'] = copy.deepcopy(selected)
        return dict(status='selected', destination=selected)

    @staticmethod
    def orientation_sources(requirement, *, visual_adjustment=False):
        heading = TaskGoals.heading_field(requirement, visual_adjustment=visual_adjustment)
        return ['user'] if heading in requirement else ['semantic','autonomous']

    def complete(self, goal_id, proof, checks, semantic):
        current = self.current(goal_id)
        current.update(status='completed', completion=dict(proof=copy.deepcopy(proof),
                       checks=copy.deepcopy(checks), semantic=copy.deepcopy(semantic)))

    def skip(self, goal_id):
        current = self.current(goal_id)
        current.update(status='skipped', skip=dict(source='operator', reason='operator_skipped_subtask'))

    def snapshot(self):
        return copy.deepcopy(self.goals)

    def finished(self):
        return bool(self.goals) and all(g['status'] == 'completed' for g in self.goals)

    def resolved(self):
        return bool(self.goals) and all(g['status'] in ('completed','skipped') for g in self.goals)
