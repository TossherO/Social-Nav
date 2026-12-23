"""Configuration, immutable geometry inputs, and explicit request references."""
import copy
from pathlib import Path
import numpy as np
import yaml
from perception.environment.scene import SceneInputs
from perception.environment.storage import StaticEnvironmentMap
from perception.detection_tracking.inference.geometry import validate_transform
from .backend import DEFAULT_COMFORT_CLEARANCE_M, DEFAULT_COMFORT_CLEARANCE_WEIGHT, ROOT
from .map_keepout import SEGMENT_FIELDS, request_segments
from .people import DEFAULT_COMFORT


PLANNING_CONFIG_PATH = Path(__file__).with_name('configs') / 'planning.yaml'


def load_config(path=None):
    cfg = yaml.safe_load(Path(path or PLANNING_CONFIG_PATH).read_text())
    cfg.pop('reference', None)
    from .motion import load_motion_config, planning_motion_constraints
    motion=load_motion_config()
    cfg['motion_constraints']=planning_motion_constraints(motion)
    cfg.setdefault('conditional_obstacle_cost',60)
    if type(cfg['conditional_obstacle_cost']) is not int or not 1<=cfg['conditional_obstacle_cost']<=180:
        raise ValueError('Conditional obstacle cost must be an integer in [1,180]')
    if cfg['algorithm'] not in ('dijkstra', 'astar', 'hybrid_astar'):
        raise ValueError('Unknown search algorithm')
    if cfg.get('search_geometry') not in ('circle','footprint'):
        raise ValueError('Unknown search geometry')
    if not np.isfinite(cfg['clearance_cost_gain']) or not 0<=cfg['clearance_cost_gain']<=1:
        raise ValueError('Clearance cost gain must be in [0,1]')
    pose=cfg['pose_search']
    pose.setdefault('cache_heuristic',True)
    pose.pop('reverse_penalty',None)
    pose.setdefault('comfort_clearance_m',DEFAULT_COMFORT_CLEARANCE_M)
    pose.setdefault('comfort_clearance_weight',DEFAULT_COMFORT_CLEARANCE_WEIGHT)
    if type(pose['cache_heuristic']) is not bool:raise ValueError('Invalid heuristic cache policy')
    if (type(pose['enabled']) is not bool or type(pose['max_states']) is not int or not 1<=pose['max_states']<=600000
            or any(type(pose[key]) not in (int,float) or not np.isfinite(pose[key]) or pose[key]<0
                   for key in ('turn_weight','comfort_clearance_m','comfort_clearance_weight'))
            or pose['comfort_clearance_m']==0):
        raise ValueError('Invalid footprint-state search configuration')
    if (type(pose['max_expansions']) is not int or not 1<=pose['max_expansions']<=pose['max_states'] or
            not np.isfinite(pose['max_search_s']) or not 0<pose['max_search_s']<=5 or
            not np.isfinite(pose['goal_approach_straight_m']) or not 0<=pose['goal_approach_straight_m']<=2 or
            not np.isfinite(pose['radius_margin_m']) or not 0<=pose['radius_margin_m']<=1):
        raise ValueError('Invalid curvature-search budget')
    if any(not np.isfinite(pose[k]) or not 0<pose[k]<=1 for k in ('state_resolution_m','local_state_resolution_m')):
        raise ValueError('Invalid search-state resolution')
    local=cfg['local_replanning']
    route=cfg.get('route_goals')
    if route is not None:
        if (type(route['max_candidates']) is not int or not 1<=route['max_candidates']<=8 or
                any(type(route[k]) not in (int,float) or not np.isfinite(route[k]) or route[k]<=0
                    for k in ('step_m','max_detour_ratio','max_detour_extra_m'))):
            raise ValueError('Invalid bounded route-goal selection')
    if (type(local['enabled']) is not bool or type(local['reuse_free_reference']) is not bool or not np.isfinite(local['lookahead_m'])
            or not 0<local['lookahead_m']<=5.):
        raise ValueError('Local replanning needs a finite lookahead in (0,5] metres')
    margin = cfg['safety_margin_m']
    if type(margin) not in (int,float) or not np.isfinite(margin) or margin<0:
        raise ValueError('Invalid safety_margin_m')
    for key in ('clearance_cost_scale_m', 'max_geometry_age_s', 'max_association_age_s'):
        if not np.isfinite(cfg[key]) or cfg[key] <= 0: raise ValueError('Invalid '+key)
    for key in ('max_cells', 'max_path_samples'):
        if type(cfg[key]) is not int or cfg[key] <= 0: raise ValueError('Invalid '+key)
    if cfg['max_cells'] > 4000000: raise ValueError('Native grid budget is four million cells')
    if path is not None:
        defaults=yaml.safe_load(PLANNING_CONFIG_PATH.read_text())
        overrides=cfg.get('people',{})
        if not isinstance(overrides,dict):raise ValueError('Invalid people configuration')
        cfg['people']={key:overrides.get(key,value) for key,value in defaults['people'].items()}
    people=cfg['people']
    if people.get('prediction_model')!='deterministic':
        raise ValueError('Unknown people prediction model')
    comfort=people.setdefault('comfort',DEFAULT_COMFORT)
    if type(comfort) not in (int,float) or not 0.<=comfort<=1.:
        raise ValueError('People comfort must be in [0,1]')
    if type(people['required']) is not bool or type(people['max_tracks']) is not int or not 1<=people['max_tracks']<=128:
        raise ValueError('Invalid people prediction requirement or budget')
    if any(type(v) not in (int,float) or not np.isfinite(v) or v<=0
           for k,v in people.items() if k not in ('required','max_tracks','prediction_model','comfort')):
        raise ValueError('People prediction parameters must be positive and finite')
    if people.get('hard_horizon_s',people['horizon_s'])>people['horizon_s']:
        raise ValueError('People hard horizon exceeds the prediction horizon')
    for key in ('native_library', 'geometry_reference'):
        value = Path(cfg[key]).expanduser()
        cfg[key] = str(value if value.is_absolute() else ROOT/value)
    return cfg


def validate_grid(grid):
    m = grid.metadata; cells = grid.layers['occupancy']
    if (cells.ndim != 2 or list(cells.shape) != m['shape'] or not cells.size or
            not np.isfinite(m['resolution']) or m['resolution'] <= 0 or
            np.shape(m['origin_xy']) != (2,) or not np.isfinite(m['origin_xy']).all() or
            not m.get('frame_id') or not ((cells == -1) | (cells == 0) | (cells == 100)).all()):
        raise ValueError('Invalid environment grid')


def cell_of(grid, xy):
    return np.floor((np.asarray(xy)-grid.metadata['origin_xy'])/grid.metadata['resolution']).astype(int)


def navigation_grid(asset):
    return getattr(asset, 'navigation_snapshot', asset.snapshot)


def navigation_binding(asset):
    """Bind planning results to their working raster and keep the map identity separate."""
    if asset is None:return None
    from .map_keepout import asset_segment_records
    metadata=navigation_grid(asset).metadata
    binding=dict(window=getattr(asset,'navigation_window',None),frame_id=metadata['frame_id'],
                 resolution=metadata['resolution'],origin_xy=metadata['origin_xy'],shape=metadata['shape'])
    keepouts=asset_segment_records(asset)
    if keepouts:binding['map_keepout_segments']=keepouts
    parking = getattr(asset, 'parking_binding', None)
    if parking:
        binding['parking_binding'] = parking
    return binding


def outside(grid, xy, *, clearance=0.):
    metadata=grid.metadata
    origin=np.asarray(metadata['origin_xy'])
    end=origin+np.asarray(metadata['shape'][::-1])*metadata['resolution']
    xy=np.asarray(xy)
    # The crop origin and extent may reach a source grid line by different arithmetic.
    tolerance=4*np.spacing(np.maximum(np.abs(origin),np.abs(end)))
    return bool(((xy-clearance)<origin-tolerance).any() or ((xy+clearance)>=end-tolerance).any())


def association_status(scene, asset, config, *, now=None):
    r = scene.record; a = r['prior']; stamp = float(r['as_of'])
    if not a.get('valid'): return 'association_unavailable'
    if asset is None: return 'static_map_missing'
    m = asset.snapshot.metadata
    if a.get('map_id') != m.get('map_id') or a.get('map_frame') != m['frame_id']:
        return 'association_map_mismatch'
    if (a.get('local_session_id'), a.get('local_generation'), a.get('local_frame')) != (
            r['session_id'], r['generation'], r['frame_id']):
        return 'association_local_lifecycle_mismatch'
    measured = a.get('measurement_stamp_s')
    if (measured is None or not np.isfinite(measured) or a.get('stamp_s') != stamp or
            not 0 <= stamp-measured <= config['max_association_age_s'] or
            (now is not None and not 0 <= now-measured <= config['max_association_age_s'])):
        return 'association_future_or_stale'
    try: validate_transform(a['map_from_local'])
    except (KeyError, ValueError): return 'association_transform_invalid'
    return None


def scene_status(scene, now, clock_domain, config, *, check_navigation=True):
    r = scene.record
    if clock_domain != r['clock_domain']: return 'clock_domain_mismatch'
    if not np.isfinite(now) or not 0 <= now-r['as_of'] <= config['max_geometry_age_s']:
        return 'geometry_future_or_stale'
    loc = r['localization']; g = r['geometry']
    if loc['status'] != 'valid' or g['status'] != 'valid': return 'localization_or_geometry_invalid'
    if loc['stamp_s'] != r['as_of']: return 'pose_observation_mismatch'
    if (g['session_id'], g['generation'], g['frame_id']) != (r['session_id'], r['generation'], r['frame_id']):
        return 'geometry_lifecycle_mismatch'
    validate_transform(loc['world_from_lidar'])
    from perception.environment.navigation import navigation_geometry
    if check_navigation:
        try: navigation_geometry(scene, now=now)
        except ValueError as error: return str(error)
    return None


def ordered_route_issue(request):
    if 'route_waypoints' not in request:
        return None
    points=request['route_waypoints']
    goal=request.get('goal')
    if (request.get('mode')!='mapped' or request.get('completion_policy','goal')!='goal' or
            request.get('use_local_approach') is True or not isinstance(points,list) or not 2<=len(points)<=32 or
            any(not isinstance(point,list) or len(point)!=2 or
                any(type(value) not in (int,float) or not np.isfinite(value) for value in point)
                for point in points) or not isinstance(goal,(list,tuple)) or list(goal[:2])!=points[-1]):
        return 'invalid_route_waypoints'
    indices=request.get('route_checkpoint_indices',[])
    if (not isinstance(indices,list) or any(type(index) is not int or not 0<=index<len(points) for index in indices) or
            any(a>=b for a,b in zip(indices,indices[1:]))):
        return 'invalid_route_checkpoint_indices'
    return None


def same_association_lineage(previous, current):
    fields = ('map_id', 'map_frame', 'map_revision', 'association_session')
    return (isinstance(previous, dict) and isinstance(current, dict)
            and previous.get('valid') is True and current.get('valid') is True
            and all(previous.get(k) is not None and current.get(k) == previous[k] for k in fields)
            and type(previous.get('association_generation')) is int
            and type(current.get('association_generation')) is int
            and current['association_generation'] >= previous['association_generation'])


def _invalid_search(request):
    return 'manual_follow_search' in request and not (
        request['manual_follow_search'] is True and request.get('mode')=='mapped'
        and request.get('completion_policy')=='continuous' and request.get('goal_behavior')=='stop'
        and request.get('allow_follow_goal_adjustment') is False and len(request.get('goal',()))==3
        and request.get('task_id','').startswith('follow:'))


def _invalid_follow_face(request):
    if 'follow_face_distance_m' not in request:return False
    distance=request['follow_face_distance_m']
    return not (type(distance) in (float,int) and np.isfinite(distance) and distance>0 and
                (request.get('mode')=='local' or request.get('mode')=='mapped' and request.get('map_keepout_segments')) and
                request.get('completion_policy')=='continuous' and
                request.get('goal_behavior')=='stop' and request.get('allow_follow_goal_adjustment') is True and
                request.get('task_id','').startswith('follow:') and len(request.get('goal',()))==3)


def request_status(request,scene,now,clock):
    """Optional task-policy lifecycle and expiry; manual goals remain explicit."""
    r=scene.record
    if _invalid_search(request):return 'invalid_manual_follow_search'
    if _invalid_follow_face(request):return 'invalid_follow_face_distance'
    if request.get('completion_policy','goal') not in ('goal','continuous'):return 'invalid_completion_policy'
    if 'allow_follow_goal_adjustment' in request and (type(request['allow_follow_goal_adjustment']) is not bool or
            request.get('completion_policy')!='continuous'):
        return 'invalid_follow_goal_adjustment'
    issue=ordered_route_issue(request)
    if issue:return issue
    if 'route_waypoints' in request and 'route_context' in request:
        context=request['route_context']
        fields=('valid','map_id','map_frame','map_revision','association_session','association_generation')
        expected=dict(clock_domain=r['clock_domain'],local_identity=[r[k] for k in ('session_id','generation','frame_id')],
                      map_binding={key:r['prior'].get(key) for key in fields})
        # Dispatch still requires the exact observation. An owned live route
        # can resume on a verified newer association to the same map, while
        # its actual planner and safety packets still use the current scene.
        recovered = (clock == 'runtime_live' and 'route_after_stamp_s' in request and isinstance(context, dict) and
                     all(context.get(k) == expected[k] for k in ('clock_domain', 'local_identity')) and
                     same_association_lineage(context.get('map_binding') or {}, expected['map_binding']))
        if (context!=expected and not recovered) or not r['prior'].get('valid'):
            return 'route_context_unavailable'
    if 'route_waypoints' in request and 'route_after_stamp_s' in request:
        stamp=request['route_after_stamp_s']
        if type(stamp) not in (int,float) or not np.isfinite(stamp) or now<stamp:
            return 'route_dispatch_future_or_invalid'
    if 'follow_last_evidence_binding' in request:
        last=request['follow_last_evidence_binding']
        if (not isinstance(last,str) or not last or request['mode']!='mapped' or
                np.shape(request.get('goal')) not in ((2,), (3,)) or request.get('goal_behavior')!='stop' or
                request.get('completion_policy')!='goal'):
            return 'follow_last_position_request_invalid'
    if request.get('local_identity',[r[k] for k in ('session_id','generation','frame_id')])!=[r[k] for k in ('session_id','generation','frame_id')]:
        return 'request_localization_changed'
    if request.get('clock_domain',clock)!=clock:return 'request_clock_mismatch'
    if 'valid_until_s' in request:
        until=request['valid_until_s']
        if type(until) not in (int,float) or not np.isfinite(until) or now>until:return 'request_expired'
    return None


def goal_request(value, *, allow_local_approach=False):
    """Validate the wire envelope; the existing planner checks geometry and frames."""
    if not isinstance(value,dict):raise ValueError('Goal must be a JSON object')
    if 'use_local_approach' in value and (not allow_local_approach or value['use_local_approach'] is not True):
        raise ValueError('Local approach is reserved for manual previews')
    if 'map_keepout_circle' in value:
        if value.get('mode')!='mapped':
            raise ValueError('A map keepout circle requires a mapped goal')
        validate_map_keepout_circle(value['map_keepout_circle'])
    if any(field in value for field in SEGMENT_FIELDS):
        if value.get('mode')!='mapped':
            raise ValueError('Map keepout segments require a mapped goal')
        request_segments(value)
    if 'allow_follow_goal_adjustment' in value and (type(value['allow_follow_goal_adjustment']) is not bool or
            value.get('completion_policy')!='continuous'):
        raise ValueError('Follow goal adjustment requires a boolean and a continuous goal')
    for key in ('request_id','task_id','frame_id'):
        if not isinstance(value.get(key),str) or not value[key]:raise ValueError('Missing '+key)
    if type(value.get('goal_revision')) is not int or value['goal_revision']<0:raise ValueError('Invalid goal_revision')
    if value.get('mode') not in ('mapped','local') or value.get('target_reference')!='base_link':
        raise ValueError('Online goals require mapped/local mode and base_link reference')
    point=np.asarray(value.get('goal'),float)
    if point.shape not in ((2,),(3,)) or not np.isfinite(point).all():raise ValueError('Invalid goal')
    if 't3_parking' in value:
        proof = value['t3_parking']
        if (value['mode'] != 'mapped' or point.shape != (3,) or value.get('goal_behavior') != 'stop'
                or value.get('completion_policy','goal') != 'goal' or 'route_waypoints' in value
                or not isinstance(proof,dict) or set(proof) != {'selection','contacts'}
                or not isinstance(proof['selection'],str) or not proof['selection']
                or not isinstance(proof['contacts'],list) or len(proof['contacts']) > 128
                or any(np.shape(xy) != (2,) or not np.isfinite(xy).all() for xy in proof['contacts'])):
            raise ValueError('Invalid T3 parking proof')
    if _invalid_search(value):raise ValueError('Invalid manual follow search')
    if _invalid_follow_face(value):raise ValueError('Invalid follow face distance')
    if value['mode']=='mapped' and not value.get('map_snapshot_id'):raise ValueError('Missing map_snapshot_id')
    return copy.deepcopy(value)



def load_input(*, scene=None, static_map=None, catalog=None, navigation_window=None, raw_map=False):
    bundle = SceneInputs.load(scene) if scene else None
    asset = None
    if catalog is not None and static_map is None:
        raise ValueError('A semantic catalog requires its static map')
    if static_map:
        if raw_map or navigation_window is not None:
            if catalog is not None:
                raise ValueError('Loading a recorded raster view cannot apply a semantic catalog')
            asset = StaticEnvironmentMap(static_map,navigation_window=navigation_window)
        else:
            from runtime.static_map import load_static_map
            asset = load_static_map(static_map,catalog)
    if bundle: validate_grid(bundle.geometry)
    if asset: validate_grid(navigation_grid(asset))
    if bundle is None and asset is None: raise ValueError('A static map or complete scene is required')
    return bundle, asset


def validate_map_keepout_circle(circle):
    if not isinstance(circle,dict) or set(circle)!={'center_xy_m','radius_m'}:
        raise ValueError('Invalid map keepout circle')
    center = circle['center_xy_m']
    if (not isinstance(center,list) or len(center)!=2 or
            not all(type(v) in (int,float) and np.isfinite(v) for v in [*center,circle['radius_m']]) or
            circle['radius_m']<=0):
        raise ValueError('Map keepout circle requires a finite center and a positive radius')
