"""Native upstream search with a narrow, master-free C ABI."""
import ctypes
from functools import lru_cache
from pathlib import Path
import subprocess
import time
import numpy as np
from navigation.kinematics import minimum_turning_radius

ROOT = Path(__file__).resolve().parents[2]
POSE_SEARCH_ABI = 2
DEFAULT_COMFORT_CLEARANCE_M = .35
DEFAULT_COMFORT_CLEARANCE_WEIGHT = 3.2
_SPEED_FIELDS = ('max_forward_mps', 'max_reverse_mps', 'max_angular_rps')
_SCORE_FIELDS = ('path_score_m', 'motion_time_s', 'clearance_cost_m', 'transition_cost_m', 'preferred_yaw_cost_m')
_F64_ARRAY = np.ctypeslib.ndpointer(np.float64, flags='C_CONTIGUOUS')
_F64_POINTER = ctypes.POINTER(ctypes.c_double)
_GRID_ARGUMENTS = [
    ctypes.c_int, ctypes.c_int, ctypes.c_double, _F64_ARRAY, _F64_ARRAY, ctypes.c_int,
]


@lru_cache(maxsize=1)
def _default_speeds():
    from .motion import load_motion_config
    motion = load_motion_config()
    return tuple(motion[key] for key in _SPEED_FIELDS)


def _score_settings(config):
    policy = config['motion_constraints']
    speeds = tuple(policy[key] for key in _SPEED_FIELDS) if all(key in policy for key in _SPEED_FIELDS) else None
    if speeds is None:
        if any(key in policy for key in _SPEED_FIELDS):
            raise ValueError('Footprint search needs all three motion speed limits')
        speeds = _default_speeds()
    cfg = config['pose_search']
    return np.array([*speeds, cfg.get('comfort_clearance_m', DEFAULT_COMFORT_CLEARANCE_M),
                     cfg.get('comfort_clearance_weight', DEFAULT_COMFORT_CLEARANCE_WEIGHT),
                     cfg['turn_weight']], np.float64)


def _motion_pointer(value):
    if value is None:
        return None
    motion = np.ascontiguousarray(value, np.float64)
    if (motion.shape != (4,) or not np.isfinite(motion).all() or
            np.any((motion[2:] != 0.) & (np.sign(motion[:2]) != np.sign(motion[2:])))):
        raise ValueError('Expected [v, omega, signed braking travel, signed braking yaw]')
    return motion.ctypes.data_as(_F64_POINTER)


def _grid_arguments(snapshot, geometry, clearance):
    cells = np.ascontiguousarray(snapshot.layers['occupancy'], np.int8)
    clearance = np.ascontiguousarray(clearance, np.float32)
    if cells.ndim != 2 or cells.shape != clearance.shape:
        raise ValueError('Footprint search needs matching occupancy and clearance grids')
    h, w = cells.shape
    meta = snapshot.metadata
    origin = np.ascontiguousarray(meta['origin_xy'], np.float64)
    polygon = np.ascontiguousarray(geometry.footprint, np.float64)
    if origin.shape != (2,) or polygon.ndim != 2 or polygon.shape[1] != 2:
        raise ValueError('Footprint search needs a two-dimensional origin and footprint')
    return cells, clearance, [w, h, meta['resolution'], origin, polygon, len(polygon)]


def build(prefix=None):
    target = ROOT/'outputs/navigation/build'
    command = ['cmake', '-S', str(Path(__file__).with_name('ros')), '-B', str(target),
               '-DCMAKE_BUILD_TYPE=Release']
    if prefix:
        command.append('-DROS_NAVIGATION_PREFIX='+str(Path(prefix).resolve()))
    subprocess.run(command, check=True)
    subprocess.run(['cmake', '--build', str(target), '-j2'], check=True)


class GlobalPlanner:
    def __init__(self, library):
        self.library = ctypes.CDLL(str(Path(library).resolve()))
        self.call = self.library.social_nav_plan
        self.call.argtypes = [np.ctypeslib.ndpointer(np.uint8, flags='C_CONTIGUOUS'),
                              *([ctypes.c_int]*7),
                              np.ctypeslib.ndpointer(np.float32, flags='C_CONTIGUOUS'),
                              ctypes.c_int, ctypes.POINTER(ctypes.c_double)]
        self.call.restype = ctypes.c_int

    def search(self, costs, start, goal, algorithm):
        if algorithm not in ('dijkstra', 'astar'):
            raise ValueError('algorithm must be dijkstra or astar')
        values = np.ascontiguousarray(costs, dtype=np.uint8)
        height, width = values.shape
        output = np.empty((values.size+1, 2), np.float32)
        elapsed = ctypes.c_double()
        count = self.call(values, width, height, *map(int, start), *map(int, goal),
                          int(algorithm == 'astar'), output, len(output), ctypes.byref(elapsed))
        if count < 0:
            raise RuntimeError('Native GlobalPlanner failed: '+str(count))
        return output[:count].astype(np.float64), elapsed.value


class FootprintSearch:
    """One serial search context with owned cache; independent checks remain mandatory."""
    def __init__(self,library,*,cache_heuristic=True,profile=False):
        self.context = None
        self.cache_heuristic = cache_heuristic
        self.profile = profile
        self.library=ctypes.CDLL(str(Path(library).resolve()))
        abi = getattr(self.library, 'social_nav_pose_abi_version', None)
        if abi is not None:
            abi.argtypes = []
            abi.restype = ctypes.c_int
        if abi is None or abi() != POSE_SEARCH_ABI:
            raise RuntimeError(f'Rebuild the native footprint-search library for ABI {POSE_SEARCH_ABI}')
        cells = np.ctypeslib.ndpointer(np.int8, flags='C_CONTIGUOUS')
        costs = np.ctypeslib.ndpointer(np.uint8, flags='C_CONTIGUOUS')
        clearance = np.ctypeslib.ndpointer(np.float32, flags='C_CONTIGUOUS')
        self.call = self.library.social_nav_pose_plan_v2
        self.call.argtypes = [ctypes.c_void_p, cells, costs, clearance, *_GRID_ARGUMENTS,
                              _F64_ARRAY, _F64_ARRAY, ctypes.c_int, _F64_ARRAY, _F64_ARRAY,
                              _F64_ARRAY, ctypes.c_int, _F64_ARRAY, ctypes.c_int, _F64_POINTER]
        self.call.restype = ctypes.c_int
        self.score_call = self.library.social_nav_pose_score_v2
        self.score_call.argtypes = [cells, clearance, *_GRID_ARGUMENTS, ctypes.c_double, _F64_ARRAY,
                                    ctypes.c_int, _F64_ARRAY, _F64_POINTER, _F64_POINTER, _F64_ARRAY]
        self.score_call.restype = ctypes.c_int
        self.library.social_nav_pose_create.argtypes = []
        self.library.social_nav_pose_create.restype = ctypes.c_void_p
        self.library.social_nav_pose_destroy.argtypes = [ctypes.c_void_p]
        self.library.social_nav_pose_destroy.restype = None
        self.context = self.library.social_nav_pose_create()
        if not self.context:
            raise RuntimeError('Cannot allocate native footprint-search cache')

    def close(self):
        if self.context is not None:
            self.library.social_nav_pose_destroy(self.context)
            self.context = None

    def __del__(self):
        self.close()

    def search(self,snapshot,geometry,config,clearance,costs,start,goal,*,state_resolution_m=None,start_motion=None,
               preferred_yaw=None):
        cfg=config['pose_search'];policy=config['motion_constraints'];hard=len(goal)==3
        min_radius=minimum_turning_radius(policy)
        spin=min_radius is None
        if hard and preferred_yaw is not None:
            raise ValueError('Preferred heading requires a two-dimensional goal')
        motion = _motion_pointer(start_motion)
        yaw_mode = 1 if hard else 2 if preferred_yaw is not None else 0
        goal_yaw = goal[2] if hard else (0. if preferred_yaw is None else preferred_yaw)
        point = np.array([*goal[:2], goal_yaw], np.float64)
        start = np.ascontiguousarray(start, np.float64)
        if start.shape != (3,) or point.shape != (3,) or not np.isfinite(point).all():
            raise ValueError('Expected a start pose and a finite goal position or pose')
        radius=0. if spin else min_radius+cfg['radius_margin_m']
        params=np.array([radius,config['safety_margin_m'],
            cfg['max_states'],cfg['max_expansions'],cfg['max_search_s'],float(int(policy['allow_reverse'])|2*int(spin)),
            cfg['goal_approach_straight_m'],
            cfg['state_resolution_m'] if state_resolution_m is None else state_resolution_m],np.float64)
        cells, clearance, grid = _grid_arguments(snapshot, geometry, clearance)
        costs = np.ascontiguousarray(costs, np.uint8)
        if costs.shape != cells.shape:
            raise ValueError('Footprint search needs a cost grid with the occupancy grid shape')
        output=np.empty((min(50000,config['max_path_samples']),3),np.float64)
        stats=np.zeros(12,np.float64)
        settings = _score_settings(config)
        began=time.perf_counter() if self.profile else None
        options=int(self.cache_heuristic)|int(self.profile)*2
        count = self.call(self.context, cells, costs, clearance, *grid, start, point, yaw_mode, params,
                          settings, output, len(output), stats, options, motion)
        if count<0:raise RuntimeError('Native footprint search failed: '+str(count))
        reasons={0:None,1:'curvature_search_time_budget',2:'curvature_search_state_budget',
            3:'no_curvature_route',4:'invalid_search_start',5:'disconnected_search_region'}
        detail=dict(reason=reasons[int(stats[6])],
            expanded=int(stats[1]),states=int(stats[2]),
            collision_checks=int(stats[3]),endpoint_connections_checked=int(stats[5]),
            motion_model='differential_straight_arc_and_rotation' if spin else 'finite_radius_straight_and_arc',
            allow_in_place_rotation=spin,allow_reverse=policy['allow_reverse'],
            state_resolution_m=max(snapshot.metadata['resolution'],params[7]),
            path_score_m=float(stats[11]) if count else None,
            implementation='native_hybrid_astar_wavefront')
        if start_motion is not None:
            detail['start_motion']=list(map(float, start_motion))
        if not spin:
            detail.update(search_radius_m=radius,min_turning_radius_m=min_radius)
        detail.update(heuristic_cache_supported=True, heuristic_cache_reused=bool(stats[10]), profiled=bool(self.profile))
        if self.profile:
            detail.update(search_ms=float(stats[0]),native_call_wall_ms=(time.perf_counter()-began)*1000,
                          heuristic_ms=float(stats[4]),endpoint_connection_ms=float(stats[7]),motion_checks_ms=float(stats[8]),
                          state_search_loop_ms=float(stats[9]))
        return (output[:count].copy() if count else None),detail

    def score_detail(self, snapshot, geometry, config, clearance, poses, *, start_motion=None, preferred_yaw=None):
        samples = np.ascontiguousarray(poses, np.float64)
        if samples.ndim != 2 or samples.shape[1] != 3 or not 1 <= len(samples) <= config['max_path_samples']:
            raise ValueError('Expected a nonempty sampled pose path within the path sample budget')
        motion = _motion_pointer(start_motion)
        yaw = None if preferred_yaw is None else ctypes.c_double(preferred_yaw)
        cells, clearance, grid = _grid_arguments(snapshot, geometry, clearance)
        result = np.empty(len(_SCORE_FIELDS), np.float64)
        status = self.score_call(cells, clearance, *grid, config['safety_margin_m'], samples, len(samples),
                                 _score_settings(config), motion, yaw, result)
        if status or not np.isfinite(result).all():
            raise ValueError('Invalid input for native footprint path scoring')
        return dict(zip(_SCORE_FIELDS, map(float, result)))
