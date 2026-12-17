"""Shared synthetic worker and observation fixtures; not a test entry point."""

import hashlib
from types import SimpleNamespace

import numpy as np

from perception.environment.layers import GridSnapshot, load_config as environment_config
from perception.environment.scene import assemble_scene


def grid(cells=None, *, generation=0):
    cells = np.zeros((60, 60), np.int8) if cells is None else cells
    transform = np.eye(4); transform[:2, 3] = [2., 2.]
    return GridSnapshot(dict(shape=list(cells.shape), resolution=.1, origin_xy=[0., 0.], frame_id='odom',
        snapshot_id='local:'+str(generation), stamp_s=10., session_id='test', generation=generation,
        world_from_lidar=transform.tolist(), geometry_status='OBSERVED', sensor_frame='lidar', localization_source='synthetic'),
        dict(occupancy=cells))


def bundle(cells=None, *, generation=0, associated=True):
    current = grid(cells, generation=generation)
    current.metadata['association'] = dict(valid=associated, map_id='map-a', map_frame='map', local_frame='odom',
        local_session_id='test', local_generation=generation, stamp_s=10., measurement_stamp_s=9.9,
        map_from_local=np.eye(4).tolist(), association_session='association', association_generation=0)
    return assemble_scene(current, clock_domain='synthetic', settings=environment_config()['scene'])


def asset(cells=None):
    current = grid(cells)
    current.metadata.update(frame_id='map', map_id='map-a', snapshot_id='static-a')
    return SimpleNamespace(snapshot=current, manifest=dict(snapshot_id='static-a',
        layers_sha256=hashlib.sha256(current.layers['occupancy'].tobytes()).hexdigest()))


def surveyed_asset(cells=None, *, resolution=.1, survey_stamp=1., ground_z=-.85, manual_free=None):
    from perception.environment.context import layer_binding
    from perception.environment.flat_map import FlatPrior

    static = asset(cells).snapshot
    static.metadata['resolution'] = resolution
    shape = static.layers['occupancy'].shape
    heights = np.broadcast_to(ground_z, shape).astype(np.float32)
    static.layers.update(last_observed=np.full(shape, survey_stamp, np.float64),
                         ground_z=heights, ground_support=np.isfinite(heights))
    if manual_free is not None:
        static.layers.update(manual_edit=manual_free, assumed_free=manual_free)
    static = static.with_immutable_layers()
    return SimpleNamespace(snapshot=static, flat_prior=FlatPrior.prepare(static),
                           manifest=dict(snapshot_id='static-a', layers_sha256=layer_binding(static)))


def mapped_scan(source, *, stamp=10., measured=None, position=(2., 2., 0.), points=(),
                ray_origins=None, config=None, association=None, replay_fixed_map=False,
                cells=None, expiry=None, lidar_rotation=None):
    """Project a scan or injected map-lattice evidence through the real 2D mapper."""
    from perception.environment.flat_map import CURRENT_HIT, LOCAL_FREE, PENDING, FlatMapEnvironment

    config = dict(environment_config() if config is None else config)
    engine = FlatMapEnvironment(source, config, replay_fixed_map=replay_fixed_map)
    if cells is not None:
        def evidence(_points, _origins, _lidar, time, _crop, window, *_rest):
            observed = cells[window]
            state = np.zeros(observed.shape, np.uint8)
            state[observed == 0] = LOCAL_FREE
            state[observed == 100] = CURRENT_HIT
            if expiry is not None:
                state[expiry[window] & (observed == -1)] = PENDING
            return state, np.full(state.shape, time), np.empty((0, 3)), np.empty(0, np.int32), 0
        engine._update_cells = evidence
    pose = np.eye(4)
    pose[:3, 3] = position
    if lidar_rotation is not None:
        pose[:3, :3] = lidar_rotation
    prior = dict(valid=True, status='PRIOR_ASSOCIATED', stamp_s=stamp,
                 measurement_stamp_s=stamp-.1 if measured is None else measured,
                 map_id=source.snapshot.metadata['map_id'], map_frame=source.snapshot.metadata['frame_id'],
                 map_from_local=np.eye(4).tolist(), local_session_id='test', local_generation=0,
                 local_frame='odom', association_session='association', association_generation=0, map_revision=0)
    prior.update(association or {})
    sensor_points = (np.asarray(points, np.float32).reshape(-1, 3) - pose[:3, 3]) @ pose[:3, :3]
    return engine.update(sensor_points, pose, stamp, ('test', 0), frame='odom', association=prior,
                         localization_source='roll_fast_lio', sensor_frame='lidar', ray_origins=ray_origins)


def request(mode='static', **changes):
    values = dict(request_id='r', task_id='t', goal_revision=0, mode=mode, frame_id='map' if mode != 'local' else 'odom',
                  target_reference='base_link', goal=[4., 4.], map_snapshot_id='static-a')
    if mode == 'static': values['start'] = [2., 2., 0.]
    values.update(changes)
    return values


def square_vehicle_geometry():
    from navigation.planning.footprint import VehicleGeometry

    return VehicleGeometry([[-.2, -.2], [.2, -.2], [.2, .2], [-.2, .2]],
                           np.eye(4), source='synthetic')


def dwa_inputs():
    """Provide the planning, motion and feedback inputs shared by DWA tests."""
    from navigation.planning.inputs import load_config
    from navigation.planning.motion import load_motion_config

    cfg = load_config()
    cfg['algorithm'] = 'hybrid_astar'
    cfg['local_replanning']['enabled'] = False
    motion = load_motion_config()
    geometry = square_vehicle_geometry()
    req = request('local', goal=[4., 2., 0.], goal_behavior='stop')
    feedback = dict(status='valid', source='synthetic_actual_plant', pose=[2., 2., 0.],
                    velocity=[0., 0.], stamp_s=10., clock_domain='synthetic',
                    local_identity=['test', 0, 'odom'])
    return SimpleNamespace(cfg=cfg, motion=motion, geometry=geometry, req=req, feedback=feedback)


def dwa_fixture():
    """Plan a straight reference through the synthetic flat local scene."""
    from navigation.control.dwa import DwaController
    from navigation.planning.continuity import reference_envelope
    from navigation.planning.planner import Planner

    fixture = dwa_inputs()
    fixture.scene = bundle()
    result = Planner(fixture.cfg, fixture.geometry).query(
        fixture.req, scene=fixture.scene, now=10., clock_domain='synthetic')
    if result['status'] != 'path_found':
        raise AssertionError(result)
    fixture.reference = reference_envelope(result, fixture.req, fixture.scene, None)
    fixture.controller = DwaController(fixture.cfg, fixture.motion, fixture.geometry)
    return fixture


def shadow_inputs():
    """Build a flat scene and measured stationary poses for shadow control."""
    from navigation.planning.inputs import load_config
    from navigation.planning.motion import load_motion_config
    from navigation.planning.reference import planning_config

    rows = [dict(stamp_s=stamp, health=0, session_id='test', generation=0, frame_id='odom',
                 position=[2., 2., 0.], quaternion_xyzw=[0., 0., 0., 1.])
            for stamp in (9.7, 9.8, 9.9, 10.)]
    return SimpleNamespace(config=planning_config(load_config()), motion=load_motion_config(),
                           geometry=square_vehicle_geometry(), scene=bundle(),
                           req=request('local', goal=[4., 2.]), rows=rows)


def shadow_packet_fixture():
    """Generate a shadow proposal from the flat synthetic scene."""
    from navigation.control.shadow import DwaShadowController
    from navigation.planning.continuity import reference_envelope
    from navigation.planning.planner import Planner

    fixture = shadow_inputs()
    planner = Planner(fixture.config, fixture.geometry, require_actual_start=True)
    result = planner.query(fixture.req, scene=fixture.scene, now=10., clock_domain='synthetic')
    fixture.reference = reference_envelope(result, fixture.req, fixture.scene, None)
    fixture.controller = DwaShadowController(fixture.config, fixture.motion, fixture.geometry)
    fixture.packet = fixture.controller.step(fixture.req, fixture.scene, fixture.rows, fixture.reference,
                                             now=10., clock_domain='synthetic', mono=0.)
    return fixture


class FakeWorker:
    def __init__(self,*args):self.ready=True;self.job=None;self.started=0.;self.response=None;self.restarts=0
    def send(self,job):
        if self.job is not None:raise AssertionError('Unbounded pending queue')
        self.job=job
    def poll(self):
        if self.response is None:return None
        value=self.job,self.response;self.job=self.response=None;return value
    def stop(self):self.job=None
    def restart(self):self.restarts+=1;self.job=self.response=None
    def reply(self,result):
        self.response=dict(job_id=self.job['job_id'],result=result,error=None,compute_s=.01)


def scene_at(stamp,*,associated=True,generation=0):
    original=bundle(generation=generation,associated=associated);grid=original.geometry
    grid.metadata['stamp_s']=stamp;grid.metadata['association'].update(stamp_s=stamp,measurement_stamp_s=stamp-.1)
    return assemble_scene(grid,clock_domain='synthetic',settings=environment_config()['scene'])
