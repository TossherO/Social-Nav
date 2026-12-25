"""Agent navigation adapter over the project's planner, DWA, safety and plant.

No ROS imports or robot output. All feedback explicitly belongs to simulation.
"""
import copy
import numpy as np
from .. import ROOT
from ..core.route import record_route_visit, reference_crosses_blockage


class AgentRoom:
    """Empty room for local Agent command tests with an 8 m observation radius."""

    resolution = .1

    def __init__(self):
        self.static = np.zeros((100, 140), np.int8)
        self.static[:2] = self.static[-2:] = 100
        self.static[:, :2] = self.static[:, -2:] = 100
        y, x = np.indices(self.static.shape)
        self.xy = (np.stack([x, y], axis=-1) + .5) * self.resolution

    def scene(self, t, pose, geometry):
        from perception.environment.layers import GridSnapshot, load_config
        from perception.environment.scene import assemble_scene

        cells = self.static.copy()
        cells[np.linalg.norm(self.xy - pose[:2], axis=2) > 8.] = -1
        c, s = np.cos(pose[2]), np.sin(pose[2])
        transform = np.eye(4)
        transform[:2, :2] = [[c, -s], [s, c]]
        transform[:2, 3] = pose[:2]
        meta = dict(shape=list(cells.shape), resolution=self.resolution, origin_xy=[0., 0.], frame_id='sim_odom',
                    snapshot_id=f'synthetic:agent:{t}', stamp_s=10. + t, session_id='agent', generation=0,
                    geometry_status='OBSERVED', world_from_lidar=(transform @ geometry.base_from_lidar).tolist(),
                    sensor_frame='rslidar', localization_source='synthetic_differential_plant',
                    association=dict(valid=False), source='synthetic_2d_radius_sensor_no_occlusion_model_not_bag_replay')
        return assemble_scene(GridSnapshot(meta, dict(occupancy=cells)), clock_domain='simulation',
                              settings=load_config()['scene'])


class SimulationNavigation:
    scope = 'simulation'
    clock_domain = 'simulation'

    def __init__(self):
        from navigation.planning.inputs import load_config
        from navigation.planning.motion import load_motion_config
        from navigation.planning.reference import planning_config
        from navigation.planning.footprint import VehicleGeometry
        from navigation.planning.planner import Planner
        from navigation.control.runtime import DwaNavigationControl
        self.motion = load_motion_config()
        self.motion['collision_backend'] = 'cpu'
        self.planning = planning_config(load_config())
        runtime_search = ROOT/'outputs/runtime/build/planning/libsocial_nav_pose_search.so'
        if runtime_search.is_file():
            # Match the direct runtime's already-built CPU search when present;
            # keep the configured fallback on other machines.
            self.planning['pose_search']['native_library'] = str(runtime_search)
        # Offline development only: allow a bounded CPU search through U-turns.
        # This never modifies the online planning configuration.
        self.planning['pose_search']['max_search_s'] = 2.0
        self.geometry = VehicleGeometry.historical(self.planning['geometry_reference'])
        self.world = AgentRoom()
        self.planner = Planner(self.planning, self.geometry, require_actual_start=True)
        self.control = DwaNavigationControl(self.planning, self.motion, self.geometry, simulation=True)
        self.pose = np.array([4., 4., 0.])
        self.velocity = np.zeros(2)
        self.t = 0.
        self.dt = .1
        self.queue = [np.zeros(2)]
        self.request = None
        self.handle = None
        self.reference = None
        self.planning_observation = None
        self.last_reference = -1e9
        self.stopping = False
        self.status = 'idle'
        self.collision = False
        self.goal = None
        self.no_progress_s = 0.
        self.best_distance = None
        self.progress_pose = self.pose.copy()
        self.stop_reason = None
        self.last_command_reason = None
        self.route = None
        self.route_index = None
        self.route_start_stamp_s = None
        self.route_visits = []

    def snapshot(self):
        return dict(scope=self.scope, clock_domain=self.clock_domain, stamp_s=10+self.t,
                    frame_id='sim_odom', session_id='agent', generation=0, source='synthetic_differential_drive_plant',
                    pose=self.pose.tolist(), velocity=self.velocity.tolist(), handle=copy.deepcopy(self.handle),
                    localization_status='valid',stop_measurement_stamp_s=10+self.t,
                    origin_pose=self.pose.tolist(), origin_frame_id='sim_odom', origin_stamp_s=10+self.t,
                    status=self.status, collision=self.collision, goal=copy.deepcopy(self.goal), executable=False, execution_feedback=True,
                    stop_reason=self.stop_reason,
                    command_reason=self.last_command_reason,
                    reference_status=None if self.reference is None else self.reference['result']['status'],
                    reference_reason=None if self.reference is None else self.reference['result']['reason'],
                    planning_observation=copy.deepcopy(self.planning_observation),
                    planning_search_budget_s=self.planning['pose_search']['max_search_s'],
                    route_index=self.route_index,route_count=None if self.route is None else len(self.route['waypoints']),
                    route_start_stamp_s=self.route_start_stamp_s,
                    route_visits=copy.deepcopy(self.route_visits),
                    stopped=bool(np.max(np.abs(self.velocity)) < 1e-8 and all(np.max(abs(x)) < 1e-8 for x in self.queue)))

    def spatial_inputs(self):
        from perception.environment.layers import GridSnapshot
        scene = self.world.scene(self.t,self.pose,self.geometry)
        metadata = dict(scene.geometry.metadata,snapshot_id='synthetic:agent:static')
        global_grid = GridSnapshot(metadata,dict(occupancy=self.world.static.copy()))
        return dict(global_grid=global_grid,scene=scene,pose=self.pose.tolist(),local_pose=self.pose.tolist(),
                    stamp_s=10+self.t,clock_domain=self.clock_domain,geometry=self.geometry)

    def reference_grid(self):
        return self.spatial_inputs()['global_grid']

    def check_route(self, place):
        scene = self.world.scene(self.t, self.pose, self.geometry)
        route=place.get('route')
        request = dict(request_id='preflight', task_id='preflight', goal_revision=1, mode='local',
                       frame_id='sim_odom', target_reference='base_link', goal=route['waypoints'][0] if route else place['pose'],
                       goal_behavior='pass_through' if route else 'stop')
        result = self.planner.query(request, scene=scene, now=10+self.t, clock_domain='simulation')
        check=dict(status=result['status'], reason=result['reason'], executable=False,
                   scope=self.scope, reference_found=result['status'] == 'path_found',
                   checked='first_route_leg_only' if route else 'single_goal',
                   remaining_route_legs_checked=False if route else None)
        blockage=place.get('route_blocked_position_check') if route else None
        if blockage is not None:
            crossed=(reference_crosses_blockage(result.get('path'),blockage['position'],blockage['tolerance_m'])
                     if check['reference_found'] and result.get('frame_id')==blockage['frame_id'] else None)
            check['blocked_position_check']=dict(status='crossed' if crossed is True else 'clear' if crossed is False
                                                  else 'unavailable',scope='first_route_leg_base_reference_path',**blockage)
            if crossed is True:
                check.update(reference_found=False,status='no_path',reason='route_replacement_preview_crosses_blocked_position')
        return check

    def start(self, place, handle):
        if self.status in ('running', 'stopping') or not self.snapshot()['stopped']:
            raise RuntimeError('Only one active goal, and replacement requires a confirmed stop')
        self.handle = copy.deepcopy(handle)
        self.route = self.route_index = self.route_start_stamp_s = None
        self.route_visits = []
        self.request = dict(request_id=handle['call_id'], task_id=handle['task_id'], goal_revision=handle['goal_revision'],
                            mode='local', frame_id='sim_odom', target_reference='base_link', goal=place['pose'], goal_behavior='stop')
        self.status, self.stopping = 'running', False
        self.reference, self.goal = None, None
        self.planning_observation = None
        self.best_distance, self.no_progress_s = None, 0.
        self.progress_pose = self.pose.copy()
        self.stop_reason = None
        return dict(accepted=True, execution_feedback=False, handle=copy.deepcopy(handle), scope=self.scope)

    def start_route(self, place, handle):
        if self.status in ('running','stopping') or not self.snapshot()['stopped']:
            raise ValueError('Route requires a confirmed stopped start')
        self.handle=copy.deepcopy(handle)
        self.route=copy.deepcopy(place['route'])
        self.route_index=0
        self.route_start_stamp_s=None
        self.route_visits=[]
        self.status,self.stopping='running',False
        self.best_distance,self.no_progress_s=None,0.
        self.progress_pose=self.pose.copy()
        self.stop_reason=None
        self._route_request()
        return dict(accepted=True,execution_feedback=False,handle=copy.deepcopy(handle),scope=self.scope)

    def _route_request(self):
        final=self.route_index==len(self.route['waypoints'])-1
        goal=list(self.route['waypoints'][self.route_index])
        if final and self.route['final_yaw'] is not None:goal.append(self.route['final_yaw'])
        self.request=dict(request_id=self.handle['call_id']+':'+str(self.route_index),task_id=self.handle['task_id'],
            goal_revision=self.handle['goal_revision'],mode='local',frame_id='sim_odom',target_reference='base_link',
            goal=goal,goal_behavior='stop' if final else 'pass_through',route_segment_id=str(self.route_index))
        self.reference=self.goal=None
        self.planning_observation=None
        self.last_reference=-1e9
        self.control.controller.clear()

    def cancel(self, handle):
        if self.handle != handle:
            raise ValueError('Cancellation belongs to a different active call')
        self.stopping = True
        self.status = 'stopping'
        self.control.controller.clear()

    def tick(self):
        from navigation.kinematics import advance, velocity_step
        from navigation.planning.continuity import reference_envelope
        from navigation.planning.reference import blocked_position, blockage_kind, planning_observation
        from navigation.planning.motion import interpolate_se2
        from navigation.planning.footprint import swept_check
        from perception.environment.layers import GridSnapshot
        if self.request is None or (self.status in ('arrived', 'stopped', 'failed') and self.snapshot()['stopped']):
            self.t = round(self.t+self.dt, 8)
            return self.snapshot()
        scene = self.world.scene(self.t, self.pose, self.geometry)
        now = 10+self.t
        feedback = dict(status='valid', source='synthetic_differential_drive_plant', pose=self.pose.tolist(),
                        velocity=self.velocity.tolist(), stamp_s=now, local_identity=['agent', 0, 'sim_odom'], clock_domain='simulation')
        active = self.status == 'running' and not self.stopping
        if active and (self.reference is None or self.t-self.last_reference >= 3):
            result = self.planner.query(self.request, scene=scene, now=now, clock_domain='simulation')
            self.reference = reference_envelope(result, self.request, scene, None)
            kind=blockage_kind(result,self.request)
            position=blocked_position(result,self.request) if kind is not None else None
            self.planning_observation=planning_observation(self.request,scene.record,source='reference',
                status='blocked' if kind else 'clear' if result['status']=='path_found' else 'unknown',
                reason=result['reason'],max_age_s=5.,kind=kind,
                **({'blocked_position':position} if position is not None else {}))
            if not self.planning_observation['map_binding']['valid']:
                self.planning_observation['map_binding']=None
            self.last_reference = self.t
        packet = self.control.step(self.request, scene, feedback, now=now, clock_domain='simulation', dt=self.dt,
                                   result=self.reference if active else None, active=active)
        self.goal = packet['goal']
        self.last_command_reason = packet['command']['reason']
        self.queue.append(np.array(packet['command']['velocity']))
        target = self.queue.pop(0)
        after = velocity_step(self.velocity, target, self.motion, self.dt)
        previous = self.pose.copy()
        self.pose = advance(self.pose, (self.velocity+after)/2, self.dt)
        self.velocity = after
        truth = GridSnapshot(scene.geometry.metadata, dict(occupancy=self.world.static.copy()))
        dense, error = interpolate_se2(np.array([previous, self.pose]), self.world.resolution, 2000)
        self.collision |= swept_check(truth, self.geometry, dense, error, 2000, prefix=False)['status'] != 'free'
        self.t = round(self.t+self.dt, 8)
        if self.collision:
            self.stopping, self.status = True, 'stopping'
        if (active and self.route is not None and self.route_index<len(self.route['waypoints'])-1 and
                packet['goal'].get('reached_xy') is True):
            measured=dict(self.snapshot(),origin_pose=feedback['pose'],origin_stamp_s=now)
            tolerance=.2 if self.route_index==0 else .5
            if record_route_visit(self.route,self.route_visits,self.handle,measured,self.route_index,tolerance):
                if self.route_index==0:self.route_start_stamp_s=now
                self.route_index+=1
                self.best_distance,self.no_progress_s=None,0.
                self.progress_pose=self.pose.copy()
                self._route_request()
        elif active and packet['goal'].get('task_completed') and self.snapshot()['stopped']:
            if self.route is None or record_route_visit(self.route,self.route_visits,self.handle,self.snapshot(),
                                                        self.route_index,.2):
                self.status = 'arrived'
        if self.stopping and self.snapshot()['stopped']:
            self.status = 'failed' if self.collision else 'stopped'
        if active:
            distance = float(np.linalg.norm(self.pose[:2]-self.request['goal'][:2]))
            # A curvature-constrained U-turn may first increase straight-line
            # goal distance. Actual displacement also counts as progress;
            # Total simulation time is bounded separately by the Agent CLI.
            if (self.best_distance is None or self.best_distance-distance > .03 or
                    np.linalg.norm(self.pose[:2]-self.progress_pose[:2]) > .1):
                self.best_distance, self.no_progress_s = distance, 0.
                self.progress_pose = self.pose.copy()
            else:
                self.no_progress_s += self.dt
            if self.no_progress_s > 15 and self.status == 'running':
                self.status, self.stopping = 'stopping', True
                self.stop_reason = 'no_physical_progress'
        return self.snapshot()
