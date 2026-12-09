"""Check persistent near-field evidence using verified navigation scenes."""

import unittest

import numpy as np

from navigation.planning.footprint import VehicleGeometry
from navigation.planning.inputs import load_config
from navigation.planning.motion import load_motion_config
from navigation.planning.people import PeopleModel
from navigation.safety.guard import LocalSafety
from navigation.safety.shadow import ShadowSafety
from perception.environment.context import fingerprint
from perception.environment.flat_map import LOCAL_FREE, STATIC_FREE
from perception.environment.layers import GridSnapshot, load_config as environment_config
from perception.environment.local_flat import LocalFlatEnvironment
from perception.environment.obstacle_memory import EXPIRY_LAYER
from perception.environment.scene import assemble_scene
from tests.navigation_fixtures import (
    grid, mapped_scan, request, shadow_packet_fixture, square_vehicle_geometry, surveyed_asset,
)
from tests.test_environment_navigation import observation as legacy_grid
from tests.test_environment_support import historical_support


_CLOCK = 'synthetic'
_PERSON_XY = (2.74, 2.)


def observation(stamp, xy=_PERSON_XY, *, generation=0, tracker_generation=0, last=None,
                velocity=(0., 0., 0.), track_id='person', sensor_xy=(2., 2.)):
    last = stamp if last is None else last
    tracks = [] if xy is None else [
        dict(track_id=track_id, state='observed' if last == stamp else 'predicted', confirmed=True,
             box=[*xy, 0., .4, .4, 1.7, 0.], velocity_xyz_mps=list(velocity),
             covariance=None, last_observed_stamp_s=last)
    ]
    transform = np.eye(4)
    transform[:2, 3] = sensor_xy
    return dict(stamp_s=stamp, clock_domain=_CLOCK, health='valid', frame_id='odom',
                localization_binding=dict(session_id='test', generation=generation, frame_id='odom'),
                observation_id=f'people:{stamp}', session_id='tracker', generation=tracker_generation,
                sequence_id='test', pose_stamp_s=stamp, world_from_lidar=transform.tolist(),
                input_fingerprint=fingerprint([stamp, tracker_generation, tracks]), detection_frame_id='lidar',
                detections=[], tracks=tracks, velocity_semantics='world_motion', covariance_order=[])


def raw_grid(stamp, *, generation=0, hit=False, sensor_xy=(2., 2.)):
    result = grid(generation=generation)
    result.metadata.update(stamp_s=stamp, snapshot_id=f'local:{generation}:{stamp}')
    result.metadata['world_from_lidar'][0][3], result.metadata['world_from_lidar'][1][3] = sensor_xy
    if hit:
        result.layers['occupancy'][20, 27] = 100
    return result


def local_free_grid(stamp, source_stamp):
    """A valid local-only capsule with free columns acquired at source_stamp."""
    base = raw_grid(stamp)
    base.metadata['ground_tracking'] = {'status': 'tracked'}
    base.metadata['navigation_fusion'] = LocalFlatEnvironment(environment_config())._proof(base.metadata, 0.)
    shape = base.layers['occupancy'].shape
    empty = np.zeros(shape, bool)
    layers = dict(occupancy=np.full(shape, 0 if stamp == source_stamp else -1, np.int8),
                  navigation_occupancy=np.zeros(shape, np.int8),
                  navigation_source=np.full(shape, LOCAL_FREE, np.uint8),
                  navigation_source_stamp=np.full(shape, source_stamp, np.float64),
                  ground_support=~empty, ground_conflict=empty, current_obstacle_hits=empty,
                  **{EXPIRY_LAYER: empty})
    return GridSnapshot(base.metadata, layers).with_immutable_layers()


def scene(snapshot, people=None):
    return assemble_scene(snapshot, clock_domain=_CLOCK, settings=environment_config()['scene'], people=people).verify()


class BlindEvidenceTests(unittest.TestCase):
    def setUp(self):
        from navigation.planning.near_people import NearPeopleMemory

        self.geometry = square_vehicle_geometry()
        self.motion = load_motion_config()
        self.settings = load_config()['people']
        self.memory = NearPeopleMemory(self.geometry, self.motion, self.settings)

    def observe(self, snapshot, people=None):
        current = scene(snapshot, people)
        return self.memory.observe(current, PeopleModel(current, self.settings), now=current.record['as_of'])

    def crosses_last_position(self, view, *, y=2.):
        points = np.array([[0., 2., y, 0.], [1., 3., y, 0.]])
        return not view.check(points, self.geometry, .05)['valid']

    def test_new_full_local_column_evidence_releases_region_before_expiry(self):
        prior = surveyed_asset()
        self.observe(raw_grid(10., hit=True), observation(10.))

        no_rays = np.full((60, 60), -1, np.int8)
        static = mapped_scan(prior, stamp=10.1, cells=no_rays)
        self.assertIn(STATIC_FREE, static.layers['navigation_source'])
        self.assertTrue(self.crosses_last_position(self.observe(static)))
        self.assertTrue(self.crosses_last_position(self.observe(raw_grid(10.2))))

        partial_rays = no_rays.copy()
        partial_rays[20, 27] = 0
        partial = mapped_scan(prior, stamp=10.3, cells=partial_rays)
        self.assertIn(LOCAL_FREE, partial.layers['navigation_source'])
        unresolved = self.observe(partial)
        self.assertTrue(self.crosses_last_position(unresolved))
        self.assertFalse(self.crosses_last_position(unresolved, y=3.5))

        complete = mapped_scan(prior, stamp=10.4, cells=np.zeros_like(no_rays))
        self.assertFalse(self.crosses_last_position(self.observe(complete)))

    def test_local_capsule_publication_does_not_refresh_old_columns(self):
        self.observe(raw_grid(10.), observation(10.))
        older = self.observe(local_free_grid(10.1, 9.99))
        self.assertTrue(self.crosses_last_position(older))
        simultaneous = self.observe(local_free_grid(10.2, 10.))
        self.assertTrue(self.crosses_last_position(simultaneous))
        newer = self.observe(local_free_grid(10.3, 10.1))
        self.assertFalse(self.crosses_last_position(newer))

    def test_legacy_historical_background_is_not_a_new_column_observation(self):
        self.observe(raw_grid(10.), observation(10.))
        prior = surveyed_asset()
        historical = historical_support(legacy_grid(stamp=10.1, historical=True), prior)
        self.assertTrue(historical.layers['near_field_free'].all())
        self.assertTrue((historical.layers['navigation_source'] == LOCAL_FREE).all())
        self.assertTrue(self.crosses_last_position(self.observe(historical)))

    def test_duplicate_prediction_and_tracker_generation_do_not_clear_position(self):
        initial = raw_grid(10.)
        measured = observation(10., velocity=(0., 1.5, 0.))
        self.observe(initial, measured)
        self.observe(initial, measured)
        predicted = observation(10.4, (2.74, 2.6), last=10., velocity=(0., 1.5, 0.))
        self.assertTrue(self.crosses_last_position(self.observe(raw_grid(10.4), predicted)))
        tracker_restart = observation(10.5, (3.5, 2.8), tracker_generation=1)
        self.assertTrue(self.crosses_last_position(self.observe(raw_grid(10.5), tracker_restart)))
        self.assertFalse(self.crosses_last_position(self.observe(raw_grid(10.6, generation=1))))

    def test_later_grid_with_reused_people_packet_retains_measured_position(self):
        measured = observation(10., velocity=(0., 1.5, 0.))
        self.observe(raw_grid(10.), measured)
        self.assertTrue(self.crosses_last_position(self.observe(raw_grid(10.2), measured)))

    def test_prediction_and_repeated_scene_do_not_extend_memory(self):
        self.observe(raw_grid(10.), observation(10.))
        predicted = observation(11.1, (2.74, 3.5), last=10., velocity=(0., 1.5, 0.))
        current = scene(raw_grid(11.1), predicted)
        model = PeopleModel(current, self.settings)
        self.assertTrue(self.crosses_last_position(self.memory.observe(current, model, now=11.1)))
        self.assertFalse(self.crosses_last_position(self.memory.observe(current, model, now=11.2)))
        self.assertFalse(self.memory.has_history)

    def test_overflow_from_later_scan_does_not_extend_older_region(self):
        from navigation.planning.near_people import PersonSupport

        current = scene(raw_grid(10.))
        model = PeopleModel(current, self.settings)
        self.memory.observe(current, model, now=10.)
        for stamp, position in ((10., [2., 2.]), (10.7, [15., 15.])):
            self.memory._remember_overflow(PersonSupport((), np.array(position), .3, stamp, 'measured_track'))
        with self.assertRaisesRegex(ValueError, 'near_people_evidence_budget_exceeded'):
            self.memory.observe(current, model, now=11.19)
        self.memory.observe(current, model, now=11.2)
        self.assertEqual(list(self.memory._overflow), [10.7])

    def test_new_free_does_not_reinsert_a_repeated_detection(self):
        measured=observation(10.)
        self.observe(raw_grid(10.),measured)
        self.assertTrue(self.crosses_last_position(self.observe(raw_grid(10.1))))
        self.assertFalse(self.crosses_last_position(self.observe(local_free_grid(10.2,10.2),measured)))
        self.assertFalse(self.crosses_last_position(self.observe(raw_grid(10.3),measured)))

    def test_repeated_scan_circle_retains_the_measured_region(self):
        measured=observation(10.,(2.74,2.9),velocity=(0.,-.6,0.))
        self.observe(raw_grid(10.),measured)
        matched=raw_grid(10.2)
        matched.metadata['person_objects']=dict(method='tracked_person_circles',stamp_s=10.2,
            local_identity=['test',0,'odom'],people_source=measured['input_fingerprint'],
            objects=[dict(identity=['tracker',0,'person'],xy=[2.74,2.9],radius_m=.3,points=2)])
        self.observe(matched,measured)
        retained=self.observe(raw_grid(10.8))
        record,=retained.records
        self.assertEqual(record.stamp_s,10.2)
        self.assertTrue(self.crosses_last_position(retained,y=2.9))
        self.assertFalse(self.crosses_last_position(retained,y=2.))

    def test_verified_reobservation_allows_motion_through_previous_location(self):
        self.observe(raw_grid(10.), observation(10.))
        self.assertTrue(self.crosses_last_position(self.observe(raw_grid(10.2))))
        reacquired = self.observe(raw_grid(10.9), observation(10.9, (2.74, 3.3)))
        self.assertFalse(self.crosses_last_position(reacquired))
        self.assertFalse(self.crosses_last_position(self.observe(raw_grid(11.1))))

    def test_different_identity_at_predicted_position_cannot_clear_last_measurement(self):
        old_sensor = (1.5, 2.)
        lateral_velocity = (0., 1.75, 0.)
        # The previous person may have stopped in the blind area. A different
        # person can appear at exactly the old prediction with the same velocity.
        exact = observation(10.6, (2.9, 3.05), velocity=lateral_velocity, track_id='different')
        late = observation(10.55, (2.9, 2.9625), velocity=lateral_velocity, track_id='different')
        static = observation(10.6, (2.9, 2.66), track_id='different')
        left = observation(10.6, (2.9, 2.72), velocity=lateral_velocity, track_id='left')
        right = observation(10.6, (2.9, 3.38), velocity=lateral_velocity, track_id='right')
        alternatives = dict(left, tracks=left['tracks'] + right['tracks'],
                            input_fingerprint=fingerprint([left['input_fingerprint'], right['input_fingerprint']]))
        for name, velocity, people in (('exact', lateral_velocity, exact), ('late', lateral_velocity, late),
                                       ('two_candidates', lateral_velocity, alternatives), ('static', (0., 0., 0.), static)):
            with self.subTest(name=name):
                self.memory.clear()
                first = observation(10., (2.9, 2.), velocity=velocity, sensor_xy=old_sensor)
                self.observe(raw_grid(10., sensor_xy=old_sensor), first)
                self.assertTrue(self.crosses_last_position(self.observe(raw_grid(10.55))))
                self.assertTrue(self.crosses_last_position(self.observe(raw_grid(10.6), people)))
                self.assertTrue(self.crosses_last_position(self.observe(raw_grid(10.7), people)))

    def test_rewind_discards_a_previous_playback_branch(self):
        self.observe(raw_grid(10.), observation(10.))
        self.assertTrue(self.crosses_last_position(self.observe(raw_grid(10.2))))
        self.assertFalse(self.crosses_last_position(self.observe(raw_grid(9.9))))
        self.assertFalse(self.crosses_last_position(self.observe(raw_grid(10.2))))

    def test_local_safety_records_scene_with_no_motion_candidate(self):
        guard = LocalSafety(self.geometry, self.motion, .05, simulation=True)
        req = request('local', goal=[4., 2.])

        def feedback(stamp):
            return dict(status='valid', source='measured', pose=[2.2, 2., 0.], velocity=[0., 0.],
                        stamp_s=stamp, clock_domain=_CLOCK, local_identity=['test', 0, 'odom'])

        first = scene(raw_grid(10.), observation(10.))
        result = guard.gate(None, req, first, feedback(10.), now=10., clock_domain=_CLOCK, dt=.1)
        self.assertEqual(result['reason'], 'planner_unavailable')

        def gate(snapshot):
            current = scene(snapshot)
            now = current.record['as_of']
            proposal = dict(status='candidate', control_mode='dwa', velocity=[.5, 0.],
                            request_binding=fingerprint(req), scene_binding=current.record['input_fingerprint'],
                            trajectory_as_of=now, trajectory_binding='synthetic')
            return guard.gate(proposal, req, current, feedback(now), now=now, clock_domain=_CLOCK, dt=.1)

        blocked = gate(raw_grid(10.2))
        self.assertEqual((blocked['state'], blocked['reason'], blocked['velocity']),
                         ('stop_request', 'retained_people_collision', [0., 0.]), blocked)
        allowed = gate(raw_grid(11.2))
        self.assertEqual((allowed['state'], allowed['velocity']), ('allowed', [.5, 0.]), allowed)

    def test_shadow_safety_sees_person_before_any_goal_or_packet(self):
        fixture = shadow_packet_fixture()
        packet = dict(fixture.packet, proposal=dict(fixture.packet['proposal'], velocity=[.5, 0.]))
        packet['packet_binding'] = fingerprint({key: value for key, value in packet.items() if key != 'packet_binding'})

        def run(with_person, *, tick_before_goal=True):
            safety = ShadowSafety(fixture.config, fixture.motion, fixture.geometry, clock_domain=_CLOCK)
            if with_person:
                stamp = 9.1 if tick_before_goal else 9.8
                people = observation(stamp, (2.54, 2.))
                first = scene(raw_grid(stamp), people)
                safety.push_grid(first.geometry, mono=stamp-8.)
                safety.push_record(first.record)
                safety.push_people(people)
                if tick_before_goal:
                    self.assertEqual(safety.tick(stamp, mono=stamp-8.)['reason'], 'no_active_goal')
            safety.command('goal', fixture.req)
            safety.push_grid(fixture.scene.geometry, mono=2.)
            safety.push_record(fixture.scene.record)
            safety.push_people(observation(10., None))
            for row in fixture.rows:
                safety.push_state(row, mono=2.)
            safety.push_packet(packet, mono=2.)
            return safety.tick(10., mono=2.)

        allowed = run(False)
        self.assertEqual(allowed['state'], 'allowed', allowed)
        for tick_before_goal in (True, False):
            with self.subTest(tick_before_goal=tick_before_goal):
                blocked = run(True, tick_before_goal=tick_before_goal)
                self.assertEqual((blocked['state'], blocked['reason']),
                                 ('stop_request', 'retained_people_collision'), blocked)

    def test_execution_gate_covers_braking_response_after_loss(self):
        motion = load_motion_config(profile='trial')
        motion.update(parameters_assumed=False, collision_backend='cpu', collision_library=None,
                      execution_max_longitudinal_speed_mps=motion['max_forward_mps'],
                      execution_max_angular_rps=motion['max_angular_rps'])
        geometry = VehicleGeometry(self.geometry.footprint, np.eye(4), source='synthetic', assumed=False)
        guard = LocalSafety(geometry, motion, .05, execution=True)
        req = request('local', goal=[4., 2.])

        def feedback(stamp):
            return dict(status='valid', source='measured', pose=[2., 2., 0.], velocity=[.6, 0.],
                        stamp_s=stamp, clock_domain=_CLOCK, local_identity=['test', 0, 'odom'])

        observed = scene(raw_grid(10.), observation(10., (2.96, 2.)))
        guard.gate(None, req, observed, feedback(10.), now=10., clock_domain=_CLOCK, dt=.1)
        lost = scene(raw_grid(10.2))
        proposal = dict(status='candidate', control_mode='dwa', velocity=[.6, 0.],
                        request_binding=fingerprint(req), scene_binding=lost.record['input_fingerprint'],
                        trajectory_as_of=10.2, trajectory_binding='synthetic')
        result = guard.gate(proposal, req, lost, feedback(10.2), now=10.2, clock_domain=_CLOCK, dt=.1)
        self.assertEqual((result['state'], result['reason'], result['motion_sweep']['prediction_model']),
                         ('stop_request', 'retained_people_collision', 'braking_response'), result)
