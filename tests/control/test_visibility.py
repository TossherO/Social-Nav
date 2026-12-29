import unittest
from dataclasses import replace
from unittest.mock import patch

import numpy as np

from navigation.control.dwa import DwaController
from navigation.control.vehicle import load_vehicle_profile
from navigation.planning.inputs import load_config
from navigation.planning.motion import load_motion_config, planning_motion_constraints, reference_start_motion
from navigation.planning.near_people import NearPeopleMemory
from navigation.planning.people import PeopleModel
from perception.environment.flat_map import CURRENT_HIT, LOCAL_FREE, STATIC_FREE
from perception.environment.person_objects import circle_indices
from simulation import sensors as sim
from simulation import engine
from simulation.scenarios import CASES, MAPS, Scenario, scenario, pairs
from simulation.records import unimpeded, evaluate, interaction_metrics
from simulation.crowd import Crowd


class Target:
    """A single analytic sensor input, independent of the walker integrator."""

    def __init__(self, x, y, vx=0., start=0.):
        self.x, self.y, self.vx, self.start = x, y, vx, start

    def at(self, t):
        dx = np.maximum(np.asarray(t) - self.start, 0.) * self.vx
        return np.stack((self.x + dx, self.y + np.zeros_like(dx)), axis=-1)


CLEARING = Scenario('moving', 'moving', (Target(4.15, 4., .73, 4.),), walls=(3.35, 4.65))


def geometry():
    profile, _, _ = load_vehicle_profile(engine.PROFILE, load_motion_config(engine.PROFILE), require_execution=True)
    return profile


def test_blind_actor_has_no_detection_or_scan_occupancy():
    case = Scenario('blind', 'blind', (Target(2.73, 4.76),))
    observations = sim.Observations(case, geometry(), .30)
    pose = np.asarray(case.start)
    assert observations.scene(0., pose) is None
    for time in (.1, .2, .3):
        scene = observations.scene(time, pose)
    assert scene.record['people']['data']['tracks'] == []
    assert observations.audit['echo_count'] == 0
    actor = case.actors[0].at(observations.audit['scan']['capture_s'])
    cells = circle_indices(scene.geometry, actor, observations.radius)
    assert not np.any(scene.geometry.layers['navigation_source'].flat[cells] == CURRENT_HIT)


def test_scan_support_is_independent_of_detection_and_bound_to_capture_pose():
    case = Scenario('independent', 'independent', (Target(3.70, 4.80),),
                        observation_period_s=.2, observation_latency_s=.27, background_latency_s=.05)
    observations = sim.Observations(case, geometry(), .30)
    assert observations.scene(0., np.array([2., 4., 0.])) is None
    for time in (.1, .2, .3):
        scene = observations.scene(time, np.asarray([2., 4., np.pi]))
        if time == .1:
            assert observations.audit['echo_count'] == 1
            assert observations.audit['background_actor_ids'] == ['1']
            assert observations.audit['matched_echo_count'] == 0
            assert scene.record['people']['status'] == 'missing'
            cells = circle_indices(scene.geometry, case.actors[0].at(0.), observations.radius)
            occupied = np.count_nonzero(scene.geometry.layers['navigation_source'].flat[cells] == CURRENT_HIT)
            assert 0 < occupied < len(cells)
            np.testing.assert_array_equal(scene.geometry.metadata['world_from_lidar'],
                                          observations.world_from_lidar([2., 4., 0.]))
    assert observations.audit['detections'] == dict(capture_s=0., available_s=.27)
    assert scene.record['people']['data']['tracks'] == []


def test_seeded_gaps_are_paired_without_hiding_scan_returns():
    case = Scenario('gaps', 'gaps', (Target(4.1, 4.),), timing_seed=26, missed_detection_rate=.15)
    def replay():
        obs = sim.Observations(case, geometry(), .30)
        history = []
        for step in range(32):
            scene = obs.scene(step * .1, case.start)
            if scene is None:
                continue
            assert obs.audit['echo_count'] == 1
            stamp = obs.audit['detections']['capture_s']
            track = scene.record['people']['data']['tracks']
            if not obs.audit['measured'] and track:
                assert track[0]['last_observed_stamp_s'] < sim.CLOCK_OFFSET + stamp
            history.append((stamp, bool(obs.audit['measured'])))
        return history
    trace = replay()
    assert trace == replay()
    assert {seen for _, seen in trace} == {False, True}


def test_unmatched_scan_keeps_tracks_and_enters_map_at_capture_time():
    case = Scenario('unmatched', 'unmatched', (Target(4.1, 4.),), association_outage_s=(.1, .2))
    observations = sim.Observations(case, geometry(), .30)
    observations.scene(0., case.start)
    for t in (.1, .2, .3):
        scene = observations.scene(t, case.start)
        assert observations.audit['measured'] == {'1': '1'}
        assert observations.audit['echo_count'] == 1
        assert observations.audit['matched_echo_count'] == (t != .2)
        if t == .2:
            cells = circle_indices(scene.geometry, case.actors[0].at(.1), .3)
            assert np.any(scene.geometry.layers['navigation_source'].flat[cells] == CURRENT_HIT)


def test_measured_envelopes_use_sensor_bearing_and_detector_crop():
    transform = np.eye(4)
    def point(radius, degrees):
        angle = np.radians(degrees)
        return radius * np.array([np.cos(angle), np.sin(angle)])

    radar = sim.BACKGROUND_COVERAGE
    detector = sim.DETECTION_COVERAGE
    assert detector.sees(point(2., -120.), transform)
    assert radar.sees(point(2., 132.), transform)
    assert not detector.sees(point(2., 132.), transform)
    assert not radar.sees(point(2., -132.), transform)
    assert radar.sees([1.10, 0.], transform)
    assert not radar.sees([.90, 0.], transform)
    assert not detector.sees([1.10, 0.], transform)
    assert detector.sees([14., 9.], transform)
    assert not detector.sees([-5., 8.], transform)
    assert not detector.sees([1., 10.], transform)


def test_late_tracker_packet_cannot_rewrite_the_same_scan():
    case = Scenario('late', 'late', (Target(4.05, 4.8),),
                        observation_latency_s=.27, background_period_s=.4, background_latency_s=.05)
    observations = sim.Observations(case, geometry(), .30)
    pose = np.asarray(case.start)
    assert observations.scene(0., pose) is None
    first = observations.scene(.1, pose)
    observations.scene(.2, pose)
    late = observations.scene(.3, pose)
    assert first.record['people']['status'] == 'missing'
    assert late.record['people']['status'] == 'valid'
    assert first.geometry.metadata['snapshot_id'] == late.geometry.metadata['snapshot_id']
    assert first.record['as_of'] == late.record['as_of'] == 10.
    assert 'person_objects' not in first.geometry.metadata
    assert late.geometry.metadata['person_objects']['objects'][0]['identity'][-1] == '1'
    assert first.geometry.layers['navigation_source'] is late.geometry.layers['navigation_source']


def test_delay_and_loss_preserve_capture_time_and_an_interior_wall_occludes_both_sensors():
    case = Scenario('wall', 'wall', (Target(6., 4.),), blocks=((4., 3., 4.2, 5.),),
                        observation_period_s=.1, observation_latency_s=.1,
                        background_period_s=.1, background_latency_s=.1,
                        slow_ticks=(1,), dropped_ticks=(2,))
    pose = np.asarray(case.start)
    obs = sim.Observations(case, geometry(), .30)
    assert obs.scene(0., pose) is None
    for t, stamp in ((.1, 10.), (.2, 10.), (.3, 10.1), (.4, 10.3)):
        scene = obs.scene(t, pose)
        assert np.isclose(scene.record['as_of'], stamp)
        assert scene.record['people']['data']['tracks'] == []
        assert obs.audit['echo_count'] == 0
    xy = pose[:2]
    rays = np.array([[1., 0.], [0., 1.], [1., 1.], [-1., 0.]])
    np.testing.assert_allclose(sim.wall_intersection(xy, rays, case.blocks), [2., np.inf, np.inf, np.inf])
    _, _, wall, _ = engine.truth(case, np.array([4., 4., .2]), np.zeros(2), np.zeros(2), 0., geometry(), .30)
    assert np.all(wall <= 0.)


def test_delayed_reference_uses_plant_feedback_at_scan_capture():
    vehicle, motion, _ = load_vehicle_profile(engine.PROFILE, load_motion_config(engine.PROFILE), require_execution=True)
    motion['collision_backend'] = 'cpu'
    planning = load_config()
    planning['motion_constraints'] = planning_motion_constraints(motion)
    update = engine.ReferenceRuntime.update
    command = DwaController.command
    case = replace(scenario("corridor", "crossing", 1), control_phase_s=.012, decision_s=.04, write_s=.013)
    delayed_updates = []
    control_updates = []

    def observe_reference(owner, request, scene, feedback, asset, *, now, route_index=0):
        assert route_index == 0
        stamp = scene.record['as_of']
        if stamp < now:
            delayed_updates.append(now)
            assert feedback['stamp_s'] == stamp
            assert reference_start_motion(feedback, scene, motion) is not None
            np.testing.assert_allclose(feedback['pose'], vehicle.pose(scene.record['localization']['world_from_lidar']))
        return update(owner, request, scene, feedback, asset, now=now, route_index=route_index)

    def observe_control(control, request, scene, feedback, reference, *, now, **kwargs):
        control_updates.append(now)
        assert np.isclose(feedback['stamp_s'] + case.control_phase_s, now)
        return command(control, request, scene, feedback, reference, now=now, **kwargs)

    with patch.object(engine.ReferenceRuntime, 'update', observe_reference), \
            patch.object(DwaController, 'command', observe_control):
        run = engine.run(case, planning, motion, vehicle, .5)
    for frame in run['frames']:
        event = frame['result']['command_timing']
        assert np.isclose(event['checked_s'] - event['decision_s'], case.decision_s)
        assert np.isclose(event['issued_s'] - event['checked_s'], case.write_s)
    assert any(now in control_updates for now in delayed_updates)


def test_coasting_does_not_refresh_measurement_and_expired_reacquisition_gets_new_id():
    case = Scenario('coast', 'coast', (Target(4.5, 4.33, .2),),
                        observation_period_s=.2, observation_latency_s=.27)
    observations = sim.Observations(case, geometry(), .30)
    visible = observations.world_from_lidar([2., 4., 0.])
    rear = observations.world_from_lidar([2., 4., np.pi])
    first, _ = observations.capture_people(0., visible)
    observations.capture_people(.2, visible)
    coast, measured = observations.capture_people(.4, rear)
    track = coast['tracks'][0]
    assert track['track_id'] == first['tracks'][0]['track_id']
    assert track['last_observed_stamp_s'] == 10.2
    assert measured == {}
    np.testing.assert_allclose(track['box'][0], 4.58)
    expired, _ = observations.capture_people(1.8, rear)
    assert expired['tracks'] == []
    reacquired, _ = observations.capture_people(2., visible)
    assert reacquired['tracks'][0]['track_id'] != track['track_id']
    assert reacquired['tracks'][0]['velocity_xyz_mps'] is None


def test_actuator_holds_previous_target_and_applies_subtick_delay():
    actuation = engine.Actuation(np.array([.5, 0.]), .27)
    first = actuation.send(0., [.3, 0.], None)
    second = actuation.send(.1, [0., 0.], 'motion_sweep_occupied')
    assert first['applied_s'] is None
    assert second['applied_s'] is None
    intervals = list(actuation.intervals(.2, .4))
    np.testing.assert_allclose([interval[0] for interval in intervals], [.2, .27, .37])
    np.testing.assert_allclose([interval[1] for interval in intervals], [.07, .10, .03])
    assert [interval[2][0] for interval in intervals] == [.5, .3, 0.]
    assert first['applied_s'] == .27
    assert second['applied_s'] == .37


def test_paired_matrix_and_counterfactual():
    assert len(MAPS) == 4
    for layout in MAPS:
        cases = [scenario(layout, name, 42) for name in CASES]
        assert [len(c.actors) for c in cases] == [1, 1, 1, 1, 1, 2, 2, 5]
        for case in cases:
            Crowd(case, .3)
        passing = scenario(layout, 'overtake', 42)
        scene = replace(passing, actors=Crowd(passing, .3).walkers)
        obs = sim.Observations(scene, geometry(), .3)
        obs.scene(-.1, scene.start)
        view = obs.scene(0., scene.start)
        assert obs.audit['measured'] == {'1': '1'}
        assert len(PeopleModel(view, load_config()['people']).delegated) == 1
    case = scenario('corridor', 'head_on', 42)
    assert case == scenario('corridor', 'head_on', 42)
    assert case != scenario('corridor', 'head_on', 43)
    free, _ = unimpeded(case, .3, 6.)
    crowd = Crowd(case, .3)
    walker, = crowd.walkers
    for k in range(60):
        crowd.step(.1*k, (np.array([6.5, 4.]), np.zeros(2), .33))
    assert np.linalg.norm(walker.xy - free[-1, 0]) > .1
    with np.testing.assert_raises(ValueError):
        walker.at(6.1)


def test_short_window_controls_also_commit_a_command():
    case = scenario('junction', 'pause_hold', 211)
    for policy in ('baseline', 'prediction'):
        result = engine.run(case, *engine.settings(), .5, algorithm=policy)
        assert result['control_reasons'].get('candidate', 0) > 0


def test_contact_trace_ends_at_first_overlap_and_retains_censored_delays():
    case = replace(scenario('hall', 'head_on', 42), start=(10.1, 4., 0.))
    result = engine.run(case, *engine.settings(), .3)
    data = evaluate(result, *unimpeded(case, .3, .3))
    assert result['outcome'] == 'contact'
    assert result['collision_s'] == data['time_s'][-1] == result['frames'][-1]['t']
    assert result['walker_delay_s'] == [None]
    interaction_metrics(case, geometry(), .3, data, dict(arrival_s=12., path_length_m=8.), result)
    assert result['robot_delay_s'] is None and result['recovery_s'] is None


def test_interaction_suite_stages_and_reactions_are_causal():
    assert len(set(pairs('all'))) == 57
    assert len(pairs('interaction')) == 25
    for layout, name in pairs('interaction'):
        case = scenario(layout, name, 42)
        Crowd(case, .3)
        assert case == scenario(layout, name, 42)
    case = scenario('junction', 'pause_short', 42)
    group = Crowd(case, .3)
    for i in range(90):
        group.step(i * .1)
    pause, restart = group.walkers[0].events
    assert pause['action'] == 'pause' and restart['action'] == 'resume'
    assert np.isclose(restart['t'] - pause['t'], case.actors[0].pause_s)
    # A return to the starting point cannot complete the walk before the stop.
    through, back = [unimpeded(scenario('junction', name, 42), .3, 15.)[0][:, 0, 1]
                     for name in ('pause_resume', 'pause_return')]
    np.testing.assert_array_equal(through[:91], back[:91])
    assert abs(back[90] - 4.) < .1 and (through[-1] - 4.) * (back[-1] - 4.) < 0.
    assert scenario('tight_junction', 'pause_narrow', 42).actors == scenario('junction', 'pause_long', 42).actors
    assert scenario('junction', 'pause_unmatched', 42).actors == scenario('junction', 'pause_hold', 42).actors
    case = scenario('junction', 'cross_yield', 42)
    free, with_chair = Crowd(case, .3), Crowd(case, .3)
    for i in range(60):
        free.step(i * .1)
        with_chair.step(i * .1, (np.array([2. + .5*i*.1, 4.]), np.array([.5, 0.]), .6))
    assert not free.walkers[0].events
    assert with_chair.walkers[0].events[0]['action'] == 'yield'


def test_crossing_controls_isolate_timing_and_gap():
    def times(name):
        case = scenario('junction', name, 42)
        xy, _ = unimpeded(case, .3, 15.)
        return np.argmin(abs(xy[:, :, 1] - 4.), axis=0) * .1
    early, sync, late, fast = [times('cross_' + name)[0] for name in ('early','sync','late','fast')]
    assert early + 1.5 < sync < late - 1.5 and abs(sync - fast) < .2
    short, opened = times('cross_gap_short'), times('cross_gap_open')
    assert short[0] == opened[0] and short[1] - short[0] < 3. and opened[1] - opened[0] > 7.
    assert scenario('narrow', 'follow_narrow', 42).actors == scenario('hall', 'follow_open', 42).actors


def capture(observations, seconds, pose, people=None):
    meta, echoes, points, reach = observations.capture_scan(seconds, observations.world_from_lidar(pose))
    scene = observations.assemble(meta, list(echoes.values()), people, points, reach)
    scene.verify_navigation(asset=observations.static_asset, check_asset=True)
    return scene


def test_newer_complete_dense_capture_clears_only_the_departed_circle():
    observed_pose = [2., 4., 0.]
    stopped_pose = [2.212, 4., 0.]
    old_xy = CLEARING.actors[0].at(0.)
    # Isolate free-column release across the full synthetic scan sequence.
    settings = dict(load_config()['people'], max_track_age_s=15.)
    for pattern in sim.SCAN_PATTERNS:
        observations = sim.Observations(CLEARING, geometry(), .30, scan_pattern=pattern)
        memory = NearPeopleMemory(observations.geometry, load_motion_config(engine.PROFILE), settings)
        packet, _ = observations.capture_people(0., observations.world_from_lidar(observed_pose))
        first = capture(observations, 0., observed_pose, packet)
        assert memory.observe(first, PeopleModel(first, settings), now=10.).records == ()

        blocked = capture(observations, 2., stopped_pose)
        partial = capture(observations, 4.8, stopped_pose)
        complete = capture(observations, 14., stopped_pose)
        for scene in (blocked, partial):
            retained = memory.observe(scene, PeopleModel(scene, settings), now=scene.record['as_of'])
            assert retained.records[0].stamp_s == 10.
        old = circle_indices(complete.geometry, old_xy, observations.radius)
        partial_codes = partial.geometry.layers['navigation_source'].flat[old]
        proof = complete.geometry.layers['navigation_source'].flat[old]
        final = memory.observe(complete, PeopleModel(complete, settings), now=24.)
        if pattern == 'dense':
            assert np.any(partial_codes == LOCAL_FREE)
            assert not np.all(partial_codes == LOCAL_FREE)
            assert np.all(proof == LOCAL_FREE)
            assert np.all(complete.geometry.layers['navigation_source_stamp'].flat[old] == 24.)
            assert final.records == ()
        else:
            assert np.all(proof == STATIC_FREE)
            assert final.records[0].stamp_s == 10.


def test_filtered_first_hit_within_the_blind_zone_still_blocks_new_free_columns():
    stopped_pose = [2.212, 4., 0.]
    target_xy = CLEARING.actors[0].at(0.)
    clear_case = Scenario('free', 'free', (), walls=CLEARING.walls)
    blocked_case = Scenario('shadow', 'shadow', (Target(3.46, 4.33),), walls=CLEARING.walls)
    clear = capture(sim.Observations(clear_case, geometry(), .30, scan_pattern='dense'), 14., stopped_pose)
    observations = sim.Observations(blocked_case, geometry(), .30, scan_pattern='dense')
    blocked = capture(observations, 14., stopped_pose)
    _, echoes, _, reach = observations.capture_scan(14., observations.world_from_lidar(stopped_pose))
    assert echoes == {}
    assert reach[round(-sim.BACKGROUND_COVERAGE.azimuth_deg[0] / sim.SCAN_AZIMUTH_STEP_DEG)] == 0.
    target = circle_indices(clear.geometry, target_xy, .30)
    assert np.all(clear.geometry.layers['navigation_source'].flat[target] == LOCAL_FREE)
    assert not np.any(blocked.geometry.layers['navigation_source'].flat[target] == LOCAL_FREE)


def test_out_of_range_wall_without_a_first_return_does_not_emit_rays():
    coverage = sim.SensorCoverage(1., (-5., 5.), far_m=2.)
    points, echoes, reach = sim.scan_returns(coverage, np.eye(4), [(-5., -5.), (5., 5.)], [], .30, [0.])
    assert points.shape == (0, 3)
    assert echoes == {}
    assert not np.any(reach)


def load_tests(loader, tests, pattern):
    return unittest.TestSuite(unittest.FunctionTestCase(test) for name, test in globals().items()
                              if name.startswith('test_'))
