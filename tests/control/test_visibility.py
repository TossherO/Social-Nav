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
from scripts.pedestrian_avoidance_review import simulate as sim
from scripts.pedestrian_avoidance_review.near_simulation import CASES, CLEARING, ONCOMING, dense_holdout


def geometry():
    profile, _, _ = load_vehicle_profile(sim.PROFILE, load_motion_config(sim.PROFILE), require_execution=True)
    return profile


def test_blind_actor_has_no_detection_or_scan_occupancy():
    case = next(case for case in CASES if case.name == 'blind_side_emerges')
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
    case = sim.Scenario('independent', 'independent', (sim.Actor(3.70, 4.80),),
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
    case = sim.Scenario('late', 'late', (sim.Actor(4.05, 4.8),),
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


def test_delayed_reference_uses_plant_feedback_at_scan_capture():
    vehicle, motion, _ = load_vehicle_profile(sim.PROFILE, load_motion_config(sim.PROFILE), require_execution=True)
    motion['collision_backend'] = 'cpu'
    planning = load_config()
    planning['motion_constraints'] = planning_motion_constraints(motion)
    update = sim.ReferenceRuntime.update
    command = DwaController.command
    case = replace(CLEARING, control_phase_s=.012, decision_s=.04, write_s=.013)
    delayed_updates = []
    control_updates = []

    def observe_reference(owner, request, scene, feedback, asset, *, now):
        stamp = scene.record['as_of']
        if stamp < now:
            delayed_updates.append(now)
            assert feedback['stamp_s'] == stamp
            assert reference_start_motion(feedback, scene, motion) is not None
            np.testing.assert_allclose(feedback['pose'], vehicle.pose(scene.record['localization']['world_from_lidar']))
        return update(owner, request, scene, feedback, asset, now=now)

    def observe_control(control, request, scene, feedback, reference, *, now, **kwargs):
        control_updates.append(now)
        assert np.isclose(feedback['stamp_s'] + case.control_phase_s, now)
        return command(control, request, scene, feedback, reference, now=now, **kwargs)

    with patch.object(sim.ReferenceRuntime, 'update', observe_reference), \
            patch.object(DwaController, 'command', observe_control):
        run = sim.run(case, planning, motion, vehicle, .5)
    for frame in run['frames']:
        event = frame['result']['command_timing']
        assert np.isclose(event['checked_s'] - event['decision_s'], case.decision_s)
        assert np.isclose(event['issued_s'] - event['checked_s'], case.write_s)
    assert any(now in control_updates for now in delayed_updates)


def test_coasting_does_not_refresh_measurement_and_expired_reacquisition_gets_new_id():
    case = sim.Scenario('coast', 'coast', (sim.Actor(4.5, 4.33, ((0., 3., .2, 0.),)),),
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
    actuation = sim.Actuation(np.array([.5, 0.]), .27)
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


def test_oncoming_control_and_mirror_share_the_same_approach():
    cases = {case.name: case for case in ONCOMING}
    assert len(cases) == len(ONCOMING) == 16
    late = cases['head_on_step_22']
    assert late.actors == cases['head_on_step_22_10hz'].actors
    times = np.arange(0., 6., .1)
    xy = late.actors[0].at(times)
    mirror = cases['head_on_step_22_mirror'].actors[0].at(times)
    np.testing.assert_allclose(xy[:, 0], mirror[:, 0])
    np.testing.assert_allclose(xy[:, 1] + mirror[:, 1], 8.)
    np.testing.assert_allclose(xy[times <= 2.2], cases['head_on_uncooperative'].actors[0].at(times[times <= 2.2]))


def test_dense_holdout_is_reproducible_and_includes_more_than_four_people():
    assert len(CASES) == len({case.name for case in CASES}) == 39
    fixture = dense_holdout(4319)
    assert fixture == dense_holdout(4319)
    assert fixture.actors != dense_holdout(7027).actors
    assert fixture.phase == 'held_out'
    assert len(fixture.actors) > 4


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
        memory = NearPeopleMemory(observations.geometry, load_motion_config(sim.PROFILE), settings)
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
    clear_case = sim.Scenario('free', 'free', (), walls=CLEARING.walls)
    blocked_case = sim.Scenario('shadow', 'shadow', (sim.Actor(3.46, 4.33),), walls=CLEARING.walls)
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
