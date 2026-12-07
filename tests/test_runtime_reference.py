import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock
import numpy as np
from navigation.planning.footprint import VehicleGeometry
from navigation.planning.inputs import load_config
from navigation.planning.motion import load_motion_config
from navigation.planning.reference import ReferenceRuntime
from navigation.planning.runtime import ReferenceQuery, Worker
from perception.environment.layers import GridSnapshot, load_config as environment_config
from perception.environment.scene import assemble_scene
from runtime.control import ControlLoop
from tests.navigation_fixtures import FakeWorker, asset, bundle, mapped_scan, request, surveyed_asset


def reference_fixture():
    cfg=load_config();cfg['algorithm']='hybrid_astar';cfg['local_replanning']['enabled']=False
    cfg['pose_search']['native_library']=str(Path(__file__).resolve().parents[1]/'outputs/runtime/build/planning/libsocial_nav_pose_search.so')
    geometry=VehicleGeometry([[-.2,-.2],[.2,-.2],[.2,.2],[-.2,.2]],np.eye(4),source='synthetic')
    feedback=dict(status='valid',source='synthetic_actual_plant',pose=[2.,2.,0.],velocity=[0.,0.],stamp_s=10.,
        clock_domain='synthetic',local_identity=['test',0,'odom'])
    return SimpleNamespace(cfg=cfg,motion=load_motion_config(),geometry=geometry,scene=bundle(),
        req=request('local',goal=[4.,2.,0.],goal_behavior='stop'),feedback=feedback)


class SearchSceneTests(unittest.TestCase):
    def test_fused_scene_reuses_host_evidence_with_or_without_expiry(self):
        from perception.environment.navigation import safety_capsule
        from perception.environment.obstacle_memory import EXPIRY_LAYER

        config = dict(environment_config(), window_m=6.)
        asset = surveyed_asset()
        reference_fields = ('coverage', 'ground_support', 'last_observed', 'current_obstacle_hits')
        for expiry, person_background in ((False, False), (False, True), (True, False), (True, True)):
            with self.subTest(expiry=expiry, person_background=person_background):
                cells = np.zeros((60,60),np.int8)
                if expiry:
                    cells[25,25] = -1
                fused = mapped_scan(asset,config=config,stamp=10.1,position=(3.,3.,0.),cells=cells,expiry=cells == -1)
                if person_background:
                    fused.layers['person_background_free'] = np.zeros(cells.shape,bool)
                    fused.layers['person_background_free'].flags.writeable = False
                host = safety_capsule(fused, extra_fields=reference_fields)
                scene = assemble_scene(host, clock_domain='synthetic', settings=config['scene'], stamp_ns=10100000000)
                device = SimpleNamespace(metadata=fused.metadata, _layers=fused.layers, materialize=Mock())
                search = ControlLoop._search_scene(SimpleNamespace(device=device), scene)
                self.assertIs(search.verify(), scene)
                device.materialize.assert_not_called()
                dates = search.geometry.layers['navigation_source_stamp']
                self.assertEqual(np.count_nonzero(dates == 10.1),3600-expiry)
                self.assertEqual(dates[25,25],1. if expiry else 10.1)
                self.assertEqual(search.record['stamp_ns'], 10100000000)
                self.assertEqual(search.record['as_of'], 10.1)
                self.assertEqual(search.geometry.layers[EXPIRY_LAYER][25,25],expiry)
                self.assertTrue(all(not layer.flags.writeable for layer in search.geometry.layers.values()))

                partial = GridSnapshot(host.metadata, {k:v for k,v in host.layers.items() if k != 'coverage'})
                bound = assemble_scene(partial, clock_domain='synthetic', settings=config['scene'], stamp_ns=10100000000)
                device.materialize.return_value = GridSnapshot(fused.metadata, {'coverage': fused.layers['coverage']})
                extended = ControlLoop._search_scene(SimpleNamespace(device=device, metrics=None), bound).verify()
                device.materialize.assert_called_once_with(consumer='reference_search', fields=['coverage'], metrics=None)
                self.assertEqual(extended.record, search.record)
                self.assertEqual(extended.geometry.layers.keys(), host.layers.keys())

    def test_unfused_scene_downloads_only_missing_search_fields(self):
        from perception.environment.obstacle_memory import EXPIRY_LAYER
        from tests.test_environment_navigation import observation
        from tests.test_environment_scene import person, rgb

        raw = observation()
        raw.layers.update(person_background_free=np.zeros((60, 60), bool),
                          current_obstacle_hits=np.zeros((60, 60), bool),
                          **{EXPIRY_LAYER: np.zeros((60, 60), bool)})
        for layer in raw.layers.values():
            layer.flags.writeable = False
        fields = ('occupancy', 'person_background_free', EXPIRY_LAYER, 'last_observed', 'near_field_free',
                  'current_obstacle_hits')
        host = GridSnapshot(raw.metadata, {name: raw.layers[name] for name in fields})
        detection = dict(person(), localization_binding=dict(session_id='test', generation=0, frame_id='odom'))
        scene = assemble_scene(host, clock_domain='synthetic', settings=environment_config()['scene'],
                               stamp_ns=10000000000, people=detection, rgb=rgb())
        extra = {name: raw.layers[name] for name in ('ground_support', 'coverage')}
        materialize = Mock(return_value=GridSnapshot(raw.metadata, extra))
        device = SimpleNamespace(metadata=dict(raw.metadata), _layers=raw.layers, materialize=materialize)
        loop = SimpleNamespace(device=device, metrics=None)
        search = ControlLoop._search_scene(loop, scene).verify()
        materialize.assert_called_once_with(consumer='reference_search', fields=list(extra), metrics=None)
        self.assertEqual(search.record['health'], 'valid')
        self.assertEqual(search.record['as_of'], scene.record['as_of'])
        self.assertEqual(search.record['stamp_ns'], scene.record['stamp_ns'])
        self.assertEqual(search.record['clock_domain'], scene.record['clock_domain'])
        self.assertEqual(search.record['people'], scene.record['people'])
        self.assertIs(search.rgb, scene.rgb)
        self.assertNotEqual(search.record['input_fingerprint'], scene.record['input_fingerprint'])
        for name in fields:
            self.assertIs(search.geometry.layers[name], host.layers[name])
        self.assertTrue(all(not layer.flags.writeable for layer in search.geometry.layers.values()))
        self.assertIs(ControlLoop._search_scene(loop, search), search)
        self.assertEqual(materialize.call_count, 1)
        for name, value in (('stamp_s', 11.), ('generation', 1)):
            with self.subTest(name=name):
                device.metadata = dict(raw.metadata, **{name: value})
                with self.assertRaisesRegex(ValueError, 'Reference/device observation mismatch'):
                    ControlLoop._search_scene(loop, scene)
        self.assertEqual(materialize.call_count, 1)
        device.metadata = dict(raw.metadata)
        scene.record['stamp_ns'] += 1
        with self.assertRaisesRegex(ValueError, 'Scene metadata changed after observation binding'):
            ControlLoop._search_scene(loop, scene)


class SharedReferenceTests(unittest.TestCase):
    def test_stale_reference_recheck_retries_on_next_fresh_scene(self):
        from tests.navigation_fixtures import scene_at

        fixture = reference_fixture()
        source = asset()
        req = request('mapped', goal=[4., 2., 0.], goal_behavior='stop')
        with ReferenceRuntime(fixture.cfg, fixture.motion, fixture.geometry,
                              worker_factory=FakeWorker) as runtime:
            runtime.update(req, fixture.scene, None, source, now=10.)
            runtime.tick(now=10., clock_domain='synthetic')
            job = runtime.worker.job
            envelope = ReferenceQuery(runtime.planning, fixture.geometry).query(job, fixture.scene, source)
            self.assertEqual(envelope['result']['status'], 'path_found')
            runtime.worker.reply(envelope)
            latest = scene_at(10.1)
            runtime.update(req, latest, None, source, now=10.1)
            with unittest.mock.patch.object(runtime, '_new_geometry_issue',
                    side_effect=ValueError('navigation_prior_future_or_stale')):
                runtime.tick(now=10.1, clock_domain='synthetic')
            self.assertIsNone(runtime.worker.job)
            self.assertEqual(runtime.retry_after_observation, 10.1)
            runtime.update(req, scene_at(10.2), None, source, now=10.2)
            runtime.tick(now=10.2, clock_domain='synthetic')
            self.assertIsNotNone(runtime.worker.job)
            self.assertEqual(runtime.worker.job['scene'].record['as_of'], 10.2)

    def test_standalone_reference_runtime_uses_shared_worker(self):
        fixture=reference_fixture()
        runtime=ReferenceRuntime(fixture.cfg,fixture.motion,fixture.geometry)
        try:
            deadline=time.monotonic()+10
            while not runtime.worker.ready:
                runtime.worker.poll()
                if time.monotonic()>deadline:self.fail('CPU reference worker startup exceeded its budget')
                time.sleep(.01)
            self.assertTrue(runtime.update(fixture.req,fixture.scene,fixture.feedback,now=10.,clock_rate=.001))
            deadline=time.monotonic()+5
            while runtime.current is None:
                status=runtime.tick(now=10.,clock_domain='synthetic')
                if time.monotonic()>deadline:self.fail('Standalone reference did not become ready: '+str(status))
                time.sleep(.01)
            self.assertEqual(runtime.current['result']['status'],'path_found')
            self.assertFalse(runtime.worker.scenes.pool.leases)
        finally:runtime.close()

    def test_reference_records_cpu_and_releases_scene_after_epoch_change(self):
        fixture=reference_fixture()
        measurements=[];adapted=[]
        metrics=SimpleNamespace(add=lambda name,value:measurements.append((name,value)))
        worker=Worker(fixture.cfg,fixture.geometry,metrics=metrics,
            scene_factory=lambda scene:adapted.append(scene) or scene)
        try:
            deadline=time.monotonic()+10
            while not worker.ready:
                worker.poll()
                if time.monotonic()>deadline:self.fail('CPU reference worker startup exceeded its budget')
                time.sleep(.01)
            paths=[]
            for epoch in (0,1):
                worker.send(dict(job_id=str(epoch),request=fixture.req,scene=fixture.scene,asset=None,
                    epoch=epoch,now=10.,sent_mono=time.monotonic(),clock_rate=.001))
                deadline=time.monotonic()+5;reply=None
                while reply is None:
                    reply=worker.poll()
                    if time.monotonic()>deadline:self.fail('CPU reference query timed out')
                    time.sleep(.01)
                self.assertIsNone(reply[1]['error'])
                result=reply[1]['result']['result'];self.assertEqual(result['status'],'path_found')
                paths.append(result['path']);self.assertFalse(worker.scenes.pool.leases)
            self.assertEqual(paths[0],paths[1]);self.assertEqual(len(adapted),2)
            self.assertEqual([name for name,_ in measurements],['reference_query_cpu']*2)
        finally:
            worker.stop()

    def test_real_cpu_query_releases_read_lease_and_recovers_after_process_exit(self):
        fixture=reference_fixture()
        worker=Worker(fixture.cfg,fixture.geometry)
        def ready():
            deadline=time.monotonic()+10
            while not worker.ready:
                worker.poll()
                if time.monotonic()>deadline:self.fail('CPU reference worker startup exceeded its budget')
                time.sleep(.01)
        try:
            ready()
            worker.send(dict(job_id='reference-test',request=fixture.req,scene=fixture.scene,asset=None,
                epoch=0,now=10.,sent_mono=time.monotonic()))
            deadline=time.monotonic()+5;result=None
            while result is None:
                result=worker.poll()
                if time.monotonic()>deadline:self.fail('CPU reference query timed out')
                time.sleep(.01)
            self.assertIsNone(result[1]['error']);self.assertEqual(result[1]['result']['result']['status'],'path_found')
            self.assertFalse(worker.scenes.pool.leases)
            worker.process.terminate();worker.process.join(timeout=1)
            worker.restart();ready();self.assertTrue(worker.process.is_alive())
        finally:worker.stop()

    def test_frozen_planner_source_clock_rate(self):
        from navigation.planning.runtime import query_time
        for rate in (.5,1.,2.):self.assertAlmostEqual(query_time(dict(now=100.,sent_mono=10.,clock_rate=rate),mono=10.4),100.+.4*rate)
        with self.assertRaises(ValueError):query_time(dict(now=100.,sent_mono=10.,clock_rate=0),mono=10.4)

    def test_local_reference_is_withdrawn_when_map_update_moves_a_keepout_onto_it(self):
        fixture = reference_fixture()
        source = asset()
        source.passage_keepout_segments = ([[4.5,0.],[4.5,6.]],[[5.3,0.],[5.3,6.]])
        req = request('local', goal=[4.,2.,0.], goal_behavior='stop')
        with ReferenceRuntime(fixture.cfg, fixture.motion, fixture.geometry,
                              worker_factory=FakeWorker) as runtime:
            runtime.update(req, fixture.scene, None, source, now=10.)
            runtime.tick(now=10., clock_domain='synthetic')
            query = ReferenceQuery(runtime.planning, fixture.geometry)
            envelope = query.query(runtime.worker.job, fixture.scene, source)
            self.assertEqual(envelope['result']['status'],'path_found',envelope['result']['reason'])
            runtime.worker.reply(envelope)
            self.assertEqual(runtime.tick(now=10., clock_domain='synthetic')['result'],envelope)

            snapshot = bundle().geometry
            snapshot.metadata['association']['map_from_local'][0][3] = .75
            snapshot.metadata['stamp_s'] = 10.2
            snapshot.metadata['association']['stamp_s'] = 10.2
            snapshot.metadata['association']['measurement_stamp_s'] = 10.1
            scene = assemble_scene(snapshot,clock_domain='synthetic',settings=environment_config()['scene'])
            runtime.update(req, scene, None, source, now=10.2)
            status = runtime.tick(now=10.2, clock_domain='synthetic')
            self.assertIsNone(status['result'])
            self.assertEqual(status['reason'],'reference_obstructed_by_map_keepout')

    def test_local_approach_rechecks_active_and_inflight_paths(self):
        fixture = reference_fixture()
        transform = np.array([[0., -1., 0., 5.], [1., 0., 0., .4], [0., 0., 1., 0.], [0., 0., 0., 1.]])
        req = request('mapped', use_local_approach=True, goal=[3., 4.6, np.pi/2], goal_behavior='stop')

        def scene_at(stamp, hit=None, *, map_dx=0.):
            cells = np.zeros((60, 60), np.int8)
            if hit is not None:
                cells[hit] = 100
            local = bundle(cells).geometry
            association = transform.copy()
            association[0, 3] += map_dx
            local.metadata.update(stamp_s=stamp, association=dict(
                local.metadata['association'], stamp_s=stamp, measurement_stamp_s=stamp-.1,
                map_from_local=association.tolist()))
            return assemble_scene(local, clock_domain='synthetic', settings=environment_config()['scene'])

        first = scene_at(10.)
        for mode in ('static_free', 'local_only', 'off_path', 'mapped', 'no_map'):
            for inflight in (False, True):
                with self.subTest(mode=mode, inflight=inflight):
                    static = np.zeros((60, 60), np.int8)
                    if mode in ('local_only', 'mapped'):
                        # The new local hit lies over unknown static cells.
                        static[35:39, 28:32] = -1
                    source = None if mode == 'no_map' else asset(static)
                    goal = req
                    if mode == 'no_map':
                        goal = request('local', goal=[4.2, 2., 0.], goal_behavior='stop')
                    elif mode == 'mapped':
                        goal = dict(req)
                        goal.pop('use_local_approach')
                    with ReferenceRuntime(fixture.cfg, fixture.motion, fixture.geometry,
                                          worker_factory=FakeWorker) as runtime:
                        query = ReferenceQuery(runtime.planning, fixture.geometry)

                        def observe(scene):
                            stamp = scene.record['as_of']
                            self.assertTrue(runtime.update(goal, scene, None, source, now=stamp, clock_rate=.001))
                            return runtime.tick(now=stamp, clock_domain='synthetic')

                        observe(first)
                        job = runtime.worker.job
                        envelope = query.query(job, first, source)
                        result = envelope['result']
                        self.assertEqual('path_found', result['status'], result['reason'])
                        if goal.get('use_local_approach'):
                            self.assertEqual(('odom', 'map'), (result['reference_search_frame'], result['frame_id']))
                            np.testing.assert_allclose(result['path'][-1], req['goal'])
                        if not inflight:
                            runtime.worker.reply(envelope)
                            clear = runtime.tick(now=10., clock_domain='synthetic')
                            self.assertEqual('clear', clear['planning_observation']['status'])
                        if mode == 'local_only':
                            second = scene_at(10.2, hit=(25, 32), map_dx=.5)
                        else:
                            second = scene_at(10.2, hit=(40, 40) if mode == 'off_path' else (20, 32))
                        if inflight:
                            runtime.worker.reply(envelope)
                        status = observe(second)
                        if mode != 'off_path':
                            self.assertIsNone(status['result'])
                            self.assertIsNone(status['planning_observation'])
                            self.assertEqual('reference_obstructed_by_new_observation', status['reason'])
                        else:
                            self.assertEqual(envelope, status['result'])

    def test_mapped_reference_uses_latest_fused_path_evidence(self):
        fixture = reference_fixture()
        config = environment_config()
        req = request('mapped', goal=[4.2, 2., 0.], goal_behavior='stop')
        for case in ('occupied', 'unknown', 'support_lost', 'static_free', 'pending_on_static_free', 'beside', 'outside'):
            for inflight in (False, True):
                with self.subTest(case=case, inflight=inflight):
                    static = np.zeros((60, 60), np.int8)
                    if case not in ('static_free', 'pending_on_static_free'):
                        static[15:28, 29:36] = -1
                    source = surveyed_asset(static)

                    def scene_at(stamp, cells, *, expires=False, outside=False):
                        options = dict(config, window_m=2.6 if outside else 6.)
                        position = (5.,2.,0.) if outside else (2.,2.,0.)
                        fused = mapped_scan(source,stamp=stamp,cells=cells,config=options,position=position,
                                            expiry=cells == -1 if expires else None)
                        self.assertIn('navigation_fusion', fused.metadata)
                        return assemble_scene(fused, clock_domain='synthetic', settings=config['scene'])

                    first = scene_at(10., np.zeros_like(static))
                    latest_cells = np.zeros_like(static)
                    if case == 'occupied':
                        latest_cells[19:22, 31:33] = 100
                    elif case in ('unknown', 'support_lost', 'static_free', 'pending_on_static_free'):
                        latest_cells[19:22, 31:33] = -1
                    elif case == 'beside':
                        latest_cells[26:28, 31:33] = 100
                    second = scene_at(10.2, latest_cells, expires=case in ('unknown', 'pending_on_static_free'),
                                      outside=case == 'outside')
                    with ReferenceRuntime(fixture.cfg, fixture.motion, fixture.geometry,
                                          worker_factory=FakeWorker) as runtime:
                        query = ReferenceQuery(runtime.planning, fixture.geometry)

                        def observe(scene):
                            stamp = scene.record['as_of']
                            self.assertTrue(runtime.update(req, scene, None, source, now=stamp, clock_rate=.001))
                            return runtime.tick(now=stamp, clock_domain='synthetic')

                        observe(first)
                        job = runtime.worker.job
                        envelope = query.query(job, first, source)
                        self.assertEqual('path_found', envelope['result']['status'], envelope['result']['reason'])
                        if not inflight:
                            runtime.worker.reply(envelope)
                            self.assertEqual(envelope, runtime.tick(now=10., clock_domain='synthetic')['result'])
                        else:
                            runtime.worker.reply(envelope)
                        status = observe(second)
                        if case in ('occupied', 'unknown', 'support_lost'):
                            self.assertIsNone(status['result'])
                            self.assertIsNone(status['planning_observation'])
                            reason = ('reference_obstructed_by_new_observation' if case == 'occupied'
                                      else 'reference_unconfirmed_by_new_observation')
                            self.assertEqual(reason, status['reason'])
                        else:
                            self.assertEqual(envelope, status['result'])

    def test_new_obstacle_only_rechecks_the_verified_translation_tail(self):
        from navigation.planning.continuity import reference_envelope
        from perception.environment.context import fingerprint
        from tests.test_environment_navigation import observation

        fixture = reference_fixture()
        static = np.zeros((60, 60), np.int8)
        static[15:26, 23:42] = -1
        source = asset(static)
        req = request('mapped', goal=[4.8, 2., 0.], goal_behavior='stop')
        for col, matched, returns, keeps_path in ((25, True, False, True), (39, True, False, False),
                                                 (25, False, False, False), (25, True, True, False)):
            with self.subTest(col=col, matched=matched, returns=returns):
                cells = np.zeros_like(static)
                cells[20, col] = 100
                raw = observation(cells, stamp=10.2)
                raw.metadata['world_from_lidar'][0][3] = 3.3
                second = assemble_scene(raw, clock_domain='synthetic', settings=environment_config()['scene'])
                with ReferenceRuntime(fixture.cfg, fixture.motion, fixture.geometry,
                                      worker_factory=FakeWorker) as runtime:
                    runtime.update(req, fixture.scene, None, source, now=10., clock_rate=.001)
                    runtime.tick(now=10., clock_domain='synthetic')
                    query = ReferenceQuery(runtime.planning, fixture.geometry)
                    job = runtime.worker.job
                    result = query.query(job, fixture.scene, source)['result']
                    self.assertEqual('path_found', result['status'], result['reason'])
                    # Exercise a straight primitive represented only by its endpoints.
                    result['path'] = [result['path'][0], result['path'][-1]]
                    if returns:
                        # Same final goal, with a future reversal through the door behind the chair.
                        result['path'].extend(result['path'][:])
                    result.pop('result_binding')
                    result['result_binding'] = fingerprint(result)
                    envelope = reference_envelope(result, req, fixture.scene, source)
                    runtime.worker.reply(envelope)
                    self.assertEqual(envelope, runtime.tick(now=10., clock_domain='synthetic')['result'])
                    proposal = dict(reference_binding=envelope['binding'] if matched else 'obsolete',
                                    verified_path_index=0, status='candidate', velocity=[.3, 0.])
                    runtime.note_control(dict(request=req, scene_binding=fixture.scene.record['input_fingerprint'],
                        clock_domain='synthetic', stamp_s=10., feedback=dict(status='valid'), proposal=proposal))
                    runtime.update(req, second, None, source, now=10.2)
                    status = runtime.tick(now=10.2, clock_domain='synthetic')
                    if keeps_path:
                        self.assertEqual(envelope, status['result'])
                    else:
                        self.assertIsNone(status['result'])
                        self.assertEqual('reference_obstructed_by_new_observation', status['reason'])

