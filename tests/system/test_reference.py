"""Reference path updates, records and playback timing."""

import json
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np

from navigation.planning.continuity import reference_envelope
from navigation.planning.reference import ReferenceRuntime
from navigation.planning.runtime import ReferenceQuery, Worker
from perception.environment.layers import GridSnapshot, load_config as environment_config
from perception.environment.scene import assemble_scene
from runtime.control import ControlLoop
from runtime.planning_record import PlanningRecorder

from tests.fixtures.maps import observation
from tests.fixtures.navigation import (
    FakeWorker, asset, bundle, dwa_fixture, mapped_scan, request, scene_at, surveyed_asset,
)
from tests.fixtures.reference import reference_fixture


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


class SharedReferenceTests(unittest.TestCase):
    def test_stale_reference_recheck_retries_on_next_fresh_scene(self):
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
        from perception.environment.context import fingerprint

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


class PlanningRecordTests(unittest.TestCase):
    def test_full_queue_uses_the_same_shutdown_deadline_as_join(self):
        import queue
        import threading
        from runtime.export import drain_worker
        release = threading.Event()
        inbox = queue.Queue(1)
        inbox.put('pending')
        worker = threading.Thread(target=release.wait, args=(2.,))
        worker.start()
        try:
            with self.assertRaisesRegex(RuntimeError, 'failed to drain'):
                drain_worker(worker, inbox, timeout=.03)
            self.assertEqual(inbox.get_nowait(), 'pending')
        finally:
            release.set()
            worker.join()

    def test_saved_scene_and_reference_keep_original_bindings(self):
        f = dwa_fixture()
        from perception.environment.scene import SceneInputs
        from navigation.planning.continuity import check_reference
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)/'planning';recorder=PlanningRecorder(root)
            packet=dict(sequence_id=1,stamp_s=10.,packet_binding='test-packet',scene_binding=f.scene.record['input_fingerprint'])
            job=dict(job_id=1,epoch=0,request=f.req,now=10.,clock_rate=1.,sent_mono=100.,scene=f.scene)
            reply=(job,dict(job_id=1,result=f.reference,error=None,compute_s=.01))
            self.assertTrue(recorder.submit(packet,f.scene,None,f.reference,None,job,reply,dt=.1,timing={}))
            self.assertTrue(recorder.submit(dict(packet,sequence_id=2,stamp_s=10.1),f.scene,None,f.reference,None,job,reply,dt=.1,timing={}))
            report=recorder.close();self.assertTrue(report['complete'],report)
            self.assertEqual((report['written'],report['scenes'],report['replies']),(2,1,1))
            self.assertEqual(report['queries'],1)
            scene=SceneInputs.load(root/'scenes'/f.scene.record['input_fingerprint'])
            ref=json.loads((root/'references'/(f.reference['binding']+'.json')).read_text())
            check_reference(ref,f.req,scene,None,5.)
            rows=[json.loads(x) for x in (root/'cycles.jsonl').read_text().splitlines()]
            self.assertEqual(rows[0]['saved_scene'],scene.record['input_fingerprint'])
            self.assertIsNone(rows[1]['saved_scene'])
            # Rendering must use the exact consumer scene and reject a foreign
            # control packet rather than attaching an attractive but wrong map.
            from navigation.planning.timeline import attach_planning
            (root/'config.json').write_text(json.dumps(dict(geometry=dict(footprint=f.geometry.footprint.tolist(),
                base_from_lidar=f.geometry.base_from_lidar.tolist(),source='synthetic'))))
            (root.parent/'summary.json').write_text(json.dumps(dict(planning_record=report)))
            second=dict(packet,sequence_id=2,stamp_s=10.1)
            (root.parent/'control.jsonl').write_text(json.dumps(packet)+'\n'+json.dumps(second)+'\n')
            data=dict(frames=[dict(sequence=i,scene_binding=scene.record['input_fingerprint']) for i in (1,2)])
            attach_planning(data,root.parent)
            self.assertEqual(len(data['navigation_maps']),1)
            self.assertEqual(data['recorded_references'][ref['binding']]['path'],ref['result']['path'])
            (root.parent/'control.jsonl').write_text(json.dumps(dict(packet,packet_binding='foreign'))+'\n'+json.dumps(second)+'\n')
            with self.assertRaisesRegex(ValueError,'control cycle'):attach_planning(data,root.parent)

    def test_occupied_start_withdraws_reference_until_a_new_scan_is_planned(self):
        from navigation.planning.planner import Planner
        from perception.environment.layers import GridSnapshot, load_config

        f = dwa_fixture()
        geometry=scene_at(10.1).geometry
        occupied=geometry.layers['occupancy'].copy()
        occupied[20,20]=100
        scene=assemble_scene(GridSnapshot(geometry.metadata,dict(occupancy=occupied)),
                             clock_domain='synthetic',settings=load_config()['scene'])
        clear=scene_at(10.2)
        with ReferenceRuntime(f.cfg,f.motion,f.geometry,worker_factory=FakeWorker) as reference:
            reference.update(f.req,f.scene,None,now=10.)
            reference.tick(now=10.,clock_domain='synthetic')
            job=reference.worker.job
            reference.worker.reply(f.reference)
            self.assertEqual(reference.tick(now=10.,clock_domain='synthetic')['status'],'reference_ready')

            reference.worker.send(job)
            reference.update(f.req,scene,None,now=10.1)
            blocked=reference.tick(now=10.1,clock_domain='synthetic')
            self.assertIsNone(blocked['result'])
            self.assertEqual(blocked['planning_observation']['reason'],'start_footprint_occupied')
            self.assertEqual(blocked['start_evidence']['occupied_cells']['measured_occupancy'],[100])
            self.assertEqual(blocked['start_evidence']['source_stamp_s'],10.1)

            reference.worker.reply(f.reference)
            reference.last_sent=float('-inf')
            reference.update(f.req,clear,None,now=10.2)
            self.assertIsNone(reference.tick(now=10.2,clock_domain='synthetic')['result'])
            self.assertEqual(reference.worker.job['scene'].record['as_of'],10.2)
            planner=Planner(f.cfg,f.geometry)
            result=planner.query(f.req,scene=clear,now=10.2,clock_domain='synthetic')
            reference.worker.reply(reference_envelope(result,f.req,clear,None))
            restored=reference.tick(now=10.2,clock_domain='synthetic')
            self.assertEqual(restored['status'],'reference_ready')
            self.assertEqual(restored['planning_observation']['source_stamp_s'],10.2)
