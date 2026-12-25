"""Device and shared memory, environment updates and export."""

import dataclasses
import json
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from interfaces.shared import BufferFull, SharedArrayPool
from navigation.control.dwa import DwaController
from navigation.planning.continuity import reference_envelope
from navigation.planning.planner import Planner
from navigation.planning.rollout import segments
from perception.environment.layers import load_config
from perception.environment.scene import SceneInputs, assemble_scene
from perception.environment.shared_scene import ScenePool, read_safety_scene, read_scene
from runtime.environment import LatestMapWorker
from runtime.export import SceneExporter
from runtime.metrics import Metrics

from tests.fixtures import CUDA_COLLISION_LIBRARY
from tests.fixtures.navigation import bundle, dwa_fixture, dwa_inputs, mapped_scan, surveyed_asset
from tests.fixtures.scenes import person, rgb
from tests.fixtures.tracking import object_scene, track, tracked_scene


class DeviceBoundaryTests(unittest.TestCase):

    def test_directional_dwa_device_integrates_both_speed_signs_and_reversals(self):
        import torch
        if not torch.cuda.is_available():
            self.skipTest('CUDA unavailable')
        from navigation.control.device import DeviceDwaBatch
        from navigation.kinematics import DIRECTIONAL_RATE_AXES, ramp_path
        from perception.environment.device import DeviceGridSnapshot

        fixture = dwa_inputs()
        scene = bundle()
        snapshot = DeviceGridSnapshot.seal(scene.geometry.metadata, {
            key: torch.tensor(value, device='cuda') for key, value in scene.geometry.layers.items()
        })
        batch = DeviceDwaBatch()
        batch.bind(snapshot)
        motion = dict(
            fixture.motion, allow_in_place_rotation=True, max_acceleration_mps2=.3,
            max_forward_deceleration_mps2=1., max_reverse_acceleration_mps2=.1,
            max_reverse_deceleration_mps2=.5, max_angular_acceleration_rps2=.4,
            max_angular_deceleration_rps2=1.,
        )
        legacy = {name: value for name, value in motion.items() if name not in DIRECTIONAL_RATE_AXES}
        cases = [
            ('forward', motion, [0., 0.], [[.4, .2], [.1, -.5]]),
            ('reverse', motion, [0., 0.], [[-.3, .5], [-.2, -.2]]),
            ('forward to reverse', motion, [.3, .2], [[-.3, -.4], [.1, -.1], [0., 0.]]),
            ('reverse to forward', motion, [-.2, -.3], [[.3, .4], [-.1, .2], [0., 0.]]),
            ('positive to negative turn', motion, [0., .4], [[0., -.4], [0., 0.]]),
            ('negative to positive turn', motion, [0., -.4], [[0., .4], [0., 0.]]),
            ('arc-only turn reversal', dict(motion, allow_in_place_rotation=False, min_turning_radius_m=.8),
             [.2, .1], [[.3, -.2]]),
            ('legacy turn reversal', legacy, [0., .4], [[0., -.4]]),
        ]
        for name, selected, initial, targets in cases:
            with self.subTest(case=name):
                controller = DwaController(fixture.cfg, selected, fixture.geometry)
                model = controller._model(scene)
                grid, _, dynamic = model.navigation_grid(scene)
                start = np.array([2., 2., .15])
                path = np.array([start, [3., 2., .2]])
                choices = np.array(targets)
                ranked, rejected = batch.evaluate(
                    controller, scene, grid, dynamic, choices, start,
                    np.asarray(initial), path, segments(path), 0.,
                )
                self.assertEqual(rejected, 0)
                self.assertEqual(len(ranked), len(choices))
                horizon = controller.settings['prediction_s']
                steps = max(2, int(np.ceil(horizon / controller.settings['sample_s'])))
                for index, target in enumerate(choices):
                    expected, _ = ramp_path(
                        start, initial, target, selected, horizon, horizon / steps, timed=True,
                    )
                    np.testing.assert_allclose(batch.trajectory(index), expected, rtol=0., atol=1e-10)

    def test_unmatched_person_circle_is_preserved_in_gpu_fallback(self):
        import torch
        if not torch.cuda.is_available():self.skipTest('CUDA unavailable')
        from perception.environment.scene import assemble_scene,people_observation
        from perception.environment.device import DeviceGridSnapshot
        from navigation.control.device import DeviceDwaBatch
        fixture = dwa_fixture()
        current = object_scene([track(4,4)])
        data=people_observation(current);data['input_fingerprint']='different-source'
        current=assemble_scene(current.geometry,clock_domain='synthetic',settings=load_config()['scene'],people=data)
        result=Planner(fixture.cfg,fixture.geometry).query(fixture.req,scene=current,now=10.,clock_domain='synthetic')
        reference=reference_envelope(result,fixture.req,current,None)
        metrics=Metrics();batch=DeviceDwaBatch(metrics=metrics)
        batch.bind(DeviceGridSnapshot.seal(current.geometry.metadata,
            {k:torch.tensor(v,device='cuda') for k,v in current.geometry.layers.items()}))
        cpu=DwaController(fixture.cfg,fixture.motion,fixture.geometry)
        motion=dict(fixture.motion,collision_backend='cuda',collision_library=str(CUDA_COLLISION_LIBRARY))
        gpu=DwaController(fixture.cfg,motion,fixture.geometry,device_batch=batch)
        a=cpu.command(fixture.req,current,fixture.feedback,reference,now=10.,clock_domain='synthetic')
        b=gpu.command(fixture.req,current,fixture.feedback,reference,now=10.,clock_domain='synthetic')
        self.assertEqual(a['status'],'candidate',a);self.assertEqual(b['status'],a['status'],b)
        np.testing.assert_allclose(a['velocity'],b['velocity'],atol=1e-10)
        self.assertEqual(batch.navigation_occupancy[40,40].item(),100)
        self.assertEqual(current.geometry.layers['occupancy'][40,40],0)
        self.assertGreater(metrics.summary()['transfer_bytes']['h2d:dwa_person_fallback_grid'],0)

    def test_flat_navigation_keeps_raw_host_evidence_and_matches_cpu_control(self):
        import torch
        if not torch.cuda.is_available(): self.skipTest('CUDA unavailable')
        from perception.environment.device import DeviceGridSnapshot
        from navigation.control.device import DeviceDwaBatch
        fixture = dwa_fixture()
        prior = surveyed_asset()
        cells=np.zeros((60,60),np.int8);cells[18:23,18:23]=-1
        config=dict(load_config(),window_m=6.)
        host=mapped_scan(prior,config=config,cells=cells)
        current=assemble_scene(host,clock_domain='synthetic',settings=config['scene'])
        derived = DeviceGridSnapshot.upload(host, 'cuda', Metrics())
        self.assertEqual(host.layers['occupancy'][30,30], -1)
        self.assertEqual(derived.consume()['navigation_occupancy'][30,30].item(),0)
        result=Planner(fixture.cfg,fixture.geometry).query(fixture.req,scene=current,asset=prior,now=10.,clock_domain='synthetic')
        reference=reference_envelope(result,fixture.req,current,prior)
        cpu=DwaController(fixture.cfg,fixture.motion,fixture.geometry,asset=prior)
        batch=DeviceDwaBatch();batch.bind(derived)
        motion=dict(fixture.motion,collision_backend='cuda',collision_library=str(CUDA_COLLISION_LIBRARY))
        gpu=DwaController(fixture.cfg,motion,fixture.geometry,asset=prior,device_batch=batch)
        a=cpu.command(fixture.req,current,fixture.feedback,reference,now=10.,clock_domain='synthetic')
        with torch.cuda.stream(torch.cuda.Stream(priority=-1)):
            b=gpu.command(fixture.req,current,fixture.feedback,reference,now=10.,clock_domain='synthetic')
        self.assertEqual(a['status'],'candidate',a);self.assertEqual(b['status'],a['status'],b)
        np.testing.assert_allclose(a['velocity'],b['velocity'],atol=1e-10)

    def test_dwa_device_batch_preserves_cpu_decisions_and_prediction_samples(self):
        import torch
        from perception.environment.device import DeviceGridSnapshot
        from navigation.control.device import DeviceDwaBatch
        if not torch.cuda.is_available():self.skipTest('CUDA unavailable')
        fixture = dwa_fixture()
        metrics = Metrics()
        from navigation.planning.people import PeopleModel
        from perception.environment.context import fingerprint
        batch=DeviceDwaBatch(metrics=metrics)
        # Both policies score translation on the host. A turn in place
        # exercises the CUDA short-window scorer and the shared sweep.
        turn=dict(fixture.req,goal=[2.,2.,1.])
        path=Planner(fixture.cfg,fixture.geometry).query(turn,scene=fixture.scene,now=10.,clock_domain='synthetic')
        turn_ref=reference_envelope(path,turn,fixture.scene,None)
        for policy,velocity,request,ref in (
                ('transit',[0.,0.],fixture.req,fixture.reference),
                ('transit',[.4,.2],fixture.req,fixture.reference),
                ('transit',[.95,0.],fixture.req,fixture.reference),
                ('interaction',[0.,0.],turn,turn_ref)):
            feedback=dict(fixture.feedback,velocity=velocity)
            snapshot=DeviceGridSnapshot.seal(fixture.scene.geometry.metadata,
                {k:torch.tensor(v,device='cuda') for k,v in fixture.scene.geometry.layers.items()})
            batch.bind(snapshot)
            cpu=DwaController(fixture.cfg,fixture.motion,fixture.geometry)
            motion=dict(fixture.motion,collision_backend='cuda',collision_library=str(CUDA_COLLISION_LIBRARY))
            gpu=DwaController(fixture.cfg,motion,fixture.geometry,device_batch=batch)
            cpu.set_pedestrian_policy(policy)
            gpu.set_pedestrian_policy(policy)
            a=cpu.command(request,fixture.scene,feedback,ref,now=10.,clock_domain='synthetic')
            with torch.cuda.stream(torch.cuda.Stream(priority=-1)):
                b=gpu.command(request,fixture.scene,feedback,ref,now=10.,clock_domain='synthetic')
            self.assertEqual(b['status'],a['status'],b)
            np.testing.assert_allclose(b['velocity'],a['velocity'],atol=1e-10)
            if a['status']=='candidate':
                np.testing.assert_allclose(gpu.result['trajectory']['points'],cpu.result['trajectory']['points'],atol=1e-10)
        first=track(3.5,3.5,(0.,-.6,0.),id='a')
        covariance=np.eye(10)*.03
        covariance[0,1]=covariance[1,0]=.01
        covariance[0,7]=covariance[7,0]=.015
        first['covariance']=covariance.ravel().tolist()
        scene=tracked_scene([first,track(4.5,3.5,id='b',velocity=None)])
        model=PeopleModel(scene,fixture.cfg['people'])
        social=dict(source='synthetic',stamp_s=10.,clock_domain='synthetic',local_identity=['test',0,'odom'],groups=[[list(k) for k in model.ids]])
        social['binding']=fingerprint(social);request=dict(fixture.req,social=social)
        reference=reference_envelope(Planner(fixture.cfg,fixture.geometry).query(request,scene=scene,now=10.,clock_domain='synthetic'),request,scene,None)
        snapshot=DeviceGridSnapshot.seal(scene.geometry.metadata,{k:torch.tensor(v,device='cuda') for k,v in scene.geometry.layers.items()})
        batch.bind(snapshot)
        feedback=dict(fixture.feedback,velocity=[.45,0.])
        for comfort in (0.,.5,1.):
            with self.subTest(comfort=comfort):
                cfg=dict(fixture.cfg,people=dict(fixture.cfg['people'],comfort=comfort))
                cpu=DwaController(cfg,fixture.motion,fixture.geometry)
                gpu=DwaController(cfg,motion,fixture.geometry,device_batch=batch)
                cpu.set_pedestrian_policy('interaction')
                gpu.set_pedestrian_policy('interaction')
                cpu.diagnostics=gpu.diagnostics=True
                a=cpu.command(request,scene,feedback,reference,now=10.03,clock_domain='synthetic')
                self.assertEqual(a['status'],'candidate',a)
                with torch.cuda.stream(torch.cuda.Stream(priority=-1)):
                    b=gpu.command(request,scene,feedback,reference,now=10.03,clock_domain='synthetic')
                self.assertEqual(a['status'],b['status'])
                self.assertEqual(a['trajectory_ranking'],'interaction')
                self.assertEqual(a['trajectory_ranking'],b['trajectory_ranking'])
                np.testing.assert_allclose(a['velocity'],b['velocity'],atol=1e-10)
                self.assertEqual(a.get('pedestrian_conflict'), b.get('pedestrian_conflict'))
                scores_a, scores_b = a['sampling']['scores'], b['sampling']['scores']
                self.assertEqual(scores_a,scores_b)
                self.assertEqual(any(s['interaction_cost'] > 0 for s in scores_a),comfort > 0.)
        self.assertNotIn('h2d:dwa_risk_fields',metrics.summary()['transfer_bytes'])
        self.assertNotIn('h2d:dwa_groups',metrics.summary()['transfer_bytes'])
        self.assertGreater(metrics.summary()['transfer_bytes']['d2h:dwa_candidate_summaries'],0)

    def test_flat_map_upload_only_copies_control_layers_and_obeys_cuda_streams(self):
        import torch
        if not torch.cuda.is_available():self.skipTest('CUDA unavailable')
        from perception.environment.device import DeviceGridSnapshot

        host=mapped_scan(surveyed_asset(),points=[[2.2,2.35,-.2]])
        metrics=Metrics()
        with torch.cuda.stream(torch.cuda.Stream()):
            device=DeviceGridSnapshot.upload(host,'cuda',metrics)
        layers=device.consume()
        self.assertEqual(set(layers),{'navigation_occupancy'})
        for name, values in layers.items():
            np.testing.assert_array_equal(values.cpu().numpy(),host.layers[name])
            self.assertFalse(host.layers[name].flags.writeable)
        self.assertEqual(metrics.summary()['transfer_bytes']['h2d:flat_navigation_dwa'],
                         sum(host.layers[name].nbytes for name in layers))


class BufferTests(unittest.TestCase):
    def test_hardware_trace_is_optional_and_throttle_count_is_a_delta(self):
        from runtime.timing_report import map_and_goal_timings
        metrics = Metrics()
        metrics.watch_hardware(None)
        self.assertIsNone(metrics.hardware_thread)
        rows = [dict(event='hardware_sample',cpu_mhz={'0':1200.,'1':None},
                     cpu_package_c=temp,package_throttle_count=count)
                for temp,count in [(None,100),(70,100),(75,103)]]
        report = map_and_goal_timings(rows)['hardware']
        self.assertEqual(report['package_throttle_delta'],3)
        self.assertEqual(report['cpu_package_c']['n'],2)
        self.assertEqual(report['gpu_sm_mhz']['n'],0)
        self.assertEqual(report['cpu_peak_mhz']['p50'],1200.)
        self.assertIsNone(map_and_goal_timings(rows[::-1])['hardware']['package_throttle_delta'])

    def test_timeout_matches_late_gc_record_and_releases_callback(self):
        import gc
        from runtime.timing_report import map_and_goal_timings
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / 'timing.jsonl'
            metrics = Metrics(trace_path=path)
            metrics.watch_gc()
            try:
                with patch('runtime.metrics.SLOW_SECONDS', 0):
                    gc.collect(0)
            finally:
                metrics.write_trace()
            self.assertNotIn(metrics._on_gc, gc.callbacks)
            event = json.loads(path.read_text().splitlines()[0])
            self.assertEqual(event['stage'], 'gc')
            row = dict(event='control_cycle', sequence_id=1, now=2., controller_wall_ms=90.,
                       proposal_reason='certification_time_budget_exceeded',
                       controller_started_mono=event['started_mono']-.01,
                       controller_ended_mono=event['ended_mono']+.01)
            report = map_and_goal_timings([row, event])
            match = report['certification_timeouts'][0]['overlapping_slow_stages']
            self.assertAlmostEqual(match[0]['overlap_ms'], event['wall_ms'])

    def test_timing_stream_and_repeated_maps(self):
        from runtime.timing_report import map_and_goal_timings
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / 'timing.jsonl'
            metrics = Metrics(max_samples=2, trace_path=path)
            for i in range(520):
                metrics.trace('control_cycle', now=i, measurement_stamp_s=i//2*2, scene_binding=str(i//2))
                metrics.add('step', float(i))
            metrics.write_trace()
            report = map_and_goal_timings(map(json.loads, path.read_text().splitlines()))
            self.assertEqual(report['control_map_age_ms']['n'], 520)
            self.assertEqual(report['control_map_reuse']['repeated_cycles'], 260)
            self.assertEqual(report['control_map_reuse']['maximum_consecutive_uses'], 2)
            self.assertEqual(metrics.summary()['stages_ms']['step']['total_samples'], 520)
            self.assertEqual(metrics.summary()['stages_ms']['step']['samples'], 2)
        report = map_and_goal_timings([
            dict(event='t2_yolo_warmup_start', monotonic_s=1.),
            dict(event='control_cycle', now=2., measurement_stamp_s=1., scene_binding='a', goal_key=None),
            dict(event='t2_yolo_warmup_done', monotonic_s=2.5),
            dict(event='map_ready', scene_binding='b', monotonic_s=2.96),
            dict(event='control_cycle', now=3., measurement_stamp_s=2.875, scene_binding='b',
                 goal_key=['task', 'follow', 1], reference_epoch=0, goal_checked_mono=3., reference_updated_mono=3.006),
            dict(event='t2_reid_stable_skipped'),
            dict(event='t2_reid_done', elapsed_s=.012),
            dict(event='t2_result_applied', accepted=True, measurement_stamp_s=2., apply_stamp_s=2.25)])
        self.assertEqual(report['t2_reid_stable_skipped'], 1)
        self.assertEqual(report['t2_warmup_ms'], 1500.)
        stages = report['host_stage_timings_ms']
        self.assertAlmostEqual(stages['map_ready_to_first_control_ms']['p50'], 40.)
        self.assertAlmostEqual(stages['reference_update_ms']['p50'], 6.)
        self.assertEqual(report['control_map_age_with_goal_ms']['maximum'], 125.)
        self.assertEqual(report['control_map_age_ms']['maximum'], 1000.)
        self.assertEqual(report['t2_reid_worker_ms']['p50'], 12.)
        self.assertEqual(report['t2_accepted_source_age_ms']['p50'], 250.)

    def test_goal_bag_can_recover_the_exact_grid_used_by_safety(self):
        import json
        import tempfile
        from navigation.safety.shadow import planning_scene
        from runtime.planning_record import PlanningRecorder
        from runtime.session import InteractiveSession

        scene=bundle()
        selected=planning_scene(scene.geometry,clock_domain='runtime_live',settings=load_config()['scene'])
        with tempfile.TemporaryDirectory() as directory:
            run=Path(directory)
            archive=PlanningRecorder(run/'planning')
            session=InteractiveSession(live=True,safety=None,output=run,planning_recorder=archive)
            try:
                session.note_safety_scene(scene)
                self.assertIsNone(session.status()['goal_recording'])
                session.handle('record_goal_evidence',{'enabled':True})
                packet=dict(sequence_id=2,clock_domain='runtime_live',stamp_s=10.,request=None)
                session.publish_goal_recording(packet,None,None,None,None,{'health':0},stamp_mono=1.)
                self.assertEqual(session.status()['goal_recording']['sequence_id'],2)
                session.handle('record_goal_evidence',{'enabled':False})
                self.assertIsNone(session.status()['goal_recording'])
            finally:
                session.close()
                stats=archive.close()
            self.assertTrue(stats['complete'],stats)
            index=json.loads((run/'planning/safety_grids.jsonl').read_text())
            self.assertNotEqual(selected.record['input_fingerprint'],index['saved_scene'])
            self.assertEqual(selected.record['geometry']['layer_binding'],index['grid_layer_binding'])
            restored=SceneInputs.load(run/'planning/scenes'/index['saved_scene'])
            self.assertEqual(restored.record['geometry'],scene.record['geometry'])

    def test_interrupted_pool_handoff_releases_the_received_descriptor(self):
        import os
        import socket
        import tempfile
        from runtime.transport import Connection
        left, right = socket.socketpair()
        with left, right, tempfile.TemporaryFile() as shared_file:
            sender, receiver = Connection(left), Connection(right)
            sender.send_fd(shared_file.fileno())
            fd = receiver.recv_fd()
            left.close()
            with patch.object(receiver, 'recv_fd', return_value=fd), self.assertRaises(EOFError):
                receiver.recv_array_reader()
            with self.assertRaises(OSError):
                os.fstat(fd)

    def test_leases_read_only_and_epoch_reuse(self):
        pool=SharedArrayPool(1,1024);reader=pool.reader()
        ref=pool.publish({'xyz':np.arange(18,dtype=np.float32).reshape(6,3)},readers=['gpu','safety'])
        values=reader.arrays(ref)
        np.testing.assert_array_equal(values['xyz'],np.arange(18).reshape(6,3))
        with self.assertRaises(ValueError):values['xyz'][0,0]=9
        with self.assertRaises(BufferFull):pool.publish({'a':np.ones(3)},readers=['gpu'])
        pool.release(ref,'gpu')
        with self.assertRaises(BufferFull):pool.publish({'a':np.ones(3)},readers=['gpu'])
        pool.release(ref,'safety');values.clear()
        newer=pool.publish({'a':np.ones(3)},readers=['gpu'])
        with self.assertRaises(ValueError):reader.arrays(ref)
        with self.assertRaises(ValueError):pool.release(ref,'gpu')
        pool.release(newer,'gpu');reader.close();pool.close()

    def test_capacity_and_mutated_descriptor_rejected(self):
        pool=SharedArrayPool(1,256);reader=pool.reader()
        with self.assertRaises(BufferFull):pool.publish({'big':np.ones(200)},readers=['x'])
        ref=pool.publish({'x':np.ones(4)},readers=['x'])
        bad=dataclasses.replace(ref,content_sha256='wrong')
        with self.assertRaises(ValueError):reader.arrays(bad)
        with self.assertRaises(RuntimeError):pool.close()
        pool.release(ref,'x');reader.close();pool.close()


class SharedSceneTests(unittest.TestCase):
    def test_native_map_evidence_survives_shared_scene_and_recording(self):
        import tempfile
        from perception.environment.navigation import navigation_geometry

        asset = surveyed_asset()
        config = dict(load_config(), window_m=2.)
        grid = mapped_scan(asset, points=[[2.5,2.5,-.3]], config=config)
        native = grid.layers['map_evidence']
        self.assertNotEqual(native.shape, grid.layers['occupancy'].shape)
        self.assertTrue(native.any())
        scene = assemble_scene(grid, clock_domain='synthetic', settings=config['scene'])
        pool = ScenePool(1, 1024*1024)
        reader = pool.pool.reader()
        description = pool.publish(scene, 'reference')
        try:
            with tempfile.TemporaryDirectory() as directory:
                shared = read_scene(reader, description)
                shared.save(directory)
                del shared
                recorded = SceneInputs.load(directory)
                self.assertEqual(recorded.record, scene.record)
                self.assertEqual(recorded.geometry.metadata['map_evidence_window'], grid.metadata['map_evidence_window'])
                np.testing.assert_array_equal(recorded.geometry.layers['map_evidence'], native)
                navigation_geometry(recorded, asset=asset, check_asset=True)
        finally:
            pool.release(description, 'reference')
            reader.close()
            pool.close()

    def test_safety_rejects_changed_shared_bytes_and_keeps_verified_scene(self):
        from perception.environment.scene import people_observation

        scene=tracked_scene([track()]);pool=ScenePool(1,1024*1024);reader=pool.pool.reader()
        description=pool.publish(scene,'safety')
        leased=description
        try:
            restored,people=read_safety_scene(reader,description)
            self.assertEqual(people,people_observation(scene))
            changed=dict(description,record=dict(description['record'],people={'status':'missing'}))
            with self.assertRaisesRegex(ValueError,'Scene metadata changed'):
                read_safety_scene(reader,changed)
            layer=restored.geometry.layers['occupancy']
            with self.assertRaises(ValueError):layer.setflags(write=True)
            ref=description['frame']
            occupancy=dict(ref.arrays)['geometry/occupancy']
            offset=ref.slot*pool.pool.slot_bytes+occupancy.offset
            pool.pool.mapping[offset]^=1
            with self.assertRaisesRegex(ValueError,'Shared frame contents changed'):
                read_safety_scene(reader,description)
            pool.release(description,'safety');leased=None
            leased=pool.publish(bundle(np.full(layer.shape,100,dtype=layer.dtype)),'safety')
            self.assertEqual(leased['frame'].slot,ref.slot)
            self.assertGreater(leased['frame'].epoch,ref.epoch)
            with self.assertRaisesRegex(ValueError,'Stale, foreign or unsealed'):
                read_safety_scene(reader,description)
            # A consumer can retain the accepted scene after the same slot is reused.
            restored.verify()
            np.testing.assert_array_equal(layer,scene.geometry.layers['occupancy'])
        finally:
            if leased is not None:pool.release(leased,'safety')
            reader.close();pool.close()

    def test_embedded_people_restore_bound_clock_and_health_without_losing_tracks(self):
        from perception.environment.scene import assemble_scene,people_observation
        scene=tracked_scene([track()]);people=people_observation(scene)
        restored=assemble_scene(scene.geometry,clock_domain=scene.record['clock_domain'],people=people,settings=load_config()['scene'])
        self.assertEqual(restored.record['people'],scene.record['people'])
        with self.assertRaises(ValueError):
            scene.record['people']['status']='missing';people_observation(scene)

    def test_bound_scene_arrays_are_read_only_and_not_serialized(self):
        scene=bundle();pool=ScenePool(1,1024*1024);reader=pool.pool.reader()
        description=pool.publish(scene,'reference')
        restored=read_scene(reader,description)
        self.assertEqual(restored.record['input_fingerprint'],scene.record['input_fingerprint'])
        self.assertFalse(restored.geometry.layers['occupancy'].flags.writeable)
        self.assertNotIn('scene',description)
        with self.assertRaises(ValueError):restored.geometry.layers['occupancy'][0,0]=100
        del restored
        pool.release(description,'reference');reader.close();pool.close()


class LatestMapTests(unittest.TestCase):
    def setup_worker(self,process):
        self.published=[];self.resets=[]
        worker=LatestMapWorker(process,lambda result, job:self.published.append(result),lambda:self.resets.append(True))
        return worker

    def test_one_active_one_latest_pending_keeps_original_observation(self):
        entered=threading.Event();release=threading.Event()
        def process(job):
            if job['stamp']==1:entered.set();self.assertTrue(release.wait(3))
            return job
        worker=self.setup_worker(process)
        released=[]
        try:
            worker.submit(dict(stamp=1),identity='a',release=lambda:released.append(1));self.assertTrue(entered.wait(3))
            worker.flush(.2,pending_only=True)
            worker.submit(dict(stamp=2),identity='a',release=lambda:released.append(2))
            worker.submit(dict(stamp=3),identity='a',release=lambda:released.append(3))
            self.assertEqual(released,[2])
            release.set();worker.flush(3)
            self.assertEqual(released,[2,1,3])
            self.assertEqual([r['stamp'] for r in self.published],[1,3])
            self.assertEqual(worker.counts['replaced'],1);self.assertEqual(len(self.resets),1)
            self.assertEqual(worker.latest(),dict(stamp=3))
        finally:release.set();worker.close()

    def test_next_scan_can_queue_while_agent_receives_previous_map(self):
        entered=threading.Event();release=threading.Event()
        published=[]
        def publish(result,job):
            if result==1:
                entered.set()
                self.assertTrue(release.wait(3))
            published.append(result)
        worker=LatestMapWorker(lambda job:job,publish,lambda:None)
        try:
            worker.submit(1,identity='a')
            self.assertTrue(entered.wait(3))
            worker.submit(2,identity='a')
            release.set()
            worker.flush(3)
            self.assertEqual(published,[1,2])
        finally:release.set();worker.close()

    def test_invalid_pose_and_new_lifecycle_discard_inflight_result(self):
        for lifecycle_change in (False,True):
            entered=threading.Event();release=threading.Event()
            def process(job):
                if job==1:entered.set();self.assertTrue(release.wait(3))
                return job
            worker=self.setup_worker(process)
            try:
                worker.submit(1,identity='a');self.assertTrue(entered.wait(3))
                if not lifecycle_change:worker.invalidate()
                worker.submit(2,identity='b' if lifecycle_change else 'a')
                release.set();worker.flush(3)
                self.assertEqual(self.published,[None,2]);self.assertEqual(len(self.resets),2)
                self.assertEqual(worker.counts['discarded'],1)
            finally:release.set();worker.close()

    def test_failure_is_reported_to_owner_and_close(self):
        def fail(job):raise ValueError('bad map input')
        released=[]
        worker=self.setup_worker(fail);worker.submit(1,identity='a',release=lambda:released.append(1))
        with self.assertRaisesRegex(RuntimeError,'bad map input'):worker.flush(3)
        self.assertEqual(released,[1])
        with self.assertRaisesRegex(RuntimeError,'bad map input'):worker.close()

    def test_localization_loss_unpublishes_the_old_map_and_worker_recovers(self):
        worker=self.setup_worker(lambda job: job)
        try:
            worker.submit('old',identity='a');worker.flush(3)
            self.assertEqual(worker.latest(),'old')
            worker.invalidate()
            self.assertIsNone(worker.latest())
            worker.submit('new',identity='a');worker.flush(3)
            self.assertEqual(worker.latest(),'new')
            self.assertEqual(self.published,['old',None,'new'])
            self.assertEqual(worker.counts['published'],2)
        finally:worker.close()

    def test_reset_blocks_late_agent_observations_from_the_old_map(self):
        from runtime.command import AgentState
        state=AgentState()
        packet=dict(stamp_s=1.,clock_domain='runtime_live')
        control=dict(session_id='a',generation=0,frame_id='odom',health=0)
        old=dict(local_identity=['a',0,'odom'],stamp_ns=1_000_000_000)
        fault=SimpleNamespace(reason='localization_invalid',stamp_ns=2_000_000_000,frame='odom',identity=('a',0))
        state.publish_control(packet,control,manual_preview=dict(reference_path=[[0,0],[1,0]]))
        state.publish_observation(old,b'old')
        state.invalidate_environment(fault,1)
        state.publish_control(packet,control)
        value=state.snapshot(with_image=True)
        self.assertEqual(value['control']['environment_fault'],fault.reason)
        self.assertIsNone(value['control']['manual_preview'])
        self.assertIsNone(value['observation'])
        state.publish_control(dict(packet,stamp_s=3.),control,environment_epoch=1)
        state.publish_observation(old,b'late')
        self.assertIsNone(state.snapshot()['observation'])
        state.publish_observation(dict(old,stamp_ns=3_000_000_000),b'fresh')
        self.assertEqual(state.snapshot()['observation']['stamp_ns'],3_000_000_000)


class SceneExportTests(unittest.TestCase):
    def test_export_keeps_one_complete_host_scene_with_original_evidence(self):
        config = dict(load_config(), window_m=6.)
        asset = surveyed_asset()
        grid = mapped_scan(asset, config=config, position=(3.,3.,0.), points=[[1.25,.85,-.2]])
        people = dict(person(), localization_binding=dict(session_id='test', generation=0, frame_id='odom'))
        scene = assemble_scene(grid, clock_domain='synthetic', settings=config['scene'],
                               stamp_ns=10000000000, people=people)
        image = rgb()
        with tempfile.TemporaryDirectory() as directory:
            exporter = SceneExporter(directory, config['scene'])
            try:
                self.assertTrue(exporter.submit(scene, name='frame', rgb=image))
            finally:
                report = exporter.close()
            self.assertEqual(report['written'], 1)
            archived = SceneInputs.load(Path(directory)/'frame')
        self.assertEqual(archived.record, scene.with_rgb(image, config['scene']).record)
        self.assertEqual(archived.geometry.layers.keys(), grid.layers.keys())
        for name, values in archived.geometry.layers.items():
            np.testing.assert_array_equal(values, grid.layers[name])
            self.assertFalse(values.flags.writeable)
        self.assertIsNone(scene.rgb)
        np.testing.assert_array_equal(archived.rgb, image['pixels'])
        self.assertEqual(archived.verify_navigation(asset=asset,check_asset=True).layers['occupancy'][8,12],100)

    def test_control_refuses_mismatched_host_and_device_grids_before_publication(self):
        from runtime.control import ControlLoop

        scene = bundle()
        device = SimpleNamespace(metadata=dict(scene.geometry.metadata, stamp_s=11.))
        with self.assertRaisesRegex(ValueError, 'observation mismatch'):
            ControlLoop.offer(None, scene, device)
