"""Explicit CUDA parity for the device output boundary, not repeated pipeline tests."""
import ctypes as C
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
import numpy as np
from perception.environment.layers import load_config
from runtime.metrics import Metrics
from tests.navigation_fixtures import bundle, dwa_fixture, dwa_inputs, mapped_scan, surveyed_asset


class DeviceBoundaryTests(unittest.TestCase):

    def test_dwa_adapter_packs_risk_and_reads_baseline_for_tracked_people(self):
        import torch
        from navigation.control.device import DeviceDwaBatch
        from navigation.control.dwa import DwaController
        from navigation.planning.rollout import segments
        from perception.environment.layers import GridSnapshot
        from tests.test_navigation_prediction import track, tracked_scene

        fixture=dwa_inputs()
        controller=DwaController(fixture.cfg,fixture.motion,fixture.geometry)
        batch=DeviceDwaBatch.__new__(DeviceDwaBatch)
        batch.torch, batch.device, batch.metrics=torch,torch.device('cpu'),None
        batch._buffer=lambda name,shape,dtype,host=False:torch.empty(shape,dtype=dtype)
        batch._kernel_begin, batch._kernel_end, batch._result_ready=Mock(),Mock(),Mock()

        def predict(*args):
            fields, people_count, polygon, vertices, steps=args[16:21]
            self.assertEqual(people_count, len(model.tracks))
            self.assertEqual(bool(fields and polygon and vertices), bool(people_count))
            self.assertEqual(steps,len(risk_time)-1)
            parameters=(C.c_double*32).from_address(args[5])
            self.assertEqual(parameters[26],risk_time[-1])
            self.assertEqual(parameters[31],forecast_progress)
            raster=screening_grid if screening_grid is not None else grid
            cells=np.ctypeslib.as_array((C.c_int8*raster.layers['occupancy'].size).from_address(args[6]))
            np.testing.assert_array_equal(cells,raster.layers['occupancy'].ravel())
            output=np.ctypeslib.as_array((C.c_double*4).from_address(args[22]))
            output[:]=[3.,1.,np.inf,0.]
            return 0

        batch._predict=predict
        start=np.array([2.,2.,0.]);path=np.array([start,[4.,2.,0.]])
        choices=np.array([[0.,0.],[.1,0.]])
        stream=SimpleNamespace(cuda_stream=0)
        with patch('torch.cuda.current_stream',return_value=stream):
            for scene in (bundle(),tracked_scene([track()])):
                model=controller._model(scene)
                risk_time=controller.risk_times(1.7 if model.tracks else None)
                grid,_,dynamic=model.navigation_grid(scene)
                layers={key:torch.tensor(value) for key,value in grid.layers.items()}
                batch.bind(SimpleNamespace(metadata=scene.geometry.metadata,consume=lambda:layers))
                forecast_progress=.4 if model.tracks else 0.
                screening_grid=None
                if model.tracks:
                    cells=grid.layers['occupancy'].copy()
                    cells[0,0]=100
                    screening_grid=GridSnapshot(grid.metadata,{'occupancy':cells})
                ranked,rejected,baseline=batch.evaluate(
                    controller,scene,model,[],grid,dynamic,choices,start,np.zeros(2),path,segments(path),0.,
                    risk_time=risk_time,forecast_progress=forecast_progress,screening_grid=screening_grid)
                self.assertEqual(ranked,[(3.,0,None)])
                self.assertEqual(rejected,1)
                self.assertEqual(baseline,{0:1.} if model.tracks else {})
                np.testing.assert_array_equal(batch.navigation_occupancy.numpy(),grid.layers['occupancy'])

    def test_directional_dwa_device_integrates_both_speed_signs_and_reversals(self):
        import torch
        if not torch.cuda.is_available():
            self.skipTest('CUDA unavailable')
        from navigation.control.device import DeviceDwaBatch
        from navigation.control.dwa import DwaController
        from navigation.kinematics import DIRECTIONAL_RATE_AXES, ramp_path
        from navigation.planning.rollout import segments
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
                ranked, rejected, _ = batch.evaluate(
                    controller, scene, model, [], grid, dynamic, choices, start,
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
        from tests.test_person_objects import object_scene
        from tests.test_navigation_prediction import track
        from perception.environment.scene import assemble_scene,people_observation
        from perception.environment.device import DeviceGridSnapshot
        from navigation.control.device import DeviceDwaBatch
        from navigation.control.dwa import DwaController
        from navigation.planning.planner import Planner
        from navigation.planning.continuity import reference_envelope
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
        motion=dict(fixture.motion,collision_backend='cuda',collision_library=str(Path(__file__).resolve().parents[1]/'outputs/runtime/build/planning/libsocial_nav_collision_cuda.so'))
        gpu=DwaController(fixture.cfg,motion,fixture.geometry,device_batch=batch)
        a=cpu.command(fixture.req,current,fixture.feedback,reference,now=10.,clock_domain='synthetic')
        b=gpu.command(fixture.req,current,fixture.feedback,reference,now=10.,clock_domain='synthetic')
        self.assertEqual(a['status'],'candidate',a);self.assertEqual(b['status'],a['status'],b)
        np.testing.assert_allclose(a['velocity'],b['velocity'],atol=1e-10)
        self.assertEqual(batch.navigation_occupancy[40,40].item(),100)
        self.assertEqual(current.geometry.layers['occupancy'][40,40],0)
        self.assertGreater(metrics.summary()['transfer_bytes']['h2d:dwa_person_fallback_grid'],0)

    def test_flat_navigation_keeps_raw_device_evidence_and_matches_cpu_control(self):
        import torch
        if not torch.cuda.is_available(): self.skipTest('CUDA unavailable')
        from perception.environment.device import DeviceGridSnapshot
        from perception.environment.scene import assemble_scene
        from navigation.control.device import DeviceDwaBatch
        from navigation.control.dwa import DwaController
        from navigation.planning.planner import Planner
        from navigation.planning.continuity import reference_envelope
        fixture = dwa_fixture()
        prior = surveyed_asset()
        cells=np.zeros((60,60),np.int8);cells[18:23,18:23]=-1
        config=dict(load_config(),window_m=6.)
        host=mapped_scan(prior,config=config,cells=cells)
        current=assemble_scene(host,clock_domain='synthetic',settings=config['scene'])
        derived=DeviceGridSnapshot.seal(host.metadata,{k:torch.tensor(host.layers[k],device='cuda')
            for k in ('occupancy','navigation_occupancy')})
        self.assertEqual(derived.consume()['occupancy'][30,30].item(),-1)
        self.assertEqual(derived.consume()['navigation_occupancy'][30,30].item(),0)
        result=Planner(fixture.cfg,fixture.geometry).query(fixture.req,scene=current,asset=prior,now=10.,clock_domain='synthetic')
        reference=reference_envelope(result,fixture.req,current,prior)
        cpu=DwaController(fixture.cfg,fixture.motion,fixture.geometry,asset=prior)
        batch=DeviceDwaBatch();batch.bind(derived)
        motion=dict(fixture.motion,collision_backend='cuda',collision_library=str(Path(__file__).resolve().parents[1]/'outputs/runtime/build/planning/libsocial_nav_collision_cuda.so'))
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
        from navigation.control.dwa import DwaController
        if not torch.cuda.is_available():self.skipTest('CUDA unavailable')
        fixture = dwa_fixture()
        metrics = Metrics()
        from tests.test_navigation_prediction import tracked_scene,track
        from navigation.planning.people import PeopleModel
        from navigation.planning.continuity import reference_envelope
        from navigation.planning.planner import Planner
        from perception.environment.context import fingerprint
        batch=DeviceDwaBatch(metrics=metrics)
        for velocity in ([0.,0.],[.4,.2],[.95,0.]):
            feedback=dict(fixture.feedback,velocity=velocity)
            snapshot=DeviceGridSnapshot.seal(fixture.scene.geometry.metadata,
                {k:torch.tensor(v,device='cuda') for k,v in fixture.scene.geometry.layers.items()})
            batch.bind(snapshot)
            cpu=DwaController(fixture.cfg,fixture.motion,fixture.geometry)
            motion=dict(fixture.motion,collision_backend='cuda',collision_library=str(Path(__file__).resolve().parents[1]/'outputs/runtime/build/planning/libsocial_nav_collision_cuda.so'))
            gpu=DwaController(fixture.cfg,motion,fixture.geometry,device_batch=batch)
            a=cpu.command(fixture.req,fixture.scene,feedback,fixture.reference,now=10.,clock_domain='synthetic')
            with torch.cuda.stream(torch.cuda.Stream(priority=-1)):
                b=gpu.command(fixture.req,fixture.scene,feedback,fixture.reference,now=10.,clock_domain='synthetic')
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
                cpu.diagnostics=gpu.diagnostics=True
                a=cpu.command(request,scene,feedback,reference,now=10.03,clock_domain='synthetic')
                self.assertEqual(a['status'],'candidate',a)
                with torch.cuda.stream(torch.cuda.Stream(priority=-1)):
                    b=gpu.command(request,scene,feedback,reference,now=10.03,clock_domain='synthetic')
                self.assertEqual(a['status'],b['status'])
                np.testing.assert_allclose(a['velocity'],b['velocity'],atol=1e-10)
                np.testing.assert_allclose(
                    [[row[key] for key in ('index','cost','without_people')] for row in a['sampling']['scores']],
                    [[row[key] for key in ('index','cost','without_people')] for row in b['sampling']['scores']],atol=1e-10,rtol=0.)
        self.assertGreater(metrics.summary()['transfer_bytes']['h2d:dwa_risk_fields'],0)
        self.assertGreater(metrics.summary()['transfer_bytes']['h2d:dwa_groups'],0)
        self.assertGreater(metrics.summary()['transfer_bytes']['d2h:dwa_candidate_summaries'],0)

    def test_flat_map_device_upload_and_explicit_partial_export(self):
        import torch
        if not torch.cuda.is_available():self.skipTest('CUDA unavailable')
        from perception.environment.device import DeviceGridSnapshot

        host=mapped_scan(surveyed_asset(),points=[[2.2,2.35,-.2]])
        device=DeviceGridSnapshot.seal(host.metadata,{k:torch.tensor(host.layers[k],device='cuda')
            for k in ('occupancy','current_obstacle_hits')})
        metrics=Metrics()
        partial=device.materialize(consumer='safety',fields=['occupancy','current_obstacle_hits'],metrics=metrics)
        self.assertEqual(set(partial.layers),{'occupancy','current_obstacle_hits'})
        for name, values in partial.layers.items():
            np.testing.assert_array_equal(values,host.layers[name])
        self.assertNotIn('d2h:environment_host_layers',metrics.summary()['transfer_bytes'])
        self.assertFalse(partial.layers['occupancy'].flags.writeable)
