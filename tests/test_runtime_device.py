"""Explicit CUDA parity for the device output boundary, not repeated pipeline tests."""
from pathlib import Path
import unittest
import numpy as np
from perception.environment.layers import LocalEnvironmentMap,load_config
from perception.environment.occupancy import OccupancyTree
from runtime.metrics import Metrics
from tests.navigation_fixtures import bundle, dwa_fixture, dwa_inputs


class DeviceBoundaryTests(unittest.TestCase):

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

    def test_runtime_environment_library_uses_the_fixed_integer_height_projection(self):
        import torch
        if not torch.cuda.is_available(): self.skipTest('CUDA unavailable')
        from tests.test_environment_projection import height_column
        library=Path(__file__).resolve().parents[1]/'outputs/runtime/build/environment/libsocial_nav_occupancy_cuda.so'
        for settings in (dict(),dict(missing=(8,)),dict(occupied=True)):
            expected,actual=height_column('cuda',library=library,**settings)
            np.testing.assert_array_equal(actual['occupancy'],expected['occupancy'])
            np.testing.assert_array_equal(actual['coverage'],expected['coverage'])
        _,complete=height_column('cuda',library=library)
        self.assertEqual(complete['coverage'][1,10],1.)

    def test_fused_navigation_keeps_raw_device_evidence_and_matches_cpu_control(self):
        import torch
        if not torch.cuda.is_available(): self.skipTest('CUDA unavailable')
        from tests.test_environment_navigation import observation, prior_asset, scene
        from perception.environment.navigation import NAVIGATION_DTYPES
        from perception.environment.support import NavigationSupport, finalize
        from tests.test_environment_support import points
        from perception.environment.device import DeviceGridSnapshot
        from navigation.control.device import DeviceDwaBatch
        from navigation.control.dwa import DwaController
        from navigation.planning.planner import Planner
        from navigation.planning.continuity import reference_envelope
        fixture = dwa_fixture()
        prior = prior_asset()
        cells=np.zeros((60,60),np.int8);cells[18:23,18:23]=-1
        config=load_config();fusion=NavigationSupport(config);device_fusion=NavigationSupport(config)
        raw=observation(cells);fused=fusion.apply(raw,prior,observation=points(raw));current=scene(fused)
        original=DeviceGridSnapshot.seal(raw.metadata,{k:torch.tensor(v,device='cuda') for k,v in raw.layers.items()})
        derived=device_fusion.apply(original,prior,observation=points(raw))
        host=finalize(derived.materialize(consumer='test_navigation'))
        derived=DeviceGridSnapshot.seal(host.metadata,derived.consume())
        self.assertEqual(original.consume()['occupancy'][20,20].item(),-1)
        self.assertEqual(derived.consume()['navigation_occupancy'][20,20].item(),0)
        for name in NAVIGATION_DTYPES:
            np.testing.assert_array_equal(derived.materialize(consumer='test_navigation',fields=[name]).layers[name],fused.layers[name])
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

    def test_fixed_replay_map_preserves_static_and_current_stamps_on_cuda(self):
        import torch
        if not torch.cuda.is_available():
            self.skipTest('CUDA unavailable')
        from perception.environment.device import DeviceGridSnapshot
        from perception.environment.navigation import NAVIGATION_DTYPES
        from perception.environment.support import NavigationSupport, finalize
        from tests.test_environment_navigation import observation, prior_asset
        from tests.test_environment_support import points

        library = Path(__file__).resolve().parents[1]/'outputs/runtime/build/environment/libsocial_nav_occupancy_cuda.so'
        config = load_config()
        prior = prior_asset()
        prior.snapshot.layers['last_observed'][20, 20:22] = 12.
        prior.snapshot.layers['last_observed'][20, 22] = np.nan
        cells = np.zeros((60, 60), np.int8)
        cells[20, 20:23] = -1
        cells[20, 23] = 100
        raw = observation(cells)
        endpoint = points(raw, [[2.05, 2.05, -.3]], [0])
        device = DeviceGridSnapshot.seal(raw.metadata,
            {name: torch.from_numpy(value).to('cuda') for name, value in raw.layers.items()})

        for fixed_map in (False, True):
            with self.subTest(fixed_map=fixed_map):
                cpu = NavigationSupport(config, replay_fixed_map=fixed_map)
                cuda = NavigationSupport(config, library=library, replay_fixed_map=fixed_map)
                expected = cpu.apply(raw, prior, observation=endpoint)
                fused = cuda.apply(device, prior, observation=endpoint)
                result = finalize(fused.materialize(consumer='test_fixed_replay_map'))
                for name in ('occupancy', 'last_observed', *NAVIGATION_DTYPES):
                    np.testing.assert_array_equal(result.layers[name], expected.layers[name])
                np.testing.assert_array_equal(result.layers['occupancy'], raw.layers['occupancy'])
                np.testing.assert_array_equal(result.layers['last_observed'], raw.layers['last_observed'])
                np.testing.assert_array_equal(result.layers['navigation_source'][20, 20:24],
                    [10, 3, 0, 2] if fixed_map else [0, 0, 0, 2])
                np.testing.assert_array_equal(result.layers['navigation_source_stamp'][20, 20:24],
                    [10., 12., np.nan, 10.] if fixed_map else [np.nan, np.nan, np.nan, 10.])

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
        cpu=DwaController(fixture.cfg,fixture.motion,fixture.geometry)
        gpu=DwaController(fixture.cfg,motion,fixture.geometry,device_batch=batch)
        cpu.diagnostics=gpu.diagnostics=True
        feedback=dict(fixture.feedback,velocity=[.45,0.])
        a=cpu.command(request,scene,feedback,reference,now=10.03,clock_domain='synthetic')
        self.assertEqual(a['status'],'candidate',a)
        with torch.cuda.stream(torch.cuda.Stream(priority=-1)):
            b=gpu.command(request,scene,feedback,reference,now=10.03,clock_domain='synthetic')
        self.assertEqual(a['status'],b['status']);np.testing.assert_allclose(a['velocity'],b['velocity'],atol=1e-10)
        np.testing.assert_allclose(
            [[row[key] for key in ('index','cost','without_people')] for row in a['sampling']['scores']],
            [[row[key] for key in ('index','cost','without_people')] for row in b['sampling']['scores']],atol=1e-10,rtol=0.)
        self.assertGreater(metrics.summary()['transfer_bytes']['h2d:dwa_risk_fields'],0)
        self.assertGreater(metrics.summary()['transfer_bytes']['h2d:dwa_groups'],0)
        self.assertGreater(metrics.summary()['transfer_bytes']['d2h:dwa_candidate_summaries'],0)

    def test_device_projection_and_explicit_partial_export(self):
        import torch
        if not torch.cuda.is_available():self.skipTest('CUDA unavailable')
        library=Path(__file__).resolve().parents[1]/'outputs/runtime/build/environment/libsocial_nav_occupancy_cuda.so'
        config=load_config();config['compute'].update(backend='cuda',device=0)
        make=lambda resolution:OccupancyTree(resolution,library=library,backend='cuda')
        host=LocalEnvironmentMap(config,tree_factory=make);device=LocalEnvironmentMap(config,tree_factory=make)
        self.addCleanup(host.close);self.addCleanup(device.close)
        x,y=np.meshgrid(np.linspace(-3,3,40),np.linspace(-3,3,40));cloud=np.c_[x.ravel(),y.ravel(),np.full(x.size,-.85)]
        metrics=Metrics()
        for i in range(5):
            expected=host.update(cloud,np.eye(4),1+i*.1,('device-test',0),scan_duration=.1)
            actual=device.update(cloud,np.eye(4),1+i*.1,('device-test',0),scan_duration=.1,device='cuda:0',metrics=metrics)
        cpu=actual.materialize(consumer='test_parity',metrics=metrics)
        self.assertEqual(set(cpu.layers),set(expected.layers))
        for k,v in expected.layers.items():
            self.assertEqual(cpu.layers[k].dtype,v.dtype)
            np.testing.assert_allclose(cpu.layers[k],v,atol=3e-7,rtol=3e-7,err_msg=k)
        partial=actual.materialize(consumer='safety',fields=['occupancy','person_background_free'],metrics=metrics)
        self.assertEqual(set(partial.layers),{'occupancy','person_background_free'})
        self.assertNotIn('d2h:environment_host_layers',metrics.summary()['transfer_bytes'])
        self.assertFalse(partial.layers['occupancy'].flags.writeable)
