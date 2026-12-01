"""Lightweight support invariants and independent CPU/CUDA agreement."""
import copy
import unittest
import numpy as np

from perception.environment.layers import load_config,GridSnapshot,project_evidence
from perception.environment.support import NavigationSupport,finalize
from perception.environment.navigation import navigation_geometry
from tests.test_environment_navigation import observation,prior_asset,scene


def points(raw,xyz=(),moving=()):
    m=raw.metadata
    return dict(stamp_s=m['stamp_s'],identity=(m['session_id'],m['generation'],m['frame_id']),
                endpoints=np.asarray(xyz,np.float64).reshape(-1,3),transient_mask=np.asarray(moving,np.uint8))


def check_measured_clear_and_fresh_hits(test, backend):
    if backend=='cuda':
        import torch
        from perception.environment.device import DeviceGridSnapshot
        if not torch.cuda.is_available():test.skipTest('CUDA unavailable')
    prior=prior_asset()
    for moving in (None,0,1):
        with test.subTest(backend=backend, fresh_hit=moving):
            support=NavigationSupport(load_config())
            def apply(raw, observation):
                if backend=='cuda':
                    raw=DeviceGridSnapshot.seal(raw.metadata,
                        {key:torch.from_numpy(value).to('cuda:0') for key,value in raw.layers.items()})
                result=support.apply(raw,prior,observation=observation)
                return result if backend=='cpu' else finalize(result.materialize(consumer='support_test'))

            cell=(20,20)
            def state(result):
                return tuple(result.layers[name][cell] for name in
                    ('navigation_occupancy','navigation_source','navigation_source_stamp'))

            initial=observation(stamp=10.)
            test.assertEqual(state(apply(initial,points(initial,[[2.05,2.05,-.3]],[0]))),(100,10,10.))
            current=observation(stamp=10.1)
            current.layers['occupancy'][cell]=0
            # 7 cm above the raw cell ground and 13 cm above the local plane.
            current.metadata['ground_tracking']['plane_world']=[0.,0.,-.91]
            hit=points(current,[[2.05,2.05,-.78]],[moving]) if moving is not None else points(current)
            hit['cleared_obstacle_cells']=np.zeros(current.layers['occupancy'].shape,bool)
            hit['cleared_obstacle_cells'][cell]=True
            test.assertEqual(state(apply(current,hit)),
                             (0,1,10.1) if moving is None else (100,10,10.1))

            later=observation(stamp=10.4)
            later.layers['occupancy'][cell]=-1
            test.assertEqual(state(apply(later,points(later))),
                             (100,10,10.1) if moving==0 else (0,3,1.))


class SupportTests(unittest.TestCase):
    def setUp(self):
        self.config=load_config();self.support=NavigationSupport(self.config);self.prior=prior_asset()

    def raw(self,stamp=10.):return observation(np.full((60,60),-1,np.int8),stamp=stamp)

    def apply(self,raw=None,xyz=(),moving=()):
        raw=self.raw() if raw is None else raw
        return self.support.apply(raw,self.prior,observation=points(raw,xyz,moving))

    def test_expired_obstacle_restores_static_free_but_cannot_inherit_old_hit(self):
        from perception.environment.obstacle_memory import EXPIRY_LAYER
        from perception.environment.free_memory import ConfirmedFreeMemory

        raw=self.raw()
        self.apply(raw,[[2.05,2.05,-.3]],[0])
        raw=self.raw(10.2)
        mask=np.zeros(raw.layers['occupancy'].shape,bool)
        mask[20,20]=True
        raw.layers[EXPIRY_LAYER]=mask
        result=ConfirmedFreeMemory().update(self.apply(raw),self.prior)
        current=scene(result)
        nav=navigation_geometry(current,asset=self.prior,check_asset=True,include_confirmed_free=True)
        self.assertEqual(nav.layers['occupancy'][20,20],0)
        self.assertEqual(nav.layers['occupancy'][20,21],0)
        self.assertTrue(result.layers[EXPIRY_LAYER][20,20])
        self.assertEqual(result.layers['occupancy'][20,20],-1)

        raw=self.raw(10.3)
        raw.layers[EXPIRY_LAYER]=mask
        current=self.apply(raw,[[2.05,2.05,-.3]],[0])
        self.assertEqual(current.layers['navigation_occupancy'][20,20],100)
        navigation_geometry(scene(current),asset=self.prior,check_asset=True)

    def test_actual_weak_rays_are_free_but_missing_height_is_unknown(self):
        floor=np.full((1,1),-.87);config=self.config
        z=(np.arange(-8,9)+.5)*.1
        voxels=np.c_[np.full(17,.05),np.full(17,.05),z,np.full(17,.4),np.zeros(17)]
        for v,expected in ((voxels,0),(voxels[:-1],-1),(np.empty((0,5)),-1)):
            result=project_evidence(v,floor,np.ones((1,1),bool),[0,0],config,10.)
            self.assertEqual(result['occupancy'][0,0],expected)

    def test_static_free_preserves_raw_and_original_time_and_verifies(self):
        raw=self.raw();result=self.apply(raw)
        self.assertIs(raw.layers['occupancy'],result.layers['occupancy'])
        self.assertEqual(result.layers['navigation_occupancy'][20,20],0)
        self.assertEqual(result.layers['navigation_source_stamp'][20,20],1.)
        navigation_geometry(scene(result),asset=self.prior,check_asset=True,now=10.)
        with self.assertRaises(ValueError):navigation_geometry(scene(result),asset=self.prior,check_asset=True,now=11.)
        self.prior.snapshot.layers['occupancy'][20,20]=100
        with self.assertRaises(ValueError):navigation_geometry(scene(result),asset=self.prior,check_asset=True,now=10.)

    def test_static_floor_overlap_uses_twenty_centimetre_limit(self):
        for difference,expected in ((.19,0),(.21,-1)):
            with self.subTest(difference=difference):
                prior=prior_asset()
                prior.snapshot.layers['ground_z'][20,21]=-.85+difference
                raw=self.raw()
                raw.metadata['association']['map_from_local'][0][3]=.025
                result=NavigationSupport(self.config).apply(raw,prior,observation=points(raw))
                self.assertEqual(result.metadata['navigation_fusion']['ground_tolerance_m'],.20)
                self.assertEqual(result.layers['navigation_occupancy'][20,20],expected)
                self.assertEqual(result.layers['occupancy'][20,20],-1)
                navigation_geometry(scene(result),asset=prior,check_asset=True,now=10.)

    def test_assumed_free_without_observation_times_never_supports_safety(self):
        self.prior.snapshot.layers['occupancy'][:]=0
        self.prior.snapshot.layers['last_observed'][:]=np.nan
        self.prior.snapshot.layers['assumed_free']=np.ones_like(self.prior.snapshot.layers['occupancy'],bool)
        result=self.apply()
        self.assertNotIn('navigation_occupancy',result.layers)
        self.assertTrue((result.layers['occupancy']==-1).all())

    def check_manual_free_overlap(self, backend):
        if backend=='cuda':
            import torch
            from perception.environment.device import DeviceGridSnapshot
            if not torch.cuda.is_available():self.skipTest('CUDA unavailable')
        layers=self.prior.snapshot.layers
        cell=(20,21)
        layers['manual_edit']=np.zeros_like(layers['occupancy'],bool)
        layers['assumed_free']=np.zeros_like(layers['manual_edit'])
        layers['manual_edit'][cell]=layers['assumed_free'][cell]=True
        layers['last_observed'][cell]=np.nan
        for expected,source,hit,conflict in ((0,4,False,False),(100,10,True,False),(0,4,False,True)):
            with self.subTest(backend=backend,expected=expected):
                raw=self.raw()
                raw.metadata['association']['map_from_local'][0][3]=.025
                if conflict:
                    raw.layers['ground_conflict']=np.zeros_like(layers['manual_edit'])
                    raw.layers['ground_conflict'][20,20]=True
                evidence=points(raw,[[2.05,2.05,-.3]],[0]) if hit else points(raw)
                if backend=='cuda':
                    raw=DeviceGridSnapshot.seal(raw.metadata,
                        {key:torch.from_numpy(value).to('cuda:0') for key,value in raw.layers.items()})
                result=NavigationSupport(self.config).apply(raw,self.prior,observation=evidence)
                if backend=='cuda':result=finalize(result.materialize(consumer='support_test'))
                self.assertEqual(result.layers['navigation_source'][20,20],source)
                if source==4:self.assertTrue(np.isnan(result.layers['navigation_source_stamp'][20,20]))
                view=navigation_geometry(scene(result),asset=self.prior,check_asset=True)
                self.assertEqual(view.layers['occupancy'][20,20],expected)

    def test_manual_free_overlap_cpu(self):
        self.check_manual_free_overlap('cpu')

    def test_manual_free_overlap_cuda(self):
        self.check_manual_free_overlap('cuda')

    def test_no_prior_unknown_prior_wrong_floor_and_boundary_remain_unknown(self):
        raw=self.raw();empty=self.support.apply(raw,None)
        self.assertNotIn('navigation_occupancy',empty.layers)
        self.assertIs(empty.layers,raw.layers)
        self.prior.snapshot.layers['ground_z'][:]=.85
        self.assertNotIn('navigation_occupancy',self.apply().layers)
        self.prior=prior_asset();self.prior.snapshot.layers['occupancy'][20,21]=-1
        raw=self.raw(10.2);raw.metadata['association']['map_from_local'][0][3]=.001
        result=self.apply(raw)
        self.assertEqual(result.layers.get('navigation_occupancy',result.layers['occupancy'])[20,20],-1)

    def test_static_floor_survives_missing_or_noisy_current_ground(self):
        self.apply()
        raw=self.raw(10.2);raw.metadata['ground_tracking']=dict(status='unavailable')
        self.assertEqual(self.apply(raw).layers['navigation_occupancy'][20,20],0)
        raw=self.raw(10.4);raw.metadata['ground_tracking']['plane_world'][2]+=.1
        self.assertEqual(self.apply(raw).layers['navigation_occupancy'][20,20],0)
        raw=self.raw(10.6);raw.metadata['association']['valid']=False
        self.assertNotIn('navigation_occupancy',self.apply(raw).layers)

    def test_ground_missing_endpoints_overlay_and_ordinary_protection(self):
        hit=[[2.05,2.05,-.3]]
        a=self.apply(self.raw(),hit,[0]);self.assertEqual(a.layers['navigation_occupancy'][20,20],100)
        self.apply(self.raw(10.2),hit,[1])
        b=self.apply(self.raw(10.5));self.assertEqual(b.layers['navigation_occupancy'][20,20],100)
        navigation_geometry(scene(b),asset=self.prior,check_asset=True,now=10.5)
        c=self.apply(self.raw(12.1));self.assertEqual(c.layers['navigation_occupancy'][20,20],0)
        self.assertEqual(c.layers['navigation_source_stamp'][20,20],1.)
        self.apply(self.raw(12.2),hit,[1])
        self.assertEqual(self.apply(self.raw(12.3)).layers['navigation_occupancy'][20,20],100)
        self.assertEqual(self.apply(self.raw(12.5)).layers['navigation_occupancy'][20,20],0)

    def test_current_measured_clear_preserves_only_fresh_hits(self):
        check_measured_clear_and_fresh_hits(self,'cpu')

    def test_endpoint_overlay_prefers_measured_cell_height_to_low_plane(self):
        cell=(20,20)
        raw=self.raw()
        raw.layers['occupancy'][cell]=0
        raw.metadata['ground_tracking']['plane_world']=[0.,0.,-.98]
        # The plane is 13 cm too low at the observed floor return.
        scan=points(raw,[[2.05,2.05,-.85],[2.15,2.05,-.72],[2.25,2.05,-.72]],[0,0,0])
        scan['ground_z']=raw.layers['ground_z'].copy()
        scan['ground_z'][20,22]=np.nan
        result=self.support.apply(raw,self.prior,observation=scan)
        self.assertEqual(result.layers['navigation_occupancy'][cell],0)
        self.assertEqual(result.layers['navigation_source'][cell],1)
        self.assertEqual(self.support.hits[0][cell],-np.inf)
        self.assertEqual(result.layers['navigation_occupancy'][20,21],100)
        self.assertEqual(result.layers['navigation_occupancy'][20,22],100)
        navigation_geometry(scene(result),asset=self.prior,check_asset=True)

    def test_static_fallback_leaves_measured_ground_and_occupied_cells_intact(self):
        raw=self.raw()
        raw.layers['occupancy'][20,21]=100
        raw.metadata['ground_tracking']=dict(status='unavailable')
        scan=points(raw,[[2.05,2.05,-.70],[2.25,2.05,-.70]],[0,0])
        scan['ground_z']=np.full(raw.layers['occupancy'].shape,np.nan)
        scan['ground_z'][20,20]=-.70
        result=self.support.apply(raw,self.prior,observation=scan)
        np.testing.assert_array_equal(result.layers['navigation_source'][20,20:23],[3,2,10])

    def test_raw_occupied_always_wins_and_reset_drops_endpoint_history(self):
        raw=self.raw();raw.layers['occupancy'][20,20]=100
        result=self.apply(raw);self.assertEqual(result.layers['navigation_source'][20,20],2)
        self.apply(self.raw(10.2),[[2.05,2.05,-.3]],[0]);self.support.reset()
        self.assertEqual(self.apply(self.raw(10.3)).layers['navigation_occupancy'][20,20],0)

    def test_local_ground_conflicts_do_not_veto_prior_but_keep_diagnostics_bound(self):
        from perception.environment.navigation import safety_capsule
        raw=self.raw();raw.layers['ground_conflict']=np.zeros((60,60),bool)
        raw.layers['ground_conflict'][20,20]=True;raw.layers['occupancy'][20,21]=100
        raw.layers['ground_conflict'][20,21]=True
        result=self.apply(raw);nav=result.layers['navigation_occupancy']
        self.assertEqual(nav[20,20],0);self.assertEqual(nav[20,21],100)
        self.assertEqual(nav[20,22],0)
        navigation_geometry(scene(safety_capsule(result)),asset=self.prior,check_asset=True,now=10.)
        lost=copy.deepcopy(result);lost.layers.pop('ground_conflict')
        with self.assertRaises(ValueError):navigation_geometry(scene(lost),now=10.)

    def test_optional_trace_records_confirmation_and_reset_without_changing_maps(self):
        from runtime.metrics import Metrics
        import json
        traced=NavigationSupport(self.config)
        metrics=Metrics(trace_path='unused_trace_path_no_write')
        for stamp,valid in ((10.,True),(10.2,True),(10.4,False)):
            raw=self.raw(stamp);raw.metadata['association']['valid']=valid
            expected=self.support.apply(raw,self.prior,observation=points(raw))
            actual=traced.apply(raw,self.prior,observation=points(raw),metrics=metrics)
            self.assertEqual(actual.metadata,expected.metadata)
            self.assertEqual(actual.layers.keys(),expected.layers.keys())
            for key in actual.layers:np.testing.assert_equal(actual.layers[key],expected.layers[key])
        rows=list(metrics.trace_rows);json.dumps(rows,allow_nan=False)
        self.assertEqual(len(rows),3);self.assertEqual(rows[0]['measurement_stamp_s'],10.)
        self.assertEqual(rows[0]['diagnostics']['floor_source'],'selected_static_map')
        self.assertEqual(rows[-1]['diagnostics']['reset_reason'],'association_unavailable')


class SupportCudaTests(unittest.TestCase):
    def test_current_measured_clear_preserves_only_fresh_hits(self):
        check_measured_clear_and_fresh_hits(self,'cuda')

    def test_native_integer_columns_and_ordinary_hit_survive_later_person(self):
        import torch
        from perception.environment.occupancy import OccupancyTree
        from tests.test_environment_projection import height_column
        from tests.test_environment_near_field import sample
        from perception.environment.near_field import NearFieldFreeMemory
        from perception.environment.cuda_view import native_view
        if not torch.cuda.is_available():self.skipTest('CUDA unavailable')
        config=load_config();hit=np.array([[.55,.05,.5]])
        for backend in ('cpu','cuda'):
            for ground in (-.87,-.8701):
                for layers in height_column(backend,ground=ground):
                    self.assertEqual(layers['coverage'][1,10],1.)
            tree=OccupancyTree(.1,backend=backend);self.addCleanup(tree.close)
            memory=NearFieldFreeMemory(config,dict(remember_outside_ring=True,temporary_obstacle_overlay=True))
            states=[];overlay=[]
            for stamp,cloud,moving in ((1.,hit,[0]),(1.1,hit,[1]),(1.5,np.empty((0,3)),[]),(3.1,np.empty((0,3)),[])):
                tree.update(cloud,[0,0,.84],[-4,-4,-2,4,4,3],stamp,config,rays=False,
                    transient_mask=moving,transient_ttl=.2,read=False)
                states.append(bool((tree.snapshot(stamp)[:,3]>=config['occupied_probability']).any()))
                raw=sample(stamp);raw.layers['ground_support'][40,45]=True
                if backend=='cpu':view=memory.update(raw,cloud,transient_mask=moving).layers
                else:view,_=native_view(tree,raw.layers['ground_z'],raw.layers['ground_support'],[-4,-4],config,stamp,cloud,
                    source_layers=raw.layers,metadata=raw.metadata,policy=memory,transient_mask=moving)
                overlay.append(int(view['occupancy'][40,45]))
            self.assertEqual(states,[True,True,True,False]);self.assertEqual(overlay,[100,100,100,-1])

    def test_rotation_overlap_missing_ground_roll_and_streams_match_cpu(self):
        import torch
        from scipy.spatial.transform import Rotation
        from perception.environment.device import DeviceGridSnapshot
        from perception.environment.obstacle_memory import EXPIRY_LAYER
        if not torch.cuda.is_available():self.skipTest('CUDA unavailable')
        config=load_config();prior=prior_asset();prior.snapshot.layers['occupancy'][10:12,20:23]=100
        prior.snapshot.layers['occupancy'][25:27,30:33]=-1
        for angles in ((0,0,0),(.02,-.015,.31)):
            host=NavigationSupport(config);gpu=NavigationSupport(config)
            transform=np.eye(4);transform[:3,:3]=Rotation.from_euler('xyz',angles).as_matrix()
            stream=torch.cuda.Stream()
            for j in range(6):
                raw=observation(np.full((60,60),-1,np.int8),stamp=10.+.2*j,origin=(.1*j,0.))
                raw.metadata['association']['map_from_local']=transform.tolist()
                raw.layers['ground_conflict']=np.zeros(raw.layers['occupancy'].shape,bool)
                raw.layers['ground_conflict'][20:23,20:25]=True
                raw.layers[EXPIRY_LAYER]=np.zeros(raw.layers['occupancy'].shape,bool)
                raw.layers[EXPIRY_LAYER][22,26]=True
                xyz=[[2.05,2.05,-.3]] if j<2 else []
                obs=points(raw,xyz,[j] if xyz else [])
                obs['ground_z']=raw.layers['ground_z']
                if j==2:
                    raw.layers['occupancy'][20,18]=0
                    obs['cleared_obstacle_cells']=np.zeros(raw.layers['occupancy'].shape,bool)
                    obs['cleared_obstacle_cells'][20,18]=True
                expected=host.apply(raw,prior,observation=obs)
                with torch.cuda.stream(stream):
                    device=DeviceGridSnapshot.seal(raw.metadata,{k:torch.from_numpy(v).to('cuda:0') for k,v in raw.layers.items()})
                    result=gpu.apply(device,prior,observation=obs)
                actual=finalize(result.materialize(consumer='support_test'))
                for name in ('navigation_occupancy','navigation_source','navigation_source_stamp'):
                    np.testing.assert_equal(actual.layers[name],expected.layers[name],err_msg=name)
                if angles==(0,0,0):
                    self.assertEqual(actual.layers['navigation_occupancy'][22,26],0)
                navigation_geometry(scene(actual),asset=prior,check_asset=True,now=raw.metadata['stamp_s'])
