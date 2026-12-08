"""Reference-only evidence projection, with independent polygon overlap checks."""
import unittest
from pathlib import Path
import numpy as np

from perception.environment.layers import GridSnapshot
from navigation.planning.overlay import reference_overlay,overlap_states
from navigation.planning.footprint import VehicleGeometry,polygon_cells
from navigation.planning.inputs import load_config
from navigation.planning.planner import Planner
from tests.navigation_fixtures import asset,bundle,request

POSE_LIBRARY=Path('outputs/runtime/build/planning/libsocial_nav_pose_search.so')

class ReferenceOverlayTests(unittest.TestCase):
    def setUp(self):
        self.scene=bundle();self.local=self.scene.geometry
        cells=np.zeros((60,60),np.int8);cells[20,20]=-1;cells[30,30]=100
        self.prior=asset(cells).snapshot

    def apply(self,local=None,transform=None):
        return reference_overlay(self.prior,local or self.local,self.local.layers['occupancy'],
            np.eye(3) if transform is None else transform,self.scene)

    def test_expired_obstacle_projects_by_overlap_until_cleared(self):
        from perception.environment.obstacle_memory import EXPIRY_LAYER
        from perception.environment.changes import reference_grid

        cells = self.local.layers['occupancy']
        cells[25, 25:28] = -1
        expiry = np.zeros_like(cells, dtype=bool)
        expiry[25, 26] = True
        self.local.layers[EXPIRY_LAYER] = expiry
        self.prior.layers['occupancy'][25, 26] = 100
        conditional = np.zeros_like(expiry)
        conditional[25, 26] = True
        self.prior.layers['conditional_obstacle'] = conditional

        transform = np.eye(3)
        transform[0, 2] = .03
        def states():
            overlay, _ = self.apply(transform=transform)
            return reference_grid(overlay, geometry_only=True).layers['occupancy'][25, 25:28].tolist()

        # One pending local cell overlaps a static free cell and a conditional obstacle.
        self.assertEqual(states(), [-1, -1, 0])
        cells[25, 25] = 100
        self.assertEqual(states(), [100, -1, 0])
        expiry[:] = False
        cells[25, 25] = -1
        self.assertEqual(states(), [0, 0, 0])
        self.assertTrue(self.prior.layers['conditional_obstacle'][25, 26])

    def test_existing_local_free_complements_unknown_without_mutating_evidence(self):
        original=self.prior.layers['occupancy'].copy()
        result,report=self.apply()
        self.assertEqual(result.layers['occupancy'][20,20],0)
        self.assertEqual(result.layers['occupancy'][30,30],100)
        self.assertEqual(report['unknown_to_free'],1)
        self.assertEqual(report['source_as_of'],self.scene.record['as_of'])
        self.assertEqual(report['source_scene'],self.scene.record['input_fingerprint'])
        self.assertFalse(report['persistent']);self.assertNotIn('last_observed',result.layers)
        self.assertFalse(result.layers['occupancy'].flags.writeable)
        np.testing.assert_array_equal(self.prior.layers['occupancy'],original)

    def test_pending_projection_preserves_verified_static_free_baseline(self):
        from navigation.planning.overlay import unresolved_obstacles
        from perception.environment.obstacle_memory import EXPIRY_LAYER
        pending=np.ones((1,4),bool)
        layers={EXPIRY_LAYER:pending,'navigation_source':np.array([[3,4,1,2]],np.uint8),
                'navigation_occupancy':np.array([[0,0,0,100]],np.int8)}
        detail=GridSnapshot(dict(navigation_fusion=dict(static_free_baseline=True)),layers)
        self.assertEqual(unresolved_obstacles(detail).tolist(),[[False,False,True,True]])
        flat=GridSnapshot(dict(navigation_fusion=dict(method='flat_static_map')),layers)
        self.assertEqual(unresolved_obstacles(flat).tolist(),[[False,False,True,True]])

    def test_flat_pending_overlap_cannot_erase_supported_destination_cell(self):
        from types import SimpleNamespace
        from perception.environment.obstacle_memory import EXPIRY_LAYER
        from navigation.planning.overlay import projection, projected_unresolved_obstacles

        cells = self.local.layers['occupancy']
        pending = np.zeros_like(cells,dtype=bool)
        pending[25,26] = True
        layers = {EXPIRY_LAYER:pending,'navigation_source':np.where(pending,7,0).astype(np.uint8),
                  'navigation_occupancy':np.full_like(cells,-1)}
        raw = GridSnapshot(dict(self.local.metadata,navigation_fusion=dict(method='flat_static_map'),
                                stamp_s=2.),layers)
        transform = np.eye(3)
        transform[0,2] = .03
        y,x,points = projection(self.prior,self.local,transform)
        measured = np.zeros_like(cells,dtype=bool)
        dates = np.full_like(cells,3.,dtype=float)
        flat_prior = SimpleNamespace(measured=measured,manual=np.zeros_like(measured),
                                     dates=dates,manual_available_from=dates)
        base = projected_unresolved_obstacles(self.prior,self.local,transform,y,x,points,raw,
                                              flat_prior=flat_prior)
        candidates = np.flatnonzero(base)
        self.assertGreaterEqual(len(candidates),2)
        yy,xx = y[candidates],x[candidates]
        measured[yy,xx]=True
        dates[yy[0],xx[0]]=1.
        fixed = projected_unresolved_obstacles(self.prior,self.local,transform,y,x,points,raw,
                                               flat_prior=flat_prior)
        np.testing.assert_array_equal(np.flatnonzero(fixed),candidates[1:])

    def test_native_flat_evidence_uses_full_asset_indices_and_preserves_static_support(self):
        from perception.environment.flat_map import CURRENT_HIT, GROUND_DROP, LOCAL_FREE, PENDING, RETAINED, FlatPrior

        cells = np.zeros((4, 8), np.int8)
        cells[1, 1:4] = [-1, 100, -1]
        dates = np.full(cells.shape, 1.)
        dates[1, 5] = 12.
        prior = GridSnapshot(dict(self.prior.metadata, shape=list(cells.shape), origin_xy=[1., 2.],
                                  source_window_xyxy=[10, 20, 18, 24]),
                             dict(occupancy=cells, ground_z=np.zeros_like(dates),
                                  ground_support=np.ones(cells.shape, bool), last_observed=dates))
        self.local.layers['occupancy'][:] = 100
        self.local.metadata.update(navigation_fusion=dict(method='flat_static_map'),
                                   map_evidence_window=[11, 21, 18, 22])
        self.local.layers['map_evidence'] = np.array(
            [[LOCAL_FREE, LOCAL_FREE, 0, PENDING, PENDING, RETAINED, GROUND_DROP]], np.uint8)
        transform = np.array([[.8, -.6, .04], [.6, .8, -.05], [0., 0., 1.]])
        result, report = reference_overlay(prior, self.local, self.local.layers['occupancy'], transform,
                                           self.scene, flat_prior=FlatPrior.prepare(prior))
        self.assertEqual(report['projection'], 'native_static_map_cells')
        self.assertEqual(report['pending_reobservation'], 1)
        self.assertEqual(result.layers['occupancy'][1].tolist(), [0, 0, 100, -1, 0, -1, 100, 100])
        self.assertEqual(result.layers['occupancy'][0].tolist(), [0]*8)
        self.local.layers['map_evidence'][0, 0] = CURRENT_HIT
        taken, _ = reference_overlay(prior, self.local, self.local.layers['occupancy'], transform, self.scene)
        self.assertEqual(taken.layers['occupancy'][1, 1], 100)

    def test_fractional_flat_projection_does_not_widen_hits_in_search_or_recheck(self):
        from navigation.planning.motion import load_motion_config
        from navigation.planning.reference import ReferenceRuntime
        from perception.environment.layers import load_config as environment_config
        from perception.environment.scene import assemble_scene
        from tests.navigation_fixtures import FakeWorker, mapped_scan, surveyed_asset

        source = surveyed_asset()
        measured = np.zeros((60, 60), np.int8)
        measured[26, 32] = 100
        association = np.eye(4)
        association[:2, 3] = [.03, .04]
        config = environment_config()
        scan = mapped_scan(source, config=config, cells=measured,
                           association={'map_from_local': association.tolist()})
        scene = assemble_scene(scan, clock_domain='synthetic', settings=config['scene'])
        contact = scene.verify_navigation(asset=source, check_asset=True)
        tiny = VehicleGeometry([[-.02,-.02],[.02,-.02],[.02,.02],[-.02,.02]], np.eye(4), source='test')
        planning = load_config()
        planning['safety_margin_m'] = .01
        planner = Planner(planning, tiny)
        captured = []
        req = request('mapped', goal=[3.6, 2.53], algorithm='astar')
        output = planner.query(req, scene=scene, asset=source, now=10., clock_domain='synthetic',
                               on_mapped_grid=lambda grid, _: captured.append(grid))
        self.assertEqual(output['status'], 'path_found', output['reason'])
        self.assertEqual(output['reference_overlay']['current_occupied_added'], 1)
        np.testing.assert_array_equal(np.argwhere(captured[0].layers['occupancy'] == 100), [[26, 32]])
        repeated = planner.query(req, scene=scene, asset=source, now=10., clock_domain='synthetic')
        self.assertTrue(repeated['reference_work_reused'])
        self.assertTrue(repeated['costmap_reused'])
        legacy_scan = GridSnapshot({k:v for k,v in scan.metadata.items() if k != 'map_evidence_window'},
                                   {k:v for k,v in scan.layers.items() if k != 'map_evidence'})
        legacy_scene = assemble_scene(legacy_scan, clock_domain='synthetic', settings=config['scene'])
        legacy = planner.query(req, scene=legacy_scene, asset=source, now=10., clock_domain='synthetic')
        self.assertEqual(legacy['reference_overlay']['projection'], 'positive_area_SE2_overlap_at_current_base')
        self.assertGreater(legacy['reference_overlay']['current_occupied_added'], 1)
        with ReferenceRuntime(planning, load_motion_config(), tiny, worker_factory=FakeWorker) as runtime:
            def check(y):
                return runtime._mapped_evidence_status(dict(request=req), scene, source, source.snapshot,
                    np.array([[3.15, y, 0.], [3.4, y, 0.]]), contact)
            self.assertEqual(check(2.53), 'free')
            self.assertEqual(check(2.65), 'occupied')

    def test_native_flat_overlay_preserves_person_contact_without_verified_background(self):
        from perception.environment.person_objects import circle_view

        person = dict(identity=['tracker', 0, 'a'], xy=[2.05, 2.05], radius_m=.3)
        self.local.metadata.update(navigation_fusion=dict(method='flat_static_map'),
            map_evidence_window=[0, 0, 60, 60],
            person_objects=dict(method='tracked_person_circles', stamp_s=10., people_source='test',
                                local_identity=['test', 0, 'odom'], objects=[person]))
        self.local.layers['map_evidence'] = np.zeros((60, 60), np.uint8)
        contact = circle_view(self.local, [person])
        hard, _ = self.apply(local=contact)
        self.assertEqual(hard.layers['occupancy'][20, 21], 100)
        timed, report = reference_overlay(self.prior, self.local, self.local.layers['occupancy'],
                                          np.eye(3), self.scene, people_contact=contact)
        self.assertGreater(report['timed_people_cells'], 0)
        self.assertEqual(timed.layers['occupancy'][20, 21], 0)
        self.assertEqual(timed.layers['occupancy'][20, 20], 100)

    def test_native_occlusion_probe_preserves_other_people_and_current_hits(self):
        from navigation.planning.overlay import native_reference_overlay_cells
        from perception.environment.flat_map import CURRENT_HIT
        from perception.environment.person_objects import circle_view

        hidden = dict(identity=['tracker', 0, 'a'], xy=[2.05, 2.05], radius_m=.3, current_only=True)
        other = dict(identity=['tracker', 0, 'b'], xy=[4.05, 2.05], radius_m=.3)
        self.local.metadata.update(navigation_fusion=dict(method='flat_static_map'),
            map_evidence_window=[0, 0, 60, 60],
            person_objects=dict(method='tracked_person_circles', stamp_s=10., people_source='test',
                                local_identity=['test', 0, 'odom'], objects=[hidden, other]))
        native = self.local.layers['map_evidence'] = np.zeros((60, 60), np.uint8)
        native[20, 22] = CURRENT_HIT

        def hits(local, **kwargs):
            y, x, hit, *_ = native_reference_overlay_cells(self.prior, local, self.local, np.eye(3), **kwargs)
            return set(zip(y[hit], x[hit]))

        normal = hits(circle_view(self.local, [hidden, other]))
        probe = hits(circle_view(self.local, [other]), person_objects=[other])
        self.assertIn((20, 21), normal)
        self.assertNotIn((20, 21), probe)
        self.assertIn((20, 22), probe)
        self.assertIn((20, 40), probe)

    def test_static_derived_free_cannot_recursively_supply_prior_unknowns(self):
        self.local.layers['occupancy'][20,20]=-1
        derived=GridSnapshot(self.local.metadata,dict(occupancy=np.zeros((60,60),np.int8)))
        result,_=self.apply(derived)
        self.assertEqual(result.layers['occupancy'][20,20],-1)

    def test_current_endpoint_overlay_vetoes_free_raw_background(self):
        cells=self.local.layers['occupancy'].copy();cells[20,20]=100
        result,_=self.apply(GridSnapshot(self.local.metadata,dict(occupancy=cells)))
        self.assertEqual(result.layers['occupancy'][20,20],100)

    def test_free_centre_does_not_hide_unknown_or_occupied_corner(self):
        transform=np.eye(3);transform[0,2]=.03
        for value in (-1,100):
            self.local.layers['occupancy'][20,21]=value
            result,_=self.apply(transform=transform)
            self.assertEqual(result.layers['occupancy'][20,20],100 if value==100 else -1)

    def test_live_obstacle_overrides_free_and_conditional_prior_then_withdraws(self):
        from perception.environment.changes import reference_grid
        conditional=np.zeros((60,60),bool);conditional[25,25]=True
        self.prior.layers['occupancy'][25,25]=100
        prior=GridSnapshot(self.prior.metadata,dict(occupancy=self.prior.layers['occupancy'],conditional_obstacle=conditional))
        original=prior.layers['occupancy'].copy()
        self.local.layers['occupancy'][25,25]=100;self.local.layers['occupancy'][25,26]=100
        result,report=reference_overlay(prior,self.local,self.local.layers['occupancy'],np.eye(3),self.scene)
        search=reference_grid(result,geometry_only=True)
        self.assertEqual(search.layers['occupancy'][25,25],100)
        self.assertEqual(search.layers['occupancy'][25,26],100)
        self.assertEqual(report['current_occupied_added'],1)
        np.testing.assert_array_equal(prior.layers['occupancy'],original)
        self.assertTrue(prior.layers['conditional_obstacle'][25,25])
        self.local.layers['occupancy'][25,25:27]=0
        later,_=reference_overlay(prior,self.local,self.local.layers['occupancy'],np.eye(3),self.scene)
        self.assertEqual(reference_grid(later,geometry_only=True).layers['occupancy'][25,25],0)
        self.assertEqual(later.layers['occupancy'][25,26],0)

    def test_next_query_withdraws_unavailable_support_and_keeps_static_asset(self):
        result,_=self.apply();self.assertEqual(result.layers['occupancy'][20,20],0)
        self.local.layers['occupancy'][:]=-1
        later,_=self.apply();self.assertEqual(later.layers['occupancy'][20,20],-1)
        self.assertEqual(self.prior.layers['occupancy'][20,20],-1)

    def test_outside_local_coverage_and_large_tilt_cannot_supply_free(self):
        transform=np.eye(3);transform[0,2]=4.
        result,_=self.apply(transform=transform)
        self.assertEqual(result.layers['occupancy'][20,20],-1)
        c,s=np.cos(.2),np.sin(.2);tilt=np.eye(4);tilt[:3,:3]=[[c,0,s],[0,1,0],[-s,0,c]]
        self.scene.record['prior']['map_from_local']=tilt.tolist()
        result,report=self.apply();self.assertEqual(result.layers['occupancy'][20,20],-1)
        self.assertEqual(report['reason'],'map_local_tilt_exceeds_planar_limit')

    def test_vector_projection_matches_independent_polygon_intersections(self):
        rng=np.random.default_rng(1105)
        cells=rng.choice([0,-1,100],size=(60,60),p=[.85,.08,.07]).astype(np.int8)
        self.local.layers['occupancy'][:]=cells
        y,x=np.indices(cells.shape);centres=np.c_[x.ravel()+.5,y.ravel()+.5]*.1
        points=rng.uniform(1,5,(20,2));corners=np.array([[-1,-1],[1,-1],[1,1],[-1,1]])*.07
        for angle in (.17,.8,1.4):
            c,s=np.cos(angle),np.sin(angle);rotation=np.array([[c,-s],[s,c]])
            free,hit=overlap_states(points,rotation,.14,self.local,cells)
            for i,p in enumerate(points):
                keep=polygon_cells(corners@rotation+p,centres,.05)
                values=cells.ravel()[keep]
                self.assertEqual(free[i],bool(np.all(values==0)))
                self.assertEqual(hit[i],bool(np.any(values==100)))

    def test_obstacle_projection_matches_all_cell_overlaps_when_rotated(self):
        cells=np.zeros((60,60),np.int8);cells[15:18,20]=100;cells[36,40]=100
        self.local.layers['occupancy'][:]=cells
        self.prior.layers['occupancy'][:]=0
        angle=.63;c,s=np.cos(angle),np.sin(angle)
        transform=np.array([[c,-s,1.3],[s,c,-.6],[0.,0.,1.]])
        result,_=self.apply(transform=transform)
        y,x=np.indices((60,60));xy=np.c_[x.ravel()+.5,y.ravel()+.5]*.1
        points=xy@transform[:2,:2].T+transform[:2,2]
        _,expected=overlap_states(points,transform[:2,:2].T,.1,self.local,cells)
        np.testing.assert_array_equal(result.layers['occupancy']==100,expected.reshape(60,60))

    @unittest.skipUnless(POSE_LIBRARY.is_file(),'Native pose search library not built')
    def test_mapped_search_and_current_check_accept_the_same_known_free_start(self):
        cfg=load_config();geometry=VehicleGeometry([[-.2,-.2],[.2,-.2],[.2,.2],[-.2,.2]],np.eye(4),source='synthetic')
        cfg['algorithm']='hybrid_astar'
        cfg['pose_search']['native_library']='outputs/runtime/build/planning/libsocial_nav_pose_search.so'
        source=asset();source.snapshot.layers['occupancy'][20,20]=-1
        planner=Planner(cfg,geometry)
        result=planner.query(request('mapped',goal=[4.,2.]),scene=self.scene,asset=source,now=10.,clock_domain='synthetic')
        self.assertEqual(result['status'],'path_found',result)
        self.assertEqual(result['local_start_footprint'],'free')
        self.assertEqual(result['reference_overlay']['unknown_to_free'],1)
        self.assertEqual(source.snapshot.layers['occupancy'][20,20],-1)
        self.assertTrue(result['current_path_valid'])

    @unittest.skipUnless(POSE_LIBRARY.is_file(),'Native pose search library not built')
    def test_mapped_old_path_is_replanned_around_new_obstacle(self):
        from navigation.planning.footprint import swept_check
        cfg=load_config();cfg['algorithm']='hybrid_astar'
        cfg['pose_search']['native_library']='outputs/runtime/build/planning/libsocial_nav_pose_search.so'
        geometry=VehicleGeometry([[-.2,-.2],[.2,-.2],[.2,.2],[-.2,.2]],np.eye(4),source='synthetic')
        planner=Planner(cfg,geometry);source=asset();req=request('mapped',goal=[4.5,2.])
        first=planner.query(req,scene=bundle(),asset=source,now=10.,clock_domain='synthetic')
        self.assertEqual(first['status'],'path_found',first)
        cells=np.zeros((60,60),np.int8);cells[17:23,30]=100
        second=planner.query(req,scene=bundle(cells),asset=source,now=10.,clock_domain='synthetic')
        self.assertEqual(second['status'],'path_found',second)
        self.assertNotIn('reference_continuity',second)
        self.assertGreater(second['reference_overlay']['current_occupied_added'],0)
        self.assertEqual(swept_check(bundle(cells).geometry,geometry,second['path'],cfg['safety_margin_m'],cfg['max_path_samples'],prefix=False)['status'],'free')

    @unittest.skipUnless(POSE_LIBRARY.is_file(),'Native pose search library not built')
    def test_new_full_barrier_does_not_reuse_old_route(self):
        cfg=load_config();cfg['algorithm']='hybrid_astar'
        cfg['pose_search']['native_library']='outputs/runtime/build/planning/libsocial_nav_pose_search.so'
        geometry=VehicleGeometry([[-.2,-.2],[.2,-.2],[.2,.2],[-.2,.2]],np.eye(4),source='synthetic')
        planner=Planner(cfg,geometry);source=asset();req=request('mapped',goal=[4.5,2.])
        first=planner.query(req,scene=bundle(),asset=source,now=10.,clock_domain='synthetic')
        self.assertEqual(first['status'],'path_found',first)
        cells=np.zeros((60,60),np.int8);cells[:,30]=100
        blocked=planner.query(req,scene=bundle(cells),asset=source,now=10.,clock_domain='synthetic')
        self.assertNotEqual(blocked['status'],'path_found')
        self.assertNotIn('reference_continuity',blocked)

    def test_timed_person_only_delegates_verified_free_background(self):
        contact=self.local.layers['occupancy'].copy()
        contact[20,20]=contact[25,25]=contact[30,30]=100
        physical=GridSnapshot(self.local.metadata,dict(occupancy=contact))
        merged,report=reference_overlay(self.prior,self.local,self.local.layers['occupancy'],
            np.eye(3),self.scene,people_contact=physical)
        self.assertGreater(report['timed_people_cells'],0)
        self.assertEqual(merged.layers['occupancy'][25,25],0)
        self.assertEqual(merged.layers['occupancy'][20,20],100)
        self.assertEqual(merged.layers['occupancy'][30,30],100)
        self.assertEqual(physical.layers['occupancy'][25,25],100)

    def test_wait_or_change_corridor_depends_on_pedestrian_motion(self):
        from navigation.planning.people import PeopleModel
        from navigation.planning.planner import compare_person_detour
        from perception.visualization.navigation import person_heatmap
        from tests.navigation_fixtures import square_vehicle_geometry
        from tests.test_navigation_prediction import track,tracked_scene
        straight=[[2.,2.,0.],[6.,2.,0.]]
        detour=[[2.,2.,0.],[2.8,3.,.5],[4.4,3.,0.],[6.,2.,0.]]
        settings=dict(wait_s=2.,linear_mps=.8,reverse_mps=.3,angular_rps=.8)
        for velocity,should_detour in [((0.,0.,0.),True),((0.,1.,0.),False)]:
            model=PeopleModel(tracked_scene([track(3.8,2.,velocity)]),load_config()['people'])
            result=compare_person_detour(model,square_vehicle_geometry(),straight[0],straight,detour,settings)
            self.assertEqual(result['prefer_detour'],should_detour,result)
            xy,field,labels=person_heatmap(model,[[0,0],[6,6]],1.)
            self.assertEqual(labels[0][0],'a')
            self.assertLess(np.linalg.norm(xy[field.argmax()]-[3.8,2.+velocity[1]]),.2)

    def test_rolling_person_detour_compares_up_to_the_same_corridor_station(self):
        from navigation.planning.people import PeopleModel
        from navigation.planning.planner import compare_person_detour
        from tests.navigation_fixtures import square_vehicle_geometry
        from tests.test_navigation_prediction import track,tracked_scene
        original=np.array([[2.,2.,0.],[4.,2.,0.],[9.,2.,0.]])
        alternative=np.array([[2.,2.,0.],[3.,2.5,0.],[5.,2.,0.]])
        model=PeopleModel(tracked_scene([track(3.,2.)]),load_config()['people'])
        settings=dict(wait_s=1.5,linear_mps=.8,reverse_mps=.3,angular_rps=.8)
        comparison=compare_person_detour(model,square_vehicle_geometry(),original[0],original,
                                        alternative,settings,rolling_segment=True)
        self.assertAlmostEqual(comparison['wait']['travel_s'],1.5+3./.8)

    @unittest.skipUnless(POSE_LIBRARY.exists(),'native planner unavailable')
    def test_pedestrian_passage_reuses_short_route_until_detour_is_requested(self):
        from perception.environment.scene import assemble_scene
        from perception.environment.layers import load_config as environment_config
        from tests.navigation_fixtures import square_vehicle_geometry
        from tests.test_environment_scene import person
        from tests.test_navigation_prediction import track
        source=person(10.)
        source['localization_binding']['session_id']='test'
        source['covariance_order']=['x','y','z','dx','dy','dz','yaw','vx','vy','vz']
        source['tracks']=[track(3.2,2.)]
        raw=bundle().geometry
        raw.metadata['person_objects']=dict(method='tracked_person_circles',stamp_s=10.,
            local_identity=['test',0,'odom'],people_source=source['input_fingerprint'],
            objects=[dict(identity=['tracker_session',7,'a'],xy=[3.2,2.],radius_m=.42)])
        scene=assemble_scene(raw,clock_domain='synthetic',settings=environment_config()['scene'],people=source)
        cfg=load_config();cfg['algorithm']='hybrid_astar'
        cfg['pose_search']['native_library']=str(POSE_LIBRARY)
        cfg['local_replanning']['enabled']=False
        planner=Planner(cfg,square_vehicle_geometry())
        req=request('mapped',goal=[4.8,2.])
        # Two doors in one wall. The person fills the opening on the straight route.
        wall=np.zeros((60,60),np.int8)
        wall[:,31:33]=100
        wall[15:26,31:33]=0
        wall[33:49,31:33]=0
        source_map=asset(wall)
        def query(**kwargs):
            return planner.query(req,scene=scene,asset=source_map,now=10.,clock_domain='synthetic',**kwargs)
        original=query()
        self.assertEqual(original['status'],'path_found',original['reason'])
        self.assertGreater(original['reference_overlay']['timed_people_cells'],0)
        alternate=query(people_detour=dict(path=original['path'],frame_id='map',wait_s=5.,
                    linear_mps=.8,reverse_mps=.3,angular_rps=.8))
        self.assertEqual(alternate['status'],'path_found',alternate.get('people_detour') or alternate['reason'])
        self.assertTrue(alternate['people_detour']['prefer_detour'])
        self.assertGreater(np.max(np.array(alternate['path'])[:,1]),3.3)

    def test_sustained_control_stall_requests_replan_without_mistaking_turns(self):
        from navigation.planning.reference import ReferenceRuntime
        from navigation.planning.motion import load_motion_config
        from tests.navigation_fixtures import FakeWorker
        geometry=VehicleGeometry([[-.2,-.2],[.2,-.2],[.2,.2],[-.2,.2]],np.eye(4),source='synthetic')
        with ReferenceRuntime(load_config(),load_motion_config(),geometry,worker_factory=FakeWorker) as runtime:
            from tests.navigation_fixtures import scene_at
            goal=request('local')
            def observe(stamp,proposal):
                scene=scene_at(stamp)
                runtime.update(goal,scene,None,now=stamp)
                return runtime.note_control(dict(stamp_s=stamp,request=goal,feedback={'status':'valid'},
                    clock_domain='synthetic',scene_binding=scene.record['input_fingerprint'],proposal=proposal))
            turn=dict(status='candidate',velocity=[0.,.2])
            blocked=dict(status='unavailable',reason='no_admissible_velocity',
                         unattempted_candidates=0,rejections={'sweep_occupied':3})
            self.assertEqual(observe(10.,turn)['status'],'clear')
            runtime.need_replan=False
            for stamp in (10.,10.,10.25,10.5,10.75):
                self.assertEqual(observe(stamp,blocked)['status'],'unknown')
            self.assertFalse(runtime.need_replan)
            self.assertEqual(observe(11.,blocked)['status'],'blocked')
            self.assertTrue(runtime.need_replan)
            observe(11.1,turn)
            self.assertIsNone(runtime.control_blocked_since)

    def test_short_crossing_keeps_reference_and_persistent_block_compares_one_alternative(self):
        from navigation.planning.continuity import reference_envelope
        from navigation.planning.motion import load_motion_config
        from navigation.planning.reference import ReferenceRuntime
        from perception.environment.context import fingerprint
        from tests.navigation_fixtures import FakeWorker,scene_at,square_vehicle_geometry
        geometry=square_vehicle_geometry()
        goal=request('mapped',goal=[4.,2.])
        source=asset()
        with ReferenceRuntime(load_config(),load_motion_config(),geometry,worker_factory=FakeWorker) as owner:
            planner=Planner(owner.planning,geometry)
            first=scene_at(10.)
            owner.update(goal,first,None,source,now=10.)
            owner.tick(now=10.,clock_domain='synthetic')
            result=planner.query(goal,scene=first,asset=source,now=10.,clock_domain='synthetic')
            owner.worker.reply(reference_envelope(result,goal,first,source))
            owner.tick(now=10.,clock_domain='synthetic')
            original=owner.current['binding']
            def cycle(stamp,yielding):
                scene=scene_at(stamp)
                owner.update(goal,scene,None,source,now=stamp)
                outcome=owner.note_control(dict(request=goal,stamp_s=stamp,clock_domain='synthetic',
                    scene_binding=scene.record['input_fingerprint'],feedback={'status':'valid'},
                    proposal=dict(status='candidate',velocity=[0.,0.] if yielding else [.1,0.],
                        yielding_to_person=yielding,reference_binding=original)))
                owner.last_sent=-np.inf
                owner.tick(now=stamp,clock_domain='synthetic')
                return outcome
            for stamp,yielding in [(10.1,True),(10.3,False),(10.4,True),(10.7,True),(11.,True),(11.3,True)]:
                cycle(stamp,yielding)
                self.assertIsNone(owner.worker.job)
                self.assertEqual(owner.current['binding'],original)
            outcome=cycle(11.5,True)
            self.assertEqual(outcome['kind'],'waiting_for_person')
            job=owner.worker.job
            self.assertGreaterEqual(job['people_detour']['wait_s'],1.)
            failure=planner.query(goal,scene=job['scene'],asset=source,now=11.5,clock_domain='synthetic')
            failure.update(status='no_path',reason='returned_path_no_curvature_route',path=[])
            del failure['result_binding']
            failure['result_binding']=fingerprint(failure)
            owner.worker.reply(reference_envelope(failure,goal,job['scene'],source))
            status=owner.tick(now=11.5,clock_domain='synthetic')
            self.assertEqual(status['result']['binding'],original)
            self.assertEqual(status['planning_observation']['reason'],'waiting_for_person')

    def test_work_cache_keeps_door_evidence_and_rechecks_each_observation(self):
        from types import SimpleNamespace
        from navigation.planning.costmap import build_costmap
        from perception.environment.scene import assemble_scene
        from perception.environment.layers import load_config as environment_config

        cfg=load_config()
        cfg['algorithm']='dijkstra'
        cfg['pose_search']['enabled']=False
        geometry=VehicleGeometry([[-.2,-.2],[.2,-.2],[.2,.2],[-.2,.2]],np.eye(4),source='synthetic')
        backend=SimpleNamespace(search=lambda *args: (np.empty((0,2),int),0.))
        planner=Planner(cfg,geometry,backend)
        source=asset()
        door=(27,27)
        req=request('mapped')

        def observation(stamp,value,generation=0,*,expired=False):
            local=bundle(generation=generation).geometry
            local.metadata['stamp_s']=stamp
            local.metadata['association'].update(stamp_s=stamp,measurement_stamp_s=stamp-.05)
            local.layers['occupancy'][door]=value
            local.layers['last_observed']=np.full((60,60),stamp)
            if expired:
                local.layers['obstacle_expiry_unknown']=local.layers['occupancy']==-1
            return assemble_scene(local,clock_domain='synthetic',settings=environment_config()['scene'])

        def query(scene,request=req):
            stamp=scene.record['as_of']
            return planner.query(request,scene=scene,asset=source,now=stamp,clock_domain='synthetic')

        for stamp,value,expired,expected,cost_reused in [
            (10.,0,False,0,False), (11.,100,False,100,False), (12.,-1,False,0,False),
            (13.,-1,True,-1,False), (14.,0,False,0,False)
        ]:
            with self.subTest(stamp=stamp):
                scene=observation(stamp,value,expired=expired)
                result=query(scene)
                self.assertFalse(result['reference_work_reused'])
                self.assertEqual(result['costmap_reused'],cost_reused)
                self.assertEqual(result['input_binding']['as_of'],stamp)
                search_grid=planner._reference_work[3]
                self.assertEqual(search_grid.layers['occupancy'][door],expected)
                costs,clearance=build_costmap(search_grid,geometry.inscribed_radius,planner.config,return_clearance=True)
                np.testing.assert_array_equal(planner._costs,costs)
                np.testing.assert_array_equal(planner._clearance,clearance)

                # A caller may annotate its reply. The private grid retains its proof.
                result['reference_overlay']['source_scene']='caller_annotation'
                repeated=query(scene)
                self.assertTrue(repeated['reference_work_reused'])
                self.assertTrue(repeated['costmap_reused'])
                self.assertEqual(repeated['reference_overlay']['source_scene'],scene.record['input_fingerprint'])
                if expected==100:
                    rejected=query(scene,dict(req,goal=[2.75,2.75,0.]))
                    self.assertEqual(rejected['reason'],'goal_footprint_occupied')
                    self.assertNotIn('costmap_comparison',rejected['timing_ms'])

        changed_session=query(observation(15.,0,generation=1))
        self.assertFalse(changed_session['reference_work_reused'])
        self.assertFalse(changed_session['costmap_reused'])
        planner.reset()
        after_seek=query(observation(15.,0,generation=1))
        self.assertFalse(after_seek['reference_work_reused'])
        self.assertFalse(after_seek['costmap_reused'])
        source=asset()
        after_map_reload=query(observation(15.,0,generation=1))
        self.assertFalse(after_map_reload['reference_work_reused'])
        self.assertFalse(after_map_reload['costmap_reused'])
        revised_at_same_time=observation(15.,100,generation=1)
        at_same_time=query(revised_at_same_time)
        self.assertFalse(at_same_time['reference_work_reused'])
        self.assertFalse(at_same_time['costmap_reused'])
        self.assertEqual(planner._reference_work[3].layers['occupancy'][door],100)
        stale=planner.query(req,scene=revised_at_same_time,asset=source,now=16.,clock_domain='synthetic')
        self.assertEqual(stale['reason'],'geometry_future_or_stale')
        self.assertNotIn('reference_work_reused',stale)

        # Measured free removes the conditional cost even when the optimistic
        # reference occupancy remains free on both sides of the update.
        from tests.test_environment_changes import evidence
        source=asset()
        static_cells=np.zeros((60,60),np.int8)
        static_cells[door]=100
        source.snapshot.layers.update(evidence(static_cells).layers)
        source.snapshot.layers['conditional_obstacle']=static_cells==100
        query(observation(16.,-1))
        before_grid=planner._reference_work[3]
        before_costs=planner._costs
        self.assertTrue(before_grid.layers['conditional_obstacle'][door])
        local=observation(17.,0).geometry
        local.layers.update(evidence(local.layers['occupancy'],17.).layers)
        confirmed=assemble_scene(local,clock_domain='synthetic',settings=environment_config()['scene'])
        after=query(confirmed)
        self.assertFalse(after['costmap_reused'])
        after_grid=planner._reference_work[3]
        np.testing.assert_array_equal(before_grid.layers['occupancy'],after_grid.layers['occupancy'])
        self.assertFalse(after_grid.layers['conditional_obstacle'][door])
        self.assertTrue(np.any(before_costs!=planner._costs))

    def test_conditional_cost_disk_matches_distance_threshold(self):
        from scipy.ndimage import distance_transform_edt
        from unittest.mock import patch
        from navigation.planning.costmap import build_costmap

        occupancy=np.zeros((55,63),np.int8)
        occupancy[26,32]=100
        conditional=np.zeros_like(occupancy,bool)
        conditional[10,0]=conditional[8,7]=conditional[27,32]=True
        grid=asset(occupancy).snapshot
        risk=GridSnapshot(grid.metadata,dict(grid.layers,conditional_obstacle=conditional))
        cfg=load_config()
        resolution=grid.metadata['resolution']
        distance=distance_transform_edt(~conditional)*resolution
        for radius in (.2,.25,.45,.67):
            with self.subTest(radius=radius):
                expected,clearance=build_costmap(grid,radius,cfg,return_clearance=True)
                near=(expected<253)&(distance <= radius+cfg['safety_margin_m']+resolution)
                expected[near]=np.maximum(expected[near],cfg['conditional_obstacle_cost'])
                costs,result_clearance=build_costmap(risk,radius,cfg,return_clearance=True)
                np.testing.assert_array_equal(costs,expected)
                np.testing.assert_array_equal(result_clearance,clearance)
                with patch('navigation.planning.costmap.cv2',None):
                    np.testing.assert_array_equal(build_costmap(risk,radius,cfg),expected)

    @unittest.skipUnless(POSE_LIBRARY.is_file(),'Native pose search library not built')
    def test_follow_reference_uses_static_free_beyond_local_observation(self):
        cfg=load_config()
        cfg['algorithm']='hybrid_astar'
        cfg['pose_search']['native_library']='outputs/runtime/build/planning/libsocial_nav_pose_search.so'
        geometry=VehicleGeometry([[-.2,-.2],[.2,-.2],[.2,.2],[-.2,.2]],np.eye(4),source='synthetic')
        cells=np.zeros((60,60),np.int8)
        cells[:,35:]=-1
        scene=bundle(cells)
        source=asset()
        req=request('local',goal=[4.5,2.],completion_policy='continuous')
        planner=Planner(cfg,geometry)
        result=planner.query(req,scene=scene,asset=source,now=10.,clock_domain='synthetic')
        self.assertEqual(result['status'],'path_found',result)
        self.assertEqual(result['frame_id'],'odom')
        self.assertEqual(result['reference_search_frame'],'map')
        np.testing.assert_allclose(result['path'][-1][:2],req['goal'])
        self.assertEqual(result['local_check']['status'],'unknown')
        self.assertFalse(result['current_path_valid'])
        cells[20,45]=100
        result=planner.query(req,scene=bundle(cells),asset=source,now=10.,clock_domain='synthetic')
        self.assertEqual(result['status'],'path_found',result)
        self.assertEqual(result['request'],req)
        self.assertEqual(result['goal'],req['goal'])
        adjusted=result['follow_goal_adjustment']['selected_goal']
        self.assertNotEqual(adjusted,req['goal'])
        np.testing.assert_allclose(result['path'][-1][:2],adjusted)
        self.assertLessEqual(np.linalg.norm(np.asarray(adjusted)-req['goal']),.8)

    @unittest.skipUnless(POSE_LIBRARY.is_file(),'Native pose search library not built')
    def test_continuous_follow_keeps_inflight_and_adopts_exact_origin_goal(self):
        from navigation.planning.continuity import reference_envelope
        from navigation.planning.reference import ReferenceRuntime
        from navigation.planning.motion import load_motion_config
        from tests.navigation_fixtures import FakeWorker,scene_at

        cfg=load_config()
        cfg['pose_search']['native_library']=str(POSE_LIBRARY)
        geometry=VehicleGeometry([[-.2,-.2],[.2,-.2],[.2,.2],[-.2,.2]],np.eye(4),source='synthetic')
        person=('call',('tracker',7,'a'),1)
        initial=request('local',goal=[4.,2.],goal_revision=1,completion_policy='continuous',valid_until_s=10.3)
        latest=dict(initial,goal=[4.4,2.],goal_revision=3,valid_until_s=10.9)
        first,second=scene_at(10.),scene_at(10.4)
        with ReferenceRuntime(cfg,load_motion_config(),geometry,worker_factory=FakeWorker) as owner:
            planner=Planner(owner.planning,geometry)
            owner.update(initial,first,None,now=10.,follow_key=person)
            owner.tick(now=10.,clock_domain='synthetic')
            owner.update(latest,second,None,now=10.4,follow_key=person)
            self.assertEqual(owner.worker.restarts,0)
            self.assertEqual(owner.worker.job['request'],initial)
            path=planner.query(initial,scene=first,now=10.,clock_domain='synthetic')
            self.assertEqual(path['status'],'path_found',path['reason'])
            owner.worker.reply(reference_envelope(path,initial,first,None))
            owner.last_sent=-np.inf
            status=owner.tick(now=10.4,clock_domain='synthetic')
            self.assertEqual(status['request'],dict(initial,valid_until_s=10.9))
            self.assertEqual(status['result']['result']['request'],initial)
            self.assertEqual(status['result']['as_of'],10.)
            self.assertEqual(owner.worker.job['request'],latest)
            status=owner.tick(now=10.4,clock_domain='synthetic')
            self.assertEqual(status['request']['goal_revision'],1)
            path=planner.query(latest,scene=second,now=10.4,clock_domain='synthetic')
            from perception.environment.context import fingerprint
            negative=dict(path,status='no_path',reason='goal_occupied',path=[])
            negative.pop('result_binding')
            negative['result_binding']=fingerprint(negative)
            owner.worker.reply(reference_envelope(negative,latest,second,None))
            status=owner.tick(now=10.4,clock_domain='synthetic')
            self.assertEqual(status['request']['goal_revision'],1)
            owner.next_retry=owner.last_sent=-np.inf
            owner.tick(now=10.4,clock_domain='synthetic')
            owner.worker.reply(reference_envelope(path,latest,second,None))
            status=owner.tick(now=10.4,clock_domain='synthetic')
            self.assertEqual(status['request'],latest)
            self.assertEqual(status['result']['as_of'],10.4)

            turned=dict(latest,goal=[1.9,2.],goal_revision=4)
            owner.update(turned,second,None,now=10.4,follow_key=person)
            self.assertIsNone(owner.tick(now=10.4,clock_domain='synthetic')['result'])
            owner.update(dict(latest,goal_revision=5),second,None,now=10.4,
                         follow_key=('call',('tracker',8,'b'),1))
            self.assertIsNone(owner.reference)
            owner.cancel()
            self.assertIsNone(owner.tick(now=10.4,clock_domain='synthetic')['request'])

    @unittest.skipUnless(POSE_LIBRARY.is_file(),'Native pose search library not built')
    def test_no_path_withdraws_reference_unless_newer_geometry_already_revalidated_it(self):
        from navigation.planning.reference import ReferenceRuntime
        from navigation.planning.motion import load_motion_config
        from navigation.planning.continuity import reference_envelope
        from perception.environment.context import fingerprint
        from tests.navigation_fixtures import FakeWorker
        cfg=load_config();cfg['algorithm']='hybrid_astar'
        cfg['pose_search']['native_library']='outputs/runtime/build/planning/libsocial_nav_pose_search.so'
        geometry=VehicleGeometry([[-.2,-.2],[.2,-.2],[.2,.2],[-.2,.2]],np.eye(4),source='synthetic')
        scene=bundle();req=request('mapped',goal=[4.5,2.]);source=asset()
        result=Planner(cfg,geometry).query(req,scene=scene,asset=source,now=10.,clock_domain='synthetic')
        self.assertEqual(result['status'],'path_found',result)
        from tests.navigation_fixtures import scene_at
        valid=reference_envelope(result,req,scene,source)
        negative=dict(result,status='no_path',reason='returned_path_no_curvature_route',path=[])
        negative.pop('result_binding');negative['result_binding']=fingerprint(negative)
        for newer in (False,True):
            with self.subTest(newer=newer), ReferenceRuntime(
                    cfg,load_motion_config(),geometry,worker_factory=FakeWorker) as runtime:
                runtime.update(req,scene,None,source,now=10.);runtime.tick(now=10.,clock_domain='synthetic')
                runtime.worker.reply(valid);runtime.tick(now=10.,clock_domain='synthetic')
                self.assertIsNotNone(runtime.reference)
                runtime.worker.send(dict(job_id=2,epoch=runtime.epoch,context=runtime.context,
                                         request=req,scene=scene,sent_mono=0.))
                if newer:
                    runtime.update(req,scene_at(10.2),None,source,now=10.2)
                runtime.worker.reply(reference_envelope(negative,req,scene,source))
                status=runtime.tick(now=10.2 if newer else 10.,clock_domain='synthetic')
                if newer:
                    self.assertEqual(runtime.current,valid)
                else:
                    self.assertIsNone(runtime.reference);self.assertIsNone(runtime.current)
                    self.assertEqual(status['reason'],'reference_has_no_path')


if __name__=='__main__':unittest.main()
