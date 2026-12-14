"""Reference-only evidence projection, with independent polygon overlap checks."""

import unittest

import numpy as np

from navigation.planning.continuity import reference_envelope
from navigation.planning.inputs import load_config
from navigation.planning.motion import load_motion_config
from navigation.planning.overlay import reference_overlay
from navigation.planning.planner import Planner
from navigation.planning.reference import ReferenceRuntime
from perception.environment.layers import GridSnapshot

from tests.fixtures import POSE_SEARCH_LIBRARY
from tests.fixtures.navigation import FakeWorker, asset, bundle, request, scene_at, square_vehicle_geometry
from tests.fixtures.scenes import person


class ReferenceOverlayTests(unittest.TestCase):
    def setUp(self):
        self.scene=bundle();self.local=self.scene.geometry
        cells=np.zeros((60,60),np.int8);cells[20,20]=-1;cells[30,30]=100
        self.prior=asset(cells).snapshot

    def apply(self,local=None):
        return reference_overlay(self.prior,local or self.local,self.local.layers['occupancy'],
            np.eye(3),self.scene)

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

    def test_current_endpoint_overlay_vetoes_free_raw_background(self):
        cells=self.local.layers['occupancy'].copy();cells[20,20]=100
        result,_=self.apply(GridSnapshot(self.local.metadata,dict(occupancy=cells)))
        self.assertEqual(result.layers['occupancy'][20,20],100)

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

    @unittest.skipUnless(POSE_SEARCH_LIBRARY.is_file(),'Native pose search library not built')
    def test_mapped_old_path_is_replanned_around_new_obstacle(self):
        from navigation.planning.footprint import swept_check
        cfg=load_config();cfg['algorithm']='hybrid_astar'
        cfg['pose_search']['native_library']=str(POSE_SEARCH_LIBRARY)
        geometry=square_vehicle_geometry()
        planner=Planner(cfg,geometry);source=asset();req=request('mapped',goal=[4.5,2.])
        first=planner.query(req,scene=bundle(),asset=source,now=10.,clock_domain='synthetic')
        self.assertEqual(first['status'],'path_found',first)
        cells=np.zeros((60,60),np.int8);cells[17:23,30]=100
        second=planner.query(req,scene=bundle(cells),asset=source,now=10.,clock_domain='synthetic')
        self.assertEqual(second['status'],'path_found',second)
        self.assertNotIn('reference_continuity',second)
        self.assertGreater(second['reference_overlay']['current_occupied_added'],0)
        self.assertEqual(swept_check(bundle(cells).geometry,geometry,second['path'],cfg['safety_margin_m'],cfg['max_path_samples'],prefix=False)['status'],'free')

    @unittest.skipUnless(POSE_SEARCH_LIBRARY.is_file(),'Native pose search library not built')
    def test_new_full_barrier_does_not_reuse_old_route(self):
        cfg=load_config();cfg['algorithm']='hybrid_astar'
        cfg['pose_search']['native_library']=str(POSE_SEARCH_LIBRARY)
        geometry=square_vehicle_geometry()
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

    def test_sustained_control_stall_requests_replan_without_mistaking_turns(self):
        geometry=square_vehicle_geometry()
        with ReferenceRuntime(load_config(),load_motion_config(),geometry,worker_factory=FakeWorker) as runtime:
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
        from perception.environment.context import fingerprint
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

    @unittest.skipUnless(POSE_SEARCH_LIBRARY.is_file(),'Native pose search library not built')
    def test_follow_reference_uses_static_free_beyond_local_observation(self):
        cfg=load_config()
        cfg['algorithm']='hybrid_astar'
        cfg['pose_search']['native_library']=str(POSE_SEARCH_LIBRARY)
        geometry=square_vehicle_geometry()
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

    @unittest.skipUnless(POSE_SEARCH_LIBRARY.is_file(),'Native pose search library not built')
    def test_continuous_follow_keeps_inflight_and_adopts_exact_origin_goal(self):
        cfg=load_config()
        cfg['pose_search']['native_library']=str(POSE_SEARCH_LIBRARY)
        geometry=square_vehicle_geometry()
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

    @unittest.skipUnless(POSE_SEARCH_LIBRARY.is_file(),'Native pose search library not built')
    def test_no_path_withdraws_reference_unless_newer_geometry_already_revalidated_it(self):
        from perception.environment.context import fingerprint
        cfg=load_config();cfg['algorithm']='hybrid_astar'
        cfg['pose_search']['native_library']=str(POSE_SEARCH_LIBRARY)
        geometry=square_vehicle_geometry()
        scene=bundle();req=request('mapped',goal=[4.5,2.]);source=asset()
        result=Planner(cfg,geometry).query(req,scene=scene,asset=source,now=10.,clock_domain='synthetic')
        self.assertEqual(result['status'],'path_found',result)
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
