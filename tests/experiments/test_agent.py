import copy
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from decision.agent.experiments import batch,plans,offline,report,review
from decision.agent.experiments.data import load,save
from decision.agent.experiments.evidence import crossing,winding,reading_stop
from decision.agent.experiments.fixtures import point,TestNavigation,TestModel,call
from decision.agent.experiments.session import TrialSession,permitted
from decision.agent.experiments.timeline import attribution,motion,duration
from decision.agent.core.store import Store


class Contracts(unittest.TestCase):
    def setUp(self):
        out=tempfile.TemporaryDirectory()
        self.addCleanup(out.cleanup)
        self.root=Path(out.name)/'batch'
        batch.init(self.root,True)
        _,self.public,self.cat=batch.resolve(self.root,'R1-full','mock',source='unit')
        self.store=Store(self.root/'test.sqlite')
        self.addCleanup(self.store.close)
        self.nav=TestNavigation()

    def session(self,profile='full',instruction='先去电梯，等我说继续，再到大厅'):
        return TrialSession(instruction,self.cat,self.nav,self.store,profile=profile,authority={},clock=lambda:self.nav.t)

    def test_mixing_and_schedule(self):
        for backend in ('live','unknown'):
            with self.assertRaises(ValueError):
                batch.resolve(self.root,'R1-full',backend)
        with self.assertRaises(ValueError):
            batch.resolve(self.root,'R1-full','mock','basic')
        for b in (False,True):
            slots,pairs=batch.schedule(b)
            self.assertEqual((len(slots),len(pairs)),(42+b,24))
            self.assertEqual(len({r['full'] for r in pairs}),18+b)

    def test_b5_preplanned_stage_waits_for_continue(self):
        s=self.session('full')
        first=dict(point(),conditions=dict(wait_after='等我说继续'))
        s.record_task([first,point('next')])
        s._complete_stage('g1',{'stamp_s':0},dict(),dict(evidence='test'))
        for self.nav.t in (1.,10.):
            s._update_monitor(False,self.nav.snapshot())
            self.assertEqual(s.state['status'],'waiting_user')
            self.assertNotIn('entered',s.current())
        s.event('continue')
        self.assertEqual(s.state['status'],'ready')
        self.assertEqual(s.current()['requirement']['goal_id'],'next')
        self.assertEqual(s.current()['entered']['stamp_s'],self.nav.snapshot()['stamp_s'])
        self.assertEqual(s.elapsed,0.)

    def test_b5_continue_and_append(self):
        s=self.session('incremental')
        first=dict(point(),conditions=dict(wait_after='等我说继续'))
        s.record_task([first])
        prev=s.context()
        s._complete_stage('g1',{'stamp_s':10},dict(),dict(evidence='test'))
        s._update_monitor(False,self.nav.snapshot())
        self.assertEqual(s.state['status'],'waiting_user')
        self.assertNotEqual(s.mode(),'append')
        with self.assertRaises(ValueError):
            s.record_task([point('next')])
        s.event('continue')
        self.assertEqual(s.mode(),'append')
        self.assertFalse(s.valid_context(prev))
        old=copy.deepcopy(s.task_goals.goals[0])
        with self.assertRaises(ValueError):
            s.record_task([point()])
        s.record_task([point('next')],last_stage=True)
        self.assertEqual(old,s.task_goals.goals[0])
        self.assertFalse(s.valid_context(prev))
        self.assertEqual(s.state['plan_revision'],2)
        with self.assertRaises(ValueError):
            s.record_task([point('other')])

    def test_timed_wait(self):
        goal=dict(goal_id='w',stage='observation',description='等二十秒',wait_s=20)
        s=self.session()
        s.record_task([goal,point()])
        self.nav.t=19.9
        s._update_clock(self.nav.snapshot())
        self.assertFalse(s.timer_sent)
        self.assertEqual(s.call('complete_subtask',goal_id='w',evidence='早',_context=s.context())['status'],'refused')
        self.nav.t=20
        for _ in range(2):
            s._update_clock(self.nav.snapshot())
        self.assertEqual(s.state['status'],'ready')
        self.assertEqual(s.current()['requirement']['goal_id'],'w')
        self.assertEqual(self.store.db.execute("select count(*) from events where kind='timed_review_due'").fetchone()[0],1)
        self.assertEqual(s.call('complete_subtask',goal_id='w',evidence='已等待',_context=s.context())['status'],'completed')
        self.assertEqual(s.current()['requirement']['goal_id'],'g1')

    def test_wait_clock_regression(self):
        s=self.session()
        s.record_task([dict(goal_id='w',stage='observation',description='定时',wait_s=20)])
        for t in (5,3,22):
            self.nav.t=t
            s._update_clock(self.nav.snapshot())
        self.assertIsNone(s.elapsed)
        self.assertFalse(s.timer_sent)

    def test_shared_snapshot_integrity(self):
        proposal=[point(),dict(point('g2'),heading_from=dict(goal_id='g1',offset_rad=math.pi))]
        _,stages,conditions=plans.normalized(self.cat,proposal,[])
        plan=plans.snapshot('source',self.public,proposal,stages,conditions,dict(calls=1,seconds=1),[4,4,0],[])
        remaining=plans.check(plan,self.public,self.cat,[4,4,0])
        self.assertEqual(remaining['calls'],self.public['budget']['calls']-1)
        with self.assertRaises(ValueError):
            plans.check(plan,dict(self.public,start_revision='new'),self.cat,[4,4,0])
        for change in (dict(plan_digest='edited'),dict(map_id='old'),dict(progress=[]),dict(handle={}),
                       dict(budget_used=dict(calls=999,seconds=0)),dict(initial_pose_ref=[4,9,0])):
            with self.assertRaises(ValueError):
                plans.check(dict(plan,**change),self.public,self.cat,[4,4,0])
        s=self.session('model_only')
        s.load_plan(plan)
        self.assertFalse(s.measured_stops)
        self.assertIsNone(s.monitor.settings)
        self.assertIsNone(s.skill.record['handle'])
        self.assertNotIn('completion_evidence',s.prompt()['current_state'])
        with self.assertRaises(ValueError):
            s.load_plan(plan)

    def test_missing_historical_heading(self):
        s=self.session()
        s.record_task([point(),dict(point('g2'),heading_from=dict(goal_id='g1',offset_rad=math.pi))])
        s._complete_stage('g1',{},dict(),dict(evidence='no pose'))
        out=s.call('complete_subtask',goal_id='g2',evidence='尝试',_context=s.context())
        self.assertEqual(out['reason'],'prior_stop_heading_unavailable')

    def test_direct_held_allows_next_move_without_cancel(self):
        from decision.agent.experiments.protocol import Projection,RequestPolicy
        for profile in ('basic','model_only'):
            policy=RequestPolicy(profile,'direct','move_2')
            for status in ('held','running','blocked'):
                projection=Projection()
                projection.allow(dict(navigation=dict(status=status),visual_inputs={}))
                _,names=policy('',(),projection)
                self.assertEqual('cancel_navigation' in names,status!='held')
                self.assertEqual('cancel_navigation' in projection.hidden_tools,status=='held')
                self.assertIn('navigate',names)
                self.assertIn('navigate_route',names)

    def test_direct_query_and_expiry(self):
        s=self.session('basic')
        s.wait_for_event('timer',seconds=2.)
        self.nav.t=1.9
        s._update_monitor(False,self.nav.snapshot())
        self.assertEqual(s.state['status'],'waiting_monitor')
        self.nav.t=2.
        s._update_monitor(False,self.nav.snapshot())
        self.assertEqual(s.state['status'],'ready')
        self.assertIsNone(s.monitor.settings)
        self.assertFalse(s.task_goals.goals)
        self.assertEqual(s.call('finish_task',_context={'stale':True},status='succeeded',evidence='假设')['status'],'unavailable')

    def test_direct_camera_targets_checked_without_registration(self):
        s=self.session('basic')
        s.prepare_current_images()
        point=dict(point_id='elevator',in_horizontal_fov=False)
        args=dict(goal_id=s.action_id(),pose=[5.,4.,0.],orientation_source='autonomous',
                  view_id=s.spatial_view.record['view_id'],point_ids=['elevator'])
        candidate=dict(args,status='available',static_footprint=dict(status='free'),local_footprint=dict(status='free'),
                       camera_view=dict(status='available',points=[point]))
        with patch.object(s,'check_candidate',return_value=candidate):
            self.assertEqual(s.call('navigate',**args)['reason'],'candidate_points_outside_horizontal_fov')
            point['in_horizontal_fov']=True
            self.assertEqual(s.call('navigate',**args)['status'],'accepted')
        self.assertFalse(s.task_goals.goals)

    def test_live_stop_waits_for_camera_source_time(self):
        for profile in ('full','basic'):
            s=self.session(profile)
            with patch.object(self.nav,'scope','live'), patch.object(self.nav,'observation_record',create=True) as frame:
                now=self.nav.snapshot()['stamp_s']
                proof=dict(handle={'goal_revision':1},stop_stamp_s=now-.1)
                s.skill.record.update(status='held',handle=proof['handle'],completed=[proof])
                frame.return_value=dict(stamp_s=now,rgb=dict(status='valid',stamp_s=now-.2))
                self.assertFalse(s.ready_for_request(None))
                frame.return_value['rgb']['stamp_s']=now
                self.assertTrue(s.ready_for_request(None))
                frame.return_value={}
                proof['stop_stamp_s']=now-3.
                self.assertTrue(s.ready_for_request(None))

    def test_missing_input_and_authority(self):
        s=self.session('basic')
        self.assertTrue(permitted(dict(center=[4,4],radius_m=1),dict(pose=[5,4])))
        s.authority=dict(center=[4,4],radius_m=1)
        s.prepare_current_images()
        v=s.spatial_view.record['view_id']
        out=s.call('navigate',goal_id=s.action_id(),pose=[5.2,4],view_id=v)
        self.assertEqual(out['reason'],'outside_user_authority')
        self.assertIsNone(s.skill.record['handle'])
        self.assertFalse(permitted(dict(allowed_areas=[[[0,0],[0,1],[1,0]]]),dict(pose=[2,2])))

    def test_shop_search_can_change_store_after_two_adjustments(self):
        goal=dict(visual_adjustments=[{},{}])
        self.assertEqual(self.session().task_goals.visual_adjustment_state(goal)['remaining'],0)
        shops=dict(shop_names=['甲','乙','丙','丁'])
        session=TrialSession('找一家营业的店',self.cat,self.nav,self.store,profile='full',authority=shops)
        self.assertEqual(session.task_goals.visual_adjustment_state(goal)['remaining'],3)

    def test_shop_choice_survives_stage_change(self):
        s=TrialSession('优先去甲，没营业就去另一家营业的店',self.cat,self.nav,self.store,
                       profile='full',authority=dict(shop_names=['甲','乙']))
        def stage(key,text):
            return dict(goal_id=key,stage='reference',description=text,
                        conditions=dict(visual=[dict(description=text,priority='required')]))
        s.record_task([stage('g1','观察并选择营业店铺'),stage('g2','核对所选店门前的位置')])
        self.assertEqual(s.prompt()['current_state']['prior_shop_evidence'],[])
        evidence='甲卷帘关闭，乙窗口开放、柜台亮灯且有陈列，选乙。'
        s._complete_stage('g1',dict(stamp_s=10),{},dict(evidence=evidence))
        state=s.prompt()['current_state']
        self.assertEqual(state['next_goal_id'],'g2')
        self.assertEqual(state['prior_shop_evidence'],[evidence])

    def test_search_approach_and_stops(self):
        from decision.agent.experiments.protocol import Projection
        for profile in ('basic','full'):
            s=self.session(profile)
            s.authority=dict(shop_names=['饺子店'],shop_polygons=[[[6,3],[8,3],[8,5],[6,5]]])
            s.prepare_current_images()
            policy=s.prompt()['request_policy']
            projection=Projection()
            projection.allow(dict(navigation=dict(status='idle'),visual_inputs={}))
            system,_=policy('',(),projection)
            self.assertIn('饺子店',system)
            self.assertIsNone(s._area_refusal(dict(pose=[6-batch.SHOP_VIEW_M,4])))
            for x in (6-batch.SHOP_VIEW_M-0.1,6,7):
                self.assertEqual(s._area_refusal(dict(pose=[x,4]))['reason'],'outside_user_authority')
            approach=dict(pose=[5.,4.],route=dict(waypoints=[[5-batch.SHOP_VIEW_M,4.],[5.,4.]]))
            self.assertIsNone(s._area_refusal(approach))
            approach['route']['waypoints'].insert(1,[7.,4.])
            self.assertEqual(s._area_refusal(approach)['waypoint_index'],1)

    def test_platform_passage_resumes_both_profiles(self):
        from unittest.mock import Mock
        from tests.fixtures.agent import ScriptedFeedback,stitched_catalog
        from decision.agent.tools.places import Catalog
        from decision.agent.experiments.protocol import Projection
        from navigation.planning.footprint import VehicleGeometry
        import numpy as np
        value=stitched_catalog(self.cat).value
        value['places'].append(dict(self.cat.places['mission_start'],pose=None,status='manual_annotation'))
        value['regions'].append(dict(region_id='platform',name='室外高台',polygon=[[2,18],[36,18],[36,26],[2,26]]))
        cat=Catalog(value)
        end=dict(goal_id='end',stage='point',target=dict(id='p-02-3'),description='去用餐地点')
        for profile in ('basic','full'):
            nav=ScriptedFeedback()
            nav.scope='live'
            nav.release_passage_execution=Mock()
            nav.clear_passage_target=Mock()
            nav.geometry=VehicleGeometry([[-.5,-.3],[.5,-.3],[.5,.3],[-.5,.3]],np.eye(4),source='test',assumed=False)
            nav.state.update(localization_status='valid',origin_frame_id='map',origin_pose=[13.,23.,0.],
                map_binding=dict(valid=True,map_id='floor1',map_frame='map',map_revision=0,
                                 association_session='roll',association_generation=1),
                goal_idle=True,chassis_state='armed',chassis_status_fresh=True,chassis_arm_revision=4,
                stop_measurement_stamp_s=10.,idle_stop_observation=True)
            s=TrialSession('想找地方吃饭',cat,nav,self.store,profile=profile,authority={})
            self.assertTrue(s.ridge_pending)
            self.assertIsNotNone(s._area_refusal(dict(pose=[-13.74,64.21])))
            if profile=='basic':
                p=Projection()
                system,_=s.prompt()['request_policy']('',(),p)
                self.assertNotIn('request_passage',system)
                self.assertIn('request_passage',[t['function']['name'] for t in p.tools([])])
                self.assertNotIn('guidance',s._area_refusal(dict(pose=[-13.74,64.21])))
                self.assertEqual(s.call('request_passage',_context=s.context())['status'],'refused')
                handle=dict(call_id='approach')
                nav.state.update(handle=handle,stop_observation=True)
                s.skill.record.update(status='held',handle=handle)
                self.assertEqual(s.call('request_passage',_context=s.context())['status'],'refused')
                self.assertFalse(s.task_goals.goals)
                nav.state.update(origin_pose=[8.,48.6,0.])
                self.assertEqual(s.call('request_passage',_context=s.context())['status'],'accepted')
                self.assertTrue(s.direct)
                nav.state.update(handle=None)
            else:
                with self.assertRaisesRegex(ValueError,'assisted_passage'):
                    s.record_task([end])
                s.record_task([dict(goal_id='cross',stage='assisted_passage',target=dict(id='a-06'),
                                    description='手动通过凸起'),end])
                self.assertTrue(s.current()['assisted_passage_for'])
                nav.state.update(origin_pose=[8.,48.6,0.])
                s._complete_stage(s.current()['requirement']['goal_id'],{},{},{})
            s.tick()
            nav.state.update(chassis_state='disarmed',idle_stop_observation=False,stop_measurement_stamp_s=10.1)
            s.tick()
            nav.state.update(origin_pose=[5.8,53.4,0.],stop_measurement_stamp_s=10.2)
            s.tick()
            self.assertEqual(s.state['status'],'waiting_passage')
            nav.state.update(chassis_state='armed',chassis_arm_revision=5,idle_stop_observation=True,stop_measurement_stamp_s=10.35)
            s.tick()
            self.assertEqual(s.state['status'],'ready')
            self.assertFalse(s.ridge_pending)
            self.assertIsNone(s._area_refusal(dict(pose=[-13.74,64.21])))
            if profile=='basic':
                self.assertEqual(s.mode(),'direct')
                self.assertIsNone(s._final_passage_proof())
                self.assertEqual(s.call('request_passage',_context=s.context())['status'],'refused')
            else:
                self.assertEqual(s.current()['requirement']['goal_id'],'end')

    def test_north_door_marker_must_precede_departure(self):
        from decision.agent.experiments.evidence import evaluate
        run=dict(task='FG1',public=dict(tolerances=batch.LIMITS,test=False,start=[1,1,0]))
        areas=[dict(name='一楼大厅',region_id='hall',polygon=[[0,0],[10,0],[10,2],[0,2]])]
        site=dict(field=dict(resume_limit_s=None,central_area=None),annotations=dict(points=[],regions=areas))
        rows=[dict(origin_pose=[1 if i<6 else 5,1,0],t_run_s=i/4,origin_stamp_s=i/4,
                   stamp_s=i/4,localization_status='valid') for i in range(9)]
        trace=dict(stream=[],complete=True,rows=rows,spans=[
            dict(kind='stop',start_s=0,end_s=1),dict(kind='moving',start_s=1,end_s=1.5),
            dict(kind='stop',start_s=1.5,end_s=2)])
        self.assertIsNone(evaluate(run,site,trace)['geometry_ok'])
        trace['stream']=[dict(kind='field_marker',text='door_open',t_run_s=.5)]
        self.assertIsNone(evaluate(run,site,trace)['geometry_ok'])
        site['field']['central_area']=[[4,0],[6,0],[6,2],[4,2]]
        self.assertTrue(evaluate(run,site,trace)['geometry_ok'])
        rows[6]['origin_pose']=[8,1,0]
        self.assertFalse(evaluate(run,site,trace)['geometry_ok'])
        rows[6]['origin_pose']=[5,1,0]
        site['field']['resume_limit_s']=.25
        self.assertFalse(evaluate(run,site,trace)['geometry_ok'])
        trace['stream'][0]['t_run_s']=1.25
        self.assertFalse(evaluate(run,site,trace)['geometry_ok'])

    def test_shop_stop_requires_exterior_proximity(self):
        from decision.agent.experiments.evidence import evaluate
        run=dict(task='R10',public=dict(tolerances=batch.LIMITS,test=False,start=[0,0,0]))
        shop=dict(name='饺子店',region_id='s',polygon=[[6,3],[8,3],[8,5],[6,5]])
        site=dict(field=dict(shop_areas=['s']),annotations=dict(points=[],regions=[shop]))
        for x,expected in [(2,False),(3,True),(5,True),(7,False)]:
            row=dict(origin_pose=[x,4,0],t_run_s=1.,origin_stamp_s=1.,stamp_s=1.,localization_status='valid')
            trace=dict(stream=[],complete=True,rows=[row],spans=[dict(kind='stop',start_s=1.,end_s=2.)])
            self.assertEqual(evaluate(run,site,trace)['geometry_ok'],expected)

    def test_plan_validation_is_independent(self):
        good=[point()]
        diagnostic=offline.diagnose(self.cat,self.public,good)
        self.assertTrue(diagnostic['accepted'])
        self.assertFalse(offline.diagnose(self.cat,self.public,[point('g','unknown')])['accepted'])
        self.assertFalse(offline.diagnose(self.cat,self.public,[dict(point(),wait_s=5)])['accepted'])
        self.assertFalse(offline.diagnose(self.cat,self.public,None)['accepted'])
        self.assertEqual(good,[point()])
        nonroute=dict(goal_id='seq',stage='sequence',description='经过',target=dict(checkpoints=['elevator','lobby_entrance']))
        self.assertEqual(len(plans.normalized(self.cat,[nonroute],[])[1]),1)

    def test_bad_first_response(self):
        s=self.session()
        malformed=dict(role='assistant',content=None,tool_calls=[dict(id='bad',type='function',
                       function=dict(name='record_task',arguments='{'))])
        payload=s.prompt()
        reply=TestModel(self.store,lambda _:malformed,'registration').decide(payload,
                       observation=s.observation,spatial_view=s.spatial_view)
        self.assertIsNotNone(reply.argument_error)
        self.assertEqual(offline.raw_reply(self.store),malformed)
        self.assertFalse(s.task_goals.goals)

    def test_four_cell_counts(self):
        initial=[False,False,True,True]
        for target,expected in [(initial,(.5,0.,0)),([True,False,False,True],(.5,.5,1)),([True]*4,(1.,1.,0))]:
            stats=report.transitions(list(zip(initial,target)))
            self.assertEqual((stats['valid_rate'],stats['correction_rate'],stats['damaged']),expected)
        self.assertIsNone(report.transitions([(True,True)])['correction_rate'])

    def test_motion_causation(self):
        parts=attribution([(20,28)],[(20,24),(23,26)],[(20,28)],[(20,23),(26,28)])
        self.assertEqual(parts,[[23,26]])
        self.assertEqual(duration(parts),3)
        rows=[dict(t_run_s=k/10,stamp_s=k/10,velocity=[0,.2],stop_measurement_stamp_s=k/10,localization_status='valid')
              for k in range(10)]
        self.assertEqual(motion(rows,batch.LIMITS)[0]['kind'],'moving')
        rows[4]['velocity']=None
        self.assertIn('unknown',[s['kind'] for s in motion(rows,batch.LIMITS)])

    def test_passage_and_winding(self):
        self.assertTrue(crossing([0,0],[2,0],[[1,-1],[1,1]]))
        self.assertFalse(crossing([0,2],[2,2],[[1,-1],[1,1]]))
        arc=[[1,0],[0,1],[-1,0],[0,-1],[1,0]]
        self.assertAlmostEqual(winding(arc,[0,0],[.9,1.1]),1)
        self.assertLess(winding(arc[:3]+arc[1::-1],[0,0],[.9,1.1]),1)

    def test_basic_route_does_not_register_stages(self):
        s=self.session('basic')
        s.prepare_current_images()
        out=s.call('navigate_route',goal_id=s.action_id(),orientation_source='autonomous',
                   view_id=s.spatial_view.record['view_id'],waypoints=[[4.6,4.],[5.,4.]],
                   final_yaw=0.,_context=s.context())
        self.assertEqual(out['status'],'accepted')
        self.assertEqual(out['handle']['goal_id'],'move_1')
        self.assertFalse(s.task_goals.goals)
        self.assertIsNone(s.monitor.settings)

    def test_clock_gap_cannot_finish(self):
        s=self.session()
        s.max_gap=.5
        s.record_task([dict(goal_id='clock',stage='observation',description='等待',wait_s=20)])
        self.nav.t=21
        s._update_clock(self.nav.snapshot())
        self.assertIsNone(s.elapsed)
        self.assertFalse(s.timer_sent)

    def test_recording_failure_does_not_accept_a_stale_external_status(self):
        from decision.agent.experiments.capture import Capture
        from types import SimpleNamespace
        ext=self.root/'status.json'
        save(ext,dict(status='recording',bag=str(self.root/'old.bag'),capture_report='gone'))
        session=SimpleNamespace(navigation=SimpleNamespace(scope='live'))
        recorder=Capture(self.root,session,lambda _:None,ext)
        with self.assertRaises(ValueError):
            recorder.start()

    def test_single_trial_defaults(self):
        root=self.root/'field'
        batch.init(root)
        cfg,_,_=batch.batch(root)
        self.assertEqual(cfg['limits'],batch.LIMITS)
        self.assertIsNone(cfg['scenarios']['R1']['start'])
        self.assertEqual({k for k in cfg['scenarios'] if batch.missing(cfg,k)}, {'R4','R10'})
        self.assertEqual(cfg['scenarios']['R9']['field']['endpoint'],'停靠点2')
        self.assertEqual(cfg['scenarios']['R8']['catalog'],cfg['scenarios']['R6']['catalog'])
        self.assertEqual(cfg['scenarios']['FG1']['catalog'],cfg['scenarios']['R6']['catalog'])
        self.assertNotIn('approved_by',cfg['scenarios']['R1'])

    def test_departure_observation_is_not_replaced(self):
        from types import SimpleNamespace
        from decision.agent.experiments.runner import remember_start
        from decision.agent.tools.observations import ObservationSet
        from perception.environment.context import fingerprint
        root=self.root/'live'
        batch.init(root)
        cat=SimpleNamespace(value=dict(localization_map_id='fixture',frame_id='map'))
        obs=self.nav.observe()
        binding=dict(valid=True,map_id='fixture',map_frame='map')
        pose=[1.,2.,0.]
        obs.record.update(map_binding=binding,map_base_pose=pose)
        obs.record.pop('input_fingerprint')
        obs.record['input_fingerprint']=fingerprint(obs.record)
        state=dict(map_binding=binding,origin_pose=pose,origin_frame_id='map',stamp_s=10.,
                   origin_stamp_s=10.,stop_measurement_stamp_s=10.,chassis_state='armed',
                   chassis_status_fresh=True,goal_idle=True,stopped=True,localization_status='valid')
        nav=SimpleNamespace(tick=lambda:state,observe=lambda:obs)
        self.assertEqual(remember_start(root,'R1',nav,cat),pose)
        self.assertEqual(remember_start(root,'R1',None,cat),pose)
        scene=load(root/'batch.json')['scenarios']['R1']
        db=ObservationSet(scene['observation_db'])
        try:
            self.assertEqual(db.read(scene['observation_seq']).image,obs.image)
        finally:
            db.close()

        state.update(chassis_state='disarmed',stopped=False)
        with self.assertRaises(ValueError):
            remember_start(root,'R1',nav,cat,reset=True)
        self.assertEqual(load(root/'batch.json')['scenarios']['R1'],scene)
        state.update(stopped=True,origin_pose=[3.,4.,1.])
        obs.record.update(map_base_pose=state['origin_pose'])
        obs.record.pop('input_fingerprint')
        obs.record['input_fingerprint']=fingerprint(obs.record)
        remember_start(root,'R1',nav,cat,reset=True)
        cfg,_,pairs=batch.batch(root)
        key=next(p['task'] for p in pairs if p['pair_id']=='B1')
        updated=cfg['scenarios'][key]
        self.assertEqual(updated['start'],state['origin_pose'])
        self.assertNotEqual(updated['observation_db'],scene['observation_db'])
        self.assertEqual(updated['previous_starts'][0]['observation_db'],scene['observation_db'])
        self.assertIsNone(cfg['scenarios']['R2']['start'])

    def test_reset_excludes_old_selection_even_at_same_pose(self):
        from decision.agent.experiments.runner import histories,trial
        def collect():
            trial(self.root,'R1-full',backend='mock',report=lambda _:None)
        collect()
        first=next(iter(histories(self.root)))
        save(self.root/'review/inclusion.json',{'R1-full':first})
        cfg,_,_=batch.batch(self.root)
        cfg['scenarios']['R1']['start_revision']='new'
        save(self.root/'batch.json',cfg,replace=True)
        self.assertEqual(report.summarize(self.root)['included'],0)
        collect()
        summary=report.summarize(self.root)
        self.assertEqual((summary['attempts'],summary['included']),(2,1))

    def test_return_to_start(self):
        from decision.agent.experiments.departure import return_to_start
        from types import SimpleNamespace
        from unittest.mock import Mock
        cat=SimpleNamespace(value=dict(localization_map_id='floor',frame_id='map'))
        target=[2.,3.,1.]
        idle=dict(map_binding=dict(valid=True,map_id='floor'),origin_frame_id='map',origin_pose=[0,0,0],
                  stamp_s=2.,origin_stamp_s=2.,stop_measurement_stamp_s=2.,chassis_state='armed',
                  chassis_status_fresh=True,chassis_arm_revision=4,goal_idle=True,stopped=True,localization_status='valid')
        for mode in ('arrival','cancel','takeover','wrong_pose'):
            nav=Mock(handle=None,cancel_requested=False)
            nav.check_route.return_value={'proposal_allowed':True}
            def submit(place,handle):
                self.assertEqual(place['pose'],target)
                nav.handle=handle
                return dict(handle=handle,accepted=True)
            nav.start.side_effect=submit
            final=dict(idle,origin_pose=target if mode!='wrong_pose' else [0,0,0],stop_observation=True)
            nav.snapshot.return_value=final
            nav.tick.side_effect=lambda: (idle if not nav.handle else final if nav.cancel.called else
                dict(idle,goal_idle=False,handle=nav.handle,origin_pose=target,arrival_observation=True,
                     chassis_state='disarmed' if mode=='takeover' else 'armed'))
            def run():
                return return_to_start(nav,cat,target,batch.LIMITS,lambda:mode=='cancel' and nav.start.called,1)
            if mode=='wrong_pose':
                with self.assertRaises(ValueError):run()
            else:
                self.assertEqual('已回到' in run(),mode=='arrival')
            nav.cancel.assert_called_once_with(nav.handle)

    def test_site_geometry(self):
        batch.validate_field('R1',dict(door_lines={'门1':[[0,0],[1,0]],'门6':[[0,1],[1,1]]}),{}, {})
        batch.validate_field('R2',dict(circle_center=[1,2],outer_band_m=[1,2]),{}, {})
        for task,invalid in [('R2',dict(circle_center=[1,2],outer_band_m=[2,1])),
                             ('R1',dict(door_lines={'门1':[[0,0],[1,0]],'门2':[[0,1],[1,1]]})),
                             ('R9',dict(endpoint='no',lane_lines={})),
                             ('R11',dict(door_lines={'门1':[[0,0],[1,0]]})),
                             ('R7',dict(inside_north_gate=[[0,0],[1,1],[2,2]])),
                             ('FG1',dict(resume_limit_s=-1))]:
            with self.assertRaises(ValueError):
                batch.validate_field(task,invalid,{}, {})

    def test_b6_nearby_stop_and_heading(self):
        from decision.agent.experiments.evidence import evaluate
        run=dict(task='B6',public=dict(tolerances=batch.LIMITS,test=False,start=[10,0,0]))
        site=dict(field={},annotations=dict(points=[dict(name='停靠点1',pose=[6,0,1])],
                  regions=[dict(name='电梯等候区',region_id='a',polygon=[[0,0],[1,0],[1,1],[0,1]])]))
        def score(x,yaw):
            rows=[dict(origin_pose=p,t_run_s=i*.4,origin_stamp_s=i*.4,stamp_s=i*.4,localization_status='valid')
                  for i,p in enumerate([[x,.5,0],[6,0,yaw],[10,0,0]])]
            spans=[dict(kind='stop',start_s=r['t_run_s'],end_s=r['t_run_s']+.2) for r in rows]
            return evaluate(run,site,dict(stream=[],complete=True,rows=rows,spans=spans))['geometry_ok']
        self.assertTrue(score(2,1))
        self.assertFalse(score(2,0))
        self.assertIsNone(score(5,1))

    def test_r6_back_to_elevators(self):
        from decision.agent.experiments.evidence import evaluate
        run=dict(task='R6',public=dict(tolerances=batch.LIMITS,test=False,start=[0,0,0]))
        doors=[dict(name=f'电梯口{i}',pose=[0,y]) for i,y in enumerate([-3,-1,1,3],1)]
        site=dict(field=dict(central_area=[[3,-1],[5,-1],[5,1],[3,1]]),
                  annotations=dict(points=doors,regions=[]))
        def score(x,yaw):
            row=dict(origin_pose=[x,0,yaw],t_run_s=1.,origin_stamp_s=1.,stamp_s=1.,localization_status='valid')
            trace=dict(stream=[],complete=True,rows=[row],spans=[dict(kind='stop',start_s=1.,end_s=2.)])
            return evaluate(run,site,trace)['geometry_ok']
        self.assertTrue(score(4,-.2))
        self.assertFalse(score(4,math.pi))
        self.assertFalse(score(6,0))
        doors.pop()
        self.assertIsNone(score(4,0))

    def test_exhibit_passage_needs_length_and_return(self):
        from decision.agent.experiments.evidence import evaluate
        run=dict(task='R4',public=dict(tolerances=batch.LIMITS,test=False,start=[0,0,0]))
        region=dict(name='展板区',region_id='a',polygon=[[2,0],[3,0],[3,10],[2,10]])
        site=dict(field=dict(exhibits=['a']),annotations=dict(points=[],regions=[region]))
        def score(ys,x=0,gap=False,intact=True):
            rows=[dict(origin_pose=[x,y,0],t_run_s=i*.1,origin_stamp_s=i*.1,stamp_s=i*.1,
                       localization_status='valid') for i,y in enumerate(ys)]
            trace=dict(stream=[],complete=not gap,stream_intact=intact,end=rows[-1]['t_run_s'],rows=rows,
                       spans=[dict(kind='stop',start_s=rows[-1]['t_run_s'],end_s=len(rows)*.1)])
            return evaluate(run,site,trace)
        path=[i/4 for i in range(41)]
        self.assertTrue(score(path+path[::-1])['geometry_ok'])
        self.assertFalse(score(path)['geometry_ok'])
        self.assertEqual(score(path,-1.)['coverage_fraction']['a'],1.)
        self.assertEqual(score(path,-1.1)['coverage_fraction']['a'],0.)
        self.assertTrue(score(path+path[::-1],gap=True)['geometry_ok'])
        self.assertIsNone(score(path+path[::-1],gap=True,intact=False)['geometry_ok'])
        self.assertIsNone(score([0,1,10,9,0],gap=True)['geometry_ok'])
        self.assertFalse(score([0,1,0,1,10,9,10,0])['geometry_ok'])

    def test_door_route_and_inspection(self):
        from decision.agent.experiments.evidence import evaluate
        run=dict(task='R1',public=dict(tolerances=batch.LIMITS,test=False,start=[0,0,0]))
        points=[dict(name=f'门{i}',pose=[i,0]) for i in range(1,8)]
        points.append(dict(name='洗手间门口',pose=[3,1]))
        lines={'门1':[[.5,-1],[.5,1]],'门6':[[1.5,-1],[1.5,1]]}
        field=dict(door_lines=lines,outside_restroom=[[2,-.5],[4,-.5],[4,.5],[2,.5]])
        site=dict(field=field,annotations=dict(points=points,regions=[]))
        trace=dict(stream=[],complete=True,spans=[dict(kind='moving',start_s=0,end_s=.6),
                  dict(kind='stop',start_s=.6,end_s=1)],rows=[
                  dict(origin_pose=[i,0,0],t_run_s=i*.2,origin_stamp_s=i*.2,stamp_s=i*.2,
                       localization_status='valid') for i in range(4)])
        self.assertTrue(evaluate(run,site,trace)['geometry_ok'])
        trace['rows'][-1]['origin_pose'][1]=1
        self.assertFalse(evaluate(run,site,trace)['geometry_ok'])
        trace['rows'][-1]['origin_pose'][1]=0
        lines['门1'],lines['门6']=lines['门6'],lines['门1']
        self.assertFalse(evaluate(run,site,trace)['geometry_ok'])
        run['task']='R3'
        site['field']={}
        self.assertEqual(evaluate(run,site,trace)['nearest_stop_m']['门7'],4)
        points.pop(6)
        self.assertIsNone(evaluate(run,site,trace)['geometry_ok'])

    def test_walk_between_door_crossings(self):
        from decision.agent.experiments.evidence import evaluate
        run=dict(task='R11',public=dict(tolerances=batch.LIMITS,test=False,start=[0,-3,0]))
        field=dict(door_lines={'门1':[[-2,-2],[-.5,-2]],'门2':[[.5,-2],[2,-2]]},
                   circle_center=[0,0],outer_band_m=[.8,1.2])
        area=dict(name='中转等候区',region_id='wait',polygon=[[-2,-4],[2,-4],[2,-2.5],[-2,-2.5]])
        site=dict(field=field,annotations=dict(points=[],regions=[area]))
        def score(out,back,turns=1,end=-3):
            path=[(out,-3),(out,-2),(out,-1.5)]
            path.extend((math.cos(i*math.pi/16),math.sin(i*math.pi/16)) for i in range(int(turns*32)+1))
            path.extend([(back,-1.5),(back,-2),(back,-2.4),(back,end)])
            rows=[dict(origin_pose=[x,y,0],t_run_s=i*.1,origin_stamp_s=i*.1,stamp_s=i*.1,
                       localization_status='valid') for i,(x,y) in enumerate(path)]
            return evaluate(run,site,dict(stream=[],complete=True,rows=rows,
                            spans=[dict(kind='stop',start_s=rows[-1]['t_run_s'],end_s=len(rows)*.1)]))
        for doors in [(1,-1),(-1,-1),(1,1)]:
            self.assertTrue(score(*doors)['geometry_ok'])
        self.assertFalse(score(-1,1)['geometry_ok'])
        self.assertFalse(score(-1,-1,.5)['geometry_ok'])
        self.assertFalse(score(-1,-1,2)['geometry_ok'])
        self.assertFalse(score(-1,-1,end=-2.4)['geometry_ok'])
        del field['circle_center']
        self.assertIsNone(score(-1,-1)['geometry_ok'])

    def test_review_evidence_version(self):
        folder=self.root/'offline/plans/C-R1-V0'
        raw=dict(technical_missing=False,proposal=[point()])
        save(folder/'direct.json',raw)
        item=next(review.templates(self.root))
        item.update(verdict='fail',evidence_ref='direct.json',reason='test',reviewer='tester',
                    reviewed_at='2026-12-29T00:00:00+08:00')
        save(self.root/'review.json',[item])
        review.accept(self.root,self.root/'review.json')
        self.assertTrue(review.checked_reviews(self.root))
        save(folder/'direct.json',dict(raw,proposal=None),replace=True)
        with self.assertRaises(ValueError):
            review.checked_reviews(self.root)

    def test_first_dedicated_plan_only(self):
        spec=batch.resolve(self.root,'FG2-full','mock',source='tests')
        offline.plan_only(self.root,*spec,'mock',None)
        with self.assertRaises(ValueError):
            offline.plan_only(self.root,*spec,'mock',None)

    def test_reading_choice(self):
        from decision.agent.experiments.protocol import Projection
        p=Projection()
        p.comparing=True
        action=call('complete_subtask',goal_id='compare',evidence='照明均匀',selected_stop='first')
        self.assertEqual(p.validate_action(action)['arguments']['selected_stop'],'first')
        events=[dict(kind='stage_advanced',value=dict(reading_phase=k,handle=k,
                reading_view=dict(keyframe_id=k,pose=pose)))
                for k,pose in [('first',[1,0,3.13]),('second',[5,0,1.])]]
        decision=dict(reading_phase='compare',selected_stop='first')
        events.append(dict(kind='stage_advanced',value=decision))
        def check(final):
            return reading_stop(events,final,lambda pose,name:True,batch.LIMITS,{})
        self.assertTrue(check([1,0,-3.13]))
        self.assertFalse(check([5,0,1.]))
        decision['selected_stop']='second'
        self.assertTrue(check([5,0,1.]))
        self.assertFalse(check([5,0,1.4]))
