import copy
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from decision.agent.experiments import batch,plans,offline,report,review
from decision.agent.experiments.data import load,save,digest
from decision.agent.experiments.evidence import dual_frame,crossing,winding,opposite
from decision.agent.experiments.fixtures import point,TestNavigation,TestModel,call
from decision.agent.experiments.session import TrialSession,permitted
from decision.agent.experiments.timeline import attribution,motion,duration
from decision.agent.core.store import Store
from decision.agent.tools.framework import Reply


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

    def test_b5_continue_and_append(self):
        s=self.session('incremental')
        first=dict(point(),conditions=dict(wait_after='等我说继续'))
        s.record_task([first])
        prev=s.context()
        s._complete_stage('g1',{'stamp_s':10},dict(),dict(evidence='test'))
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

    def test_picture_and_passage(self):
        frames=[dict(time=1,doors=[1,2]),dict(time=3,doors=[1]),dict(time=4,doors=[2])]
        self.assertFalse(dual_frame(frames,2,4))
        self.assertTrue(dual_frame(frames,1,4))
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
        self.assertEqual({k for k in cfg['scenarios'] if batch.missing(cfg,k)}, {'R4','R9','R10'})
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

    def test_distinct_stops(self):
        proof=[dict(time=i,goal_id=str(i),handle=str(i),yaw=a) for i,a in enumerate([3.13,1.,-.01],1)]
        self.assertTrue(opposite(proof,-3.14,.05))
        self.assertFalse(opposite(proof[:2],3.13,.05))
        for change in (dict(yaw=3.13),dict(yaw=None),dict(time=1),dict(handle='1'),dict(goal_id='1')):
            self.assertFalse(opposite(proof[:2]+[dict(proof[2],**change)],3.13,.05))
