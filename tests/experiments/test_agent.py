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
        _,self.public,self.cat=batch.resolve(self.root,'R1-full','test','mock',source='unit')
        self.store=Store(self.root/'test.sqlite')
        self.addCleanup(self.store.close)
        self.nav=TestNavigation()

    def session(self,profile='full',instruction='先去电梯，等我说继续，再到大厅'):
        return TrialSession(instruction,self.cat,self.nav,self.store,profile=profile,authority={},clock=lambda:self.nav.t)

    def test_mixing_and_schedule(self):
        for purpose,backend in [('formal','mock'),('test','live'),('test','unknown')]:
            with self.assertRaises(ValueError):
                batch.resolve(self.root,'R1-full',purpose,backend)
        with self.assertRaises(ValueError):
            batch.resolve(self.root,'R1-full','test','mock','basic')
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

    def test_site_geometry(self):
        batch.validate_field('R2',dict(circle_center=[1,2],outer_band_m=[1,2]),{}, {})
        for task,invalid in [('R2',dict(circle_center=[1,2],outer_band_m=[2,1])),
                             ('R9',dict(endpoint='no',lane_lines={})),
                             ('R11',dict(door_lines={'门1':[[0,0],[1,0]]})),
                             ('R7',dict(inside_north_gate=[[0,0],[1,1],[2,2]])),
                             ('FG1',dict(gesture_delay_s=-1))]:
            with self.assertRaises(ValueError):
                batch.validate_field(task,invalid,{}, {})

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
        spec=batch.resolve(self.root,'FG2-full','test','mock',source='tests')
        offline.plan_only(self.root,*spec,'mock',None)
        with self.assertRaises(ValueError):
            offline.plan_only(self.root,*spec,'mock',None)

    def test_distinct_stops(self):
        proof=[dict(time=i,goal_id=str(i),handle=str(i),yaw=a) for i,a in enumerate([3.13,1.,-.01],1)]
        self.assertTrue(opposite(proof,-3.14,.05))
        self.assertFalse(opposite(proof[:2],3.13,.05))
        for change in (dict(yaw=3.13),dict(yaw=None),dict(time=1),dict(handle='1'),dict(goal_id='1')):
            self.assertFalse(opposite(proof[:2]+[dict(proof[2],**change)],3.13,.05))
