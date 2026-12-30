"""Live task recovery using local scripted observations."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock

from decision.agent import CONFIG_DIR
from decision.agent.core.loop import AgentLoop
from decision.agent.core.recovery import checkpoint
from decision.agent.core.reuse import load_resume_task, import_registered_task
from decision.agent.core.session import AgentSession
from decision.agent.core.store import Store
from decision.agent.tools.places import Catalog
from tests.fixtures.agent import ScriptedFeedback, navigate, point_goal


class LiveRecoveryTests(unittest.TestCase):
    def test_basic_cancel_rearm_replans_without_stages(self):
        from decision.agent.experiments.session import TrialSession
        from tests.fixtures.agent import query_map
        store=Store(self.path.parent/'basic.sqlite')
        self.addCleanup(store.close)
        s=TrialSession('inspect doors',self.catalog,self.nav,store,profile='basic',authority={})
        query_map(s)
        result=s.call('navigate',goal_id=s.action_id(),pose=[5.,4.,0.],
                      view_id=s.spatial_view.record['view_id'],orientation_source='autonomous')
        self.assertEqual(result['status'],'accepted')
        self.assertEqual(s.call('cancel_navigation')['status'],'stopping')
        self.nav.state.update(status='stopped',stopped=True,stop_observation=True,
                              chassis_state='disarmed',chassis_reason='operator_disarmed')
        s.tick()
        self.assertEqual(s.state['status'],'paused')
        self.nav.state.update(handle=None,origin_stamp_s=10.15,stop_measurement_stamp_s=10.15)
        s.tick()
        self.assertEqual(s.state['status'],'paused')
        self.nav.state.update(chassis_state='armed',chassis_arm_revision=2)
        s.tick()
        self.assertEqual(s.state['status'],'ready')
        self.assertFalse(s.skill.record['context_lost'])
        self.assertIsNone(s.skill.record['handle'])
        self.assertFalse(s.task_goals.goals)
        self.assertEqual(s.action_id(),'move_2')
        notice=json.loads(s.conversation.messages()[-1]['content'])
        self.assertEqual(notice['source'],'execution_resumed')
        self.assertEqual(notice['chassis_state'],'armed')
        self.assertTrue(notice['goal_idle'] and notice['stopped'])
        feedback=s.navigation_summary()['feedback']
        self.assertEqual(feedback['chassis_state'],'armed')
        self.assertTrue(feedback['chassis_status_fresh'])

    def setUp(self):
        value=copy.deepcopy(Catalog.load(CONFIG_DIR/'simulation.json').value)
        value.update(scope='development_prior', localization_map_id='lab', floor_id='floor2')
        for place in value['places']:
            place['status']='manual_annotation'
        self.catalog=Catalog(value)
        root=tempfile.TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.path=Path(root.name)/'session.sqlite'
        self.nav=ScriptedFeedback()
        self.nav.scope='live'
        self.nav.state.update(scope='live',origin_pose=[4.,4.,0.],origin_frame_id='sim_odom',
            origin_stamp_s=10.,localization_status='valid',map_binding=dict(valid=True,map_id='lab'),
            chassis_state='armed',chassis_status_fresh=True,chassis_arm_revision=1,goal_idle=True,
            stop_measurement_stamp_s=10.,input_stale=False)
        self.session=self.new(self.path)
        self.plan=dict(goals=[point_goal('elevator'),point_goal('lobby_entrance')],
            instruction='two stops',clarifications=[],source_task_id='old',source_revision=1,
            source_event_seq=1,digest='test')
        self.assets={'floor2':dict(localization_map_id='lab')}
        import_registered_task(self.session,self.plan,self.assets,self.path)

    def new(self,path,progress=None):
        store=Store(path)
        self.addCleanup(store.close)
        return AgentSession('two stops',self.catalog,self.nav,store,progress=progress)

    def test_manual_t3_transition_retires_previous_call_before_opening_picker(self):
        nav=self.nav
        nav.value=dict(local_skills=dict(seating=True))
        nav.client=Mock()
        nav.client.exchange.side_effect=lambda kind,value: dict(value or {},accepted=True)
        session=self.new(self.path.parent/'seating.sqlite')
        session.task_goals.record([point_goal('elevator'),dict(goal_id='seat',stage='seating',description='桌边停靠')])
        self.assertFalse(session.can_enter_t3())
        session.t3_selection='manual'
        self.assertEqual(navigate(session,'elevator')['status'],'accepted')
        nav.state.update(goal_idle=False)
        session.event('enter_t3')
        self.assertEqual(nav.state['status'],'stopping')
        session.tick()
        self.assertEqual(session.state['status'],'stopping')
        nav.state.update(goal_idle=True,stopped=True,handle=None,chassis_state='disarmed',
                         stop_measurement_stamp_s=10.15,origin_stamp_s=10.15)
        session.tick()
        with self.assertRaises(ValueError):
            session.event('resume')
        self.assertEqual(session.task_goals.goals[0]['status'],'pending')
        nav.state.update(chassis_state='armed',chassis_arm_revision=2,idle_stop_observation=True,
                         stop_measurement_stamp_s=10.35,origin_stamp_s=10.35)
        session.event('resume')
        self.assertEqual([g['status'] for g in session.task_goals.goals],['skipped','pending'])
        session.tick()
        self.assertIsNone(session.seating_pending)
        nav.value['observation']=dict(clock_domain=nav.state['clock_domain'],map_binding=nav.state['map_binding'],
            local_identity=['unit',0,'sim_odom'],stamp_s=10.55,rgb=dict(status='valid',stamp_s=10.55),
            input_fingerprint='fresh')
        session.tick()
        self.assertEqual(session.seating_pending['operator_mode'],'manual')
        self.assertEqual(session.seating_pending['observation_binding'],'fresh')
        self.assertEqual(session.state['status'],'waiting_seating')

    def test_takeover_requires_new_arm_idle_and_new_stop(self):
        s=self.session
        self.assertEqual(navigate(s,'elevator')['status'],'accepted')
        self.nav.state.update(chassis_state='disarmed', chassis_reason='joystick_takeover', goal_idle=False)
        s.tick()
        self.assertEqual(s.state['status'],'stopping')
        self.nav.state.update(goal_idle=True,stopped=True,handle=None)
        s.tick()
        self.assertEqual(s.state['status'],'stopping')
        self.nav.state.update(stop_measurement_stamp_s=10.25,origin_stamp_s=10.25,
                              chassis_reason='operator_disarmed',chassis_arm_revision=2)
        s.tick()
        self.assertEqual(s.state['status'],'paused')
        self.nav.state.update(chassis_state='checking_stationary',chassis_arm_revision=3)
        s.tick()
        self.assertEqual(s.state['status'],'paused')
        self.nav.state.update(chassis_state='arming',chassis_reason=None)
        s.tick()
        self.nav.state.update(chassis_state='armed',origin_stamp_s=10.6,stop_measurement_stamp_s=10.6)
        s.tick()
        self.assertEqual(s.state['status'],'ready')
        self.assertIsNone(s.skill.record['handle'])
        self.assertIsNone(s.task_goals.goals[0]['selected'])
        self.assertEqual(s.skill.record['goal_revision'],1)

    def test_rviz_cancel_after_takeover_blocks_automatic_resume(self):
        s=self.session
        navigate(s,'elevator')
        self.nav.state.update(chassis_state='disarmed',chassis_reason='joystick_takeover')
        s.tick()
        self.nav.state.update(goal_idle=True,stopped=True,handle=None,operator_cancel_arm_revision=1,
                              chassis_reason='operator_disarmed',chassis_arm_revision=2,
                              origin_stamp_s=10.2,stop_measurement_stamp_s=10.2)
        s.tick()
        self.nav.state.update(chassis_state='armed',chassis_arm_revision=3)
        s.tick()
        self.assertFalse(s.state['recovery']['auto'])
        self.assertEqual(s.state['status'],'paused')

    def test_follow_takeover_report_survives_owner_release(self):
        s=self.session
        navigate(s,'elevator')
        s.skill.record.update(stage_type='follow')
        report=dict(status='failed',handle=s.skill.record['handle'],joystick_stamp_s=10.,
                    reason='follow_owner_arming_or_agent_heartbeat_lost')
        self.nav.state.update(chassis_state='disarmed',chassis_reason='operator_disarmed',
                              chassis_arm_revision=2,follow_status=report)
        s.tick()
        self.assertTrue(s.state['recovery']['auto'])
        self.nav.state.update(goal_idle=True,handle=None,stopped=True,origin_stamp_s=10.2,
                              stop_measurement_stamp_s=10.2,follow_status=None)
        s.tick()
        self.nav.state.update(chassis_state='armed',chassis_arm_revision=3)
        s.tick()
        self.assertEqual(s.state['status'],'ready')

    def lose_map(self):
        binding=dict(valid=True,map_id='lab',map_frame='sim_odom',map_revision=0,
                     association_session='run',association_generation=1)
        self.nav.state['map_binding']=binding
        self.session.skill.context['map_binding']=binding
        self.assertEqual(navigate(self.session,'elevator')['status'],'accepted')
        self.nav.state.update(map_binding=None,origin_pose=None,goal_association='failed',goal_idle=False)
        self.session.tick()
        self.nav.state.update(chassis_state='disarmed',chassis_reason='operator_disarmed',chassis_arm_revision=2,
                              goal_idle=True,stopped=True,handle=None,stop_measurement_stamp_s=10.2)
        self.session.tick()
        self.assertEqual(self.session.state['status'],'paused')
        return dict(binding,association_generation=2)

    def test_same_map_recovery_requires_stop_then_new_arm(self):
        binding=self.lose_map()
        self.nav.state.update(map_binding=binding,origin_pose=[4.,4.,0.],origin_stamp_s=10.3,
                              stop_measurement_stamp_s=10.3)
        self.session.tick()
        self.assertEqual(self.session.state['status'],'paused')
        self.nav.state.update(chassis_state='arming',chassis_arm_revision=3)
        self.session.tick()
        self.nav.state.update(chassis_state='armed',stop_measurement_stamp_s=10.5,origin_stamp_s=10.5)
        self.session.tick()
        self.assertEqual(self.session.state['status'],'ready')
        self.assertIsNone(self.session.skill.record['handle'])
        self.assertEqual(self.session.skill.context['map_binding'],binding)

    def test_arm_before_map_return_does_not_resume_later(self):
        binding=self.lose_map()
        self.nav.state.update(chassis_state='armed',chassis_arm_revision=3)
        self.session.tick()
        self.nav.state.update(map_binding=binding,origin_pose=[4.,4.,0.],origin_stamp_s=10.4,
                              stop_measurement_stamp_s=10.4)
        self.session.tick()
        self.assertEqual(self.session.state['status'],'paused')
        self.assertFalse(self.session.state['recovery']['auto'])

    def test_different_map_session_disables_automatic_resume(self):
        binding=self.lose_map()
        self.nav.state.update(map_binding=dict(binding,association_session='other'),origin_pose=[4.,4.,0.],
                              origin_stamp_s=10.3,stop_measurement_stamp_s=10.3)
        self.session.tick()
        self.nav.state.update(map_binding=binding,chassis_state='armed',chassis_arm_revision=2)
        self.session.tick()
        self.assertEqual(self.session.state['status'],'paused')
        self.assertFalse(self.session.state['recovery']['auto'])

    def test_manual_pause_and_fault_require_explicit_resume(self):
        s=self.session
        s.event('pause')
        self.nav.state.update(chassis_arm_revision=2,goal_idle=False)
        with self.assertRaises(ValueError):
            s.event('resume')
        self.nav.state['goal_idle']=True
        s.tick()
        self.assertEqual(s.state['status'],'paused')
        s.event('resume')
        self.nav.state.update(chassis_state='disarmed',chassis_reason='serial_error')
        s.tick()
        self.nav.state.update(chassis_state='armed',chassis_arm_revision=3)
        s.tick()
        self.assertEqual(s.state['status'],'paused')
        s.event('cancel')
        with self.assertRaises(ValueError):
            load_resume_task(self.path)

    def test_resume_only_completed_prefix_in_fresh_session(self):
        s=self.session
        s.task_goals.complete('elevator',{'historical':True},{},'recorded')
        s.event('pause')
        plan=load_resume_task(self.path)
        self.nav.state.update(origin_pose=[6.,5.,0.])
        restored=self.new(self.path.with_name('new.sqlite'),plan['progress'])
        import_registered_task(restored,plan,self.assets,self.path)
        self.assertEqual([g['status'] for g in restored.task_goals.goals],['completed','pending'])
        self.assertNotEqual(s.state['task_id'],restored.state['task_id'])
        self.assertEqual(restored.state['task_start'],s.state['task_start'])
        self.assertIsNone(restored.skill.record['handle'])
        self.assertEqual(len(load_resume_task(self.path.with_name('new.sqlite'))['progress']['completed']),1)

    def test_only_ordered_intermediate_visits_from_current_call_survive(self):
        s=self.session
        navigate(s,'elevator')
        stage=s.task_goals.goals[0]
        names=['elevator','lobby_entrance']
        stage['requirement'].update(kind='sequence',checkpoints=names)
        handle=s.skill.record['handle']
        feedback=self.nav.snapshot()
        visits=[dict(s.skill.context,handle=handle,index=i,stamp_s=9.+i,
                     pose=self.catalog.places[name]['pose']) for i,name in enumerate(names)]
        feedback.update(handle=handle,route_visits=[dict(visits[0],handle={})])
        checkpoint(s,stage,feedback)
        self.assertNotIn('verified_checkpoint_count',stage)
        feedback.update(route_visits=visits)
        checkpoint(s,stage,feedback)
        self.assertEqual(stage['verified_checkpoint_count'],1)

    def test_save_exit_makes_no_model_request(self):
        actor=AgentLoop(self.session,lambda *_:self.fail('unexpected model call'))
        self.addCleanup(actor.close)
        actor.event('save_exit')
        actor.run(timeout_s=1.)
        self.assertEqual(actor.exit_reason,'progress_saved')
        self.assertEqual(load_resume_task(self.path)['progress']['completed'],[])
