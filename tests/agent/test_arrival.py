"""Required headings, nearby parking and new viewpoints after arrival."""

import json

from decision.agent.core.session import AgentSession

from tests.fixtures.agent import query_map, unit_rgb
from tests.fixtures.sessions import AgentCase


class ArrivalCase(AgentCase):
    def setUp(self):
        super().setUp()
        self.session = AgentSession(self.instruction, self.catalog, self.nav, self.store)

    def arrive(self):
        self.nav.arrive()
        self.session.tick()
        self.session.tick()
        self.session.observation = unit_rgb(self.nav)


class InitialYawTests(ArrivalCase):
    instruction = '电梯口首次停靠朝向 0，按登记要求检查视野'
    def register(self, *, visual=True, **conditions):
        if visual:
            conditions['visual'] = [dict(description='看清门口',priority='required')]
        goal = dict(goal_id='stop',stage='point',description='电梯口停车',
                    target=dict(id='elevator'),conditions=conditions)
        return self.session.call('record_task',goals=[goal])

    def navigate(self, yaw, source='user'):
        args = dict(goal_id='stop',view_id=query_map(self.session),point_id='elevator')
        if yaw is not None:
            args.update(yaw=yaw,orientation_source=source)
        return self.session.call('navigate',**args)

    def review(self):
        return self.session.call('record_monitor_review',goal_id='stop',visual_priority='required',
                                 result='not_satisfied',evidence='当前画面中门口情况',
                                 observation_id=self.session.observation.record['observation_id'],
                                 _context=self.session.context())

    def current(self):
        return self.session.prompt()['current_state']

    def test_initial_yaw_is_enforced_at_selection_and_measured_arrival(self):
        self.assertEqual(self.register(initial_yaw=0.,visual=False)['status'],'recorded')
        selected = self.current()['selected_goal']
        self.assertEqual(selected['initial_pose'],[5,4,0.])
        self.assertEqual(selected['initial_point_id'],'elevator')
        self.assertEqual(selected['allowed_orientation_sources'],['user'])
        self.assertEqual(self.navigate(None)['reason'],'heading_required_for_current_goal')
        self.assertFalse(self.navigate(.8)['checks']['initial_yaw_met'])
        self.assertEqual(self.navigate(0.,'semantic')['reason'],
                         'orientation_source_disagrees_with_registered_requirement')
        self.assertEqual(self.navigate(0.)['status'],'accepted')
        self.arrive()
        self.nav.state['pose']=[5,4,.8]
        facts = self.current()['completion_evidence']
        self.assertFalse(facts['checks']['initial_yaw_met'])
        self.assertIn('navigation_geometry',facts['missing'])
        self.nav.state['pose']=[5,4,0.]
        self.assertFalse(self.current()['completion_evidence']['missing'])

    def test_only_reviewed_visual_adjustment_releases_initial_yaw(self):
        self.register(initial_yaw=0.)
        first = self.navigate(0.)
        self.arrive()
        self.assertEqual(self.navigate(.8,'semantic')['reason'],'post_arrival_visual_review_required')
        self.assertEqual(self.review()['status'],'recorded')
        self.assertEqual(self.current()['selected_goal']['allowed_orientation_sources'],['semantic','autonomous'])
        self.assertEqual(self.navigate(.8)['reason'],'orientation_source_disagrees_with_registered_requirement')
        second = self.navigate(.8,'semantic')
        self.assertEqual(second['status'],'accepted')
        self.assertEqual(first['handle']['task_goal_binding'],second['handle']['task_goal_binding'])
        self.arrive()
        self.assertEqual(self.current()['completion_evidence']['status'],'available')

    def test_distinct_final_yaw_blocks_completion_but_allows_first_stop_review(self):
        self.register(initial_yaw=0.,required_yaw=.8)
        self.assertEqual(self.navigate(0.)['status'],'accepted')
        self.arrive()
        facts = self.current()['completion_evidence']
        self.assertTrue(facts['checks']['initial_yaw_met'])
        self.assertFalse(facts['checks']['required_yaw_met'])
        self.assertIn('required_yaw',facts['missing'])
        result = self.session.call('complete_subtask',goal_id='stop',evidence='已到达电梯口',
                                   _context=self.session.context())
        self.assertEqual(result['status'],'unproven')
        self.assertEqual(self.session.call('check_goal',goal_id='stop')['status'],'not_met')
        self.assertEqual(self.review()['status'],'recorded')
        self.assertEqual(self.navigate(.8,'semantic')['reason'],
                         'orientation_source_disagrees_with_registered_requirement')
        self.assertEqual(self.navigate(.8)['status'],'accepted')
        self.arrive()
        self.assertTrue(self.current()['completion_evidence']['checks']['required_yaw_met'])


class PositionRecoveryTests(ArrivalCase):
    permission = '原点被挡时可以在原点附近停车'
    visual_permission = '视觉不足时也可以在原点附近调整停车位置'

    instruction = '在电梯口停车。' + permission + '，' + visual_permission

    def register(self, *, nearby=False, visual=()):
        conditions = {}
        if nearby:
            conditions['nearby_stop'] = dict(instruction_quote=self.permission,max_distance_m=.65)
        if visual:
            conditions['visual'] = [dict(description='看清标注门口',priority=priority) for priority in visual]
        goal = dict(goal_id='stop',stage='point',description='停车',
                    target=dict(id='elevator'),conditions=conditions)
        return self.session.call('record_task',goals=[goal])

    def move(self, pose):
        return self.session.call('navigate',goal_id='stop',view_id=query_map(self.session),
                                 pose=pose,orientation_source='semantic')

    def review(self):
        return self.session.call('record_monitor_review',goal_id='stop',visual_priority='required',
                                 result='not_satisfied',
                                 evidence='当前图像只显示部分门口',
                                 observation_id=self.session.observation.record['observation_id'],
                                 _context=self.session.context())

    def set_occupancy(self, original_status, candidate_status='free'):
        self.nav.geometry = object()
        self.session.check_candidate = lambda pose,view_id: dict(status='available',
            static_footprint=dict(status=original_status if pose[:2]==[5,4] else candidate_status),
            local_footprint=dict(status='unavailable'))

    def test_original_stop_takes_priority_when_free_or_unknown(self):
        self.assertEqual(self.register(nearby=True)['status'],'recorded')
        for status in ('free','unknown'):
            self.set_occupancy(status)
            self.assertEqual(self.move([5.4,4,0])['reason'],'original_stop_has_priority')
        self.assertIsNone(self.session.task_goals.current('stop')['selected'])
        self.set_occupancy('free')
        self.assertEqual(self.move([5,4,0])['status'],'accepted')

    def test_nearby_stop_requires_permission_and_uses_its_own_arrival_pose(self):
        self.assertEqual(self.register(nearby=True)['status'],'recorded')
        self.set_occupancy('occupied')
        self.assertEqual(self.move([5.7,4,0])['reason'],'outside_authorized_nearby_stop')
        self.set_occupancy('occupied','occupied')
        self.assertEqual(self.move([5.4,4,0])['reason'],'candidate_footprint_occupied')
        self.set_occupancy('occupied','unknown')
        self.assertEqual(self.move([5.4,4,0])['reason'],'replacement_footprint_not_supported_by_map')
        self.set_occupancy('occupied')
        self.assertEqual(self.move([5.4,4,0])['status'],'accepted')
        del self.nav.geometry
        self.arrive()
        self.nav.state['pose']=[5.1,4,0]
        facts = self.session.prompt()['current_state']['completion_evidence']
        self.assertFalse(facts['checks']['selected_position_met'])
        self.nav.state['pose']=[5.4,4,0]
        facts = self.session.prompt()['current_state']['completion_evidence']
        self.assertFalse(facts['missing'])

    def test_parking_permission_must_quote_the_user(self):
        goal = dict(goal_id='stop',stage='point',description='停车',target=dict(id='elevator'),
                    conditions=dict(nearby_stop=dict(instruction_quote='允许任意选择停车位置')))
        self.assertEqual(self.session.call('record_task',goals=[goal])['status'],'unavailable')
        self.assertFalse(self.session.task_goals.goals)

    def test_required_partial_is_logged_and_allows_adjustment_but_needs_new_rgb_for_completion(self):
        self.register(visual=('required',))
        self.assertFalse(self.session.prompt()['current_state']['selected_goal']['visual_adjustment']['requires_review'])
        self.assertEqual(self.move([5,4,0])['status'],'accepted')
        self.arrive()
        self.assertTrue(self.session.prompt()['current_state']['selected_goal']['visual_adjustment']['requires_review'])
        outcome = self.session.call('record_monitor_review',goal_id='stop',result='partly_satisfied',
            evidence='看见左门，右门被挡住',_context=self.session.context())
        self.assertEqual(outcome['status'],'recorded')
        self.assertEqual(outcome['visual_priority'],'required')
        self.assertFalse(outcome['condition_met'])
        self.assertFalse(outcome['execution_completed'])
        self.assertIn('navigate',outcome['allowed_next_actions'])
        self.assertNotIn('complete_subtask',outcome['allowed_next_actions'])
        event = self.session.store.db.execute("SELECT value FROM events WHERE kind='visual_review'").fetchone()
        self.assertEqual(json.loads(event[0])['result'],'partly_satisfied')
        current = self.session.prompt()['current_state']
        self.assertIn('new_rgb_after_unsatisfied_visual_review',current['completion_evidence']['missing'])
        completed = self.session.call('complete_subtask',goal_id='stop',evidence='两扇门都可见',
                                      _context=self.session.context())
        self.assertEqual(completed['status'],'unproven')
        scripted = self.session.call('check_goal',goal_id='stop',semantic_result='satisfied',evidence='两扇门都可见',
            review_result='satisfied',review_evidence='两扇门都可见',
            observation_id=self.session.observation.record['observation_id'],_context=self.session.context())
        self.assertEqual(scripted['status'],'needs_semantic_evidence')
        self.assertEqual(self.session.monitor.last_review['result'],'partly_satisfied')
        self.assertEqual(self.move([5,4,.4])['status'],'accepted')
        self.arrive()
        self.session.prompt()
        completed = self.session.call('complete_subtask',goal_id='stop',evidence='两扇门都可见',
                                      _context=self.session.context())
        self.assertEqual(completed['status'],'completed')

    def test_unknown_view_allows_another_reference_view_but_not_completion(self):
        from decision.agent.core.model_projection import ModelProjection
        goal=dict(goal_id='stop',stage='reference',description='在电梯附近找位置观察',
                  target=dict(id='elevator'),
                  conditions=dict(visual=[dict(description='看清门的开关状态',priority='required')]))
        self.assertEqual(self.session.call('record_task',goals=[goal])['status'],'recorded')
        self.assertEqual(self.move([5,4,0])['status'],'accepted')
        self.arrive()
        outcome=self.session.call('record_monitor_review',goal_id='stop',result='unknown',
                                  evidence='门扇被挡住',_context=self.session.context())
        self.assertIn('navigate',outcome['allowed_next_actions'])
        self.assertNotIn('complete_subtask',outcome['allowed_next_actions'])
        projection=ModelProjection()
        state=self.session.prompt()['current_state']
        state['visual_inputs']=dict(rgb=dict(observation_id=self.session.observation.record['observation_id']))
        projection.allow(state)
        self.assertIn('navigate',projection.available_tools(('navigate',)))
        self.assertEqual(self.move([5,4,.4])['status'],'accepted')

    def test_refused_visual_move_preserves_arrival_and_attempt_budget(self):
        self.register(visual=('required',))
        first = self.move([5,4,0])
        self.arrive()
        self.assertEqual(self.review()['status'],'recorded')
        self.nav.check_route = lambda place: dict(reference_found=False,status='no_path',reason='blocked')
        self.assertEqual(self.move([5,4,.4])['status'],'refused')
        stage = self.session.task_goals.current('stop')
        self.assertEqual(stage['selected']['handle'],first['handle'])
        self.assertEqual(self.session.task_goals.visual_adjustment_state(stage)['remaining'],2)
