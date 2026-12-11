"""Manual follow isolates preview intents from physical navigation."""
from collections import deque
from types import SimpleNamespace
import threading
import unittest
from unittest.mock import Mock

from runtime.command import CommandInbox


class LocalTaskTests(unittest.TestCase):
    def test_manual_follow_only_updates_preview_even_on_cancel(self):
        inbox=object.__new__(CommandInbox)
        inbox.session=SimpleNamespace(live=True,execute=False)
        inbox.lock=threading.Lock()
        inbox.manual_preview_owner=inbox.agent_owner=inbox.follow_observer=None
        inbox.pending=deque()
        inbox.follow_enabled=True
        from tests.test_follow_recovery import candidate_observation
        from decision.vlm.t2.target import reference
        import base64
        obs=candidate_observation(10.)
        control=dict(request=None,stamp_s=10.,clock_domain=obs.record['clock_domain'],map_binding=obs.record['map_binding'])
        inbox.agent_state=SimpleNamespace(snapshot=lambda:dict(received_age_s=.1,control=control),
            follow_candidate=lambda *_:(obs.record,base64.b64encode(obs.image).decode()),
            clear_follow_observations=Mock(), reserve_follow_observations=Mock())
        inbox.safety=SimpleNamespace(command=lambda *_:self.fail('Manual preview called the safety command channel'))
        handle=dict(task_id='mission',goal_id='follow',call_id='turn',plan_revision=1,goal_revision=1)
        ref,_,_=reference(obs,0,'红衣',task_id='mission',revision=1,goal_id='follow')
        inbox.agent_follow('start',dict(handle=handle,intent=dict(target_description='红衣',reference=ref)),live=False,manual=True)
        goal=dict(request_id='turn',task_id='follow:turn',goal_revision=1,mode='mapped',frame_id='map',
                  target_reference='base_link',goal=[1,2],map_snapshot_id='map-a')
        self.assertFalse(inbox.follow_goal(handle,goal))
        inbox.follow_preview(handle,goal)
        self.assertEqual(inbox.manual_preview_snapshot()['request'],goal)
        with self.assertRaises(ValueError):
            inbox.agent_follow('cancel',dict(call_id='turn'),live=False)
        inbox.agent_follow('finish',dict(call_id='turn'),live=False,manual=True)
        self.assertIsNone(inbox.manual_preview_snapshot())
        self.assertIsNone(inbox.agent_owner)
        inbox.agent_state.reserve_follow_observations.assert_called_once_with(handle)
        inbox.agent_state.clear_follow_observations.assert_called_once_with(stopped_call_id='turn')
