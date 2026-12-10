import socket
import tempfile
from pathlib import Path
import time
import unittest
import threading
from collections import deque
from types import SimpleNamespace
from runtime.command import CommandInbox, send_request
from runtime.transport import Connection


class RuntimeCommandTests(unittest.TestCase):
    def test_operator_cancel_revokes_agent_goal_before_rearm(self):
        from decision.agent.adapters.runtime import LiveRuntimeClient
        from navigation.planning.manual_goal import ManualGoals
        from navigation.safety.shadow import ShadowSafety, chassis_authorization
        from runtime.interactive import cancel_operator_goal
        from runtime.safety import _apply_command
        from runtime.session import InteractiveSession
        from tests.navigation_fixtures import shadow_inputs

        fixture=shadow_inputs()
        engine=ShadowSafety(fixture.config,fixture.motion,fixture.geometry,clock_domain='runtime_live')
        arm=dict(enabled=True,revision=1)
        chassis=dict(state='armed',arm_revision=1,status_fresh=True)
        safety=SimpleNamespace(command=lambda kind,value:_apply_command(engine,arm,object(),kind,value))
        goal=dict(request_id='call',task_id='agent',goal_revision=1,mode='mapped',frame_id='map',
                  target_reference='base_link',goal=[1.,2.,0.],map_snapshot_id='static')
        control=dict(request=None,map_binding=dict(valid=True))
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            session=InteractiveSession(live=True,execute=True,safety=safety,output=root)
            session._chassis_status=lambda:dict(chassis)
            inbox=CommandInbox(root/'commands.sock',safety,session=session,agent_execution=True)
            inbox.agent_state.snapshot=lambda **_:dict(control=control,received_age_s=.01)
            def send(kind,value):
                return send_request(inbox.path,kind,value)

            try:
                self.assertTrue(inbox.agent_live('goal',goal)['accepted'])
                bridge=ManualGoals(send,task_id='rviz')
                self.assertIsNone(bridge.last_submitted)
                self.assertTrue(cancel_operator_goal(bridge,send,bag_ready=False,execute=True)['accepted'])
                self.assertIsNone(inbox.agent_owner)
                self.assertIsNone(engine.active_goal)
                self.assertFalse(arm['enabled'])
                self.assertEqual(inbox.drain(),[('goal',goal),('operator_cancel',
                    dict(target=dict(task_id='agent',goal_revision=1),follow_call=None))])
                with self.assertRaisesRegex(ValueError,'cannot arm or manage safety'):
                    LiveRuntimeClient(inbox.path).exchange('operator_cancel',{})
                with self.assertRaisesRegex(ValueError,'manual_arming_required'):
                    inbox.agent_live('goal',dict(goal,task_id='new'))
                self.assertTrue(send('arm',dict(enabled=True))['accepted'])
                self.assertTrue(arm['enabled'])
                with self.assertRaisesRegex(ValueError,'manual_arming_required'):
                    inbox.agent_live('goal',dict(goal,task_id='new'))
                chassis.update(arm_revision=arm['revision'])
                with self.assertRaisesRegex(ValueError,'retired_or_superseded'):
                    inbox.agent_live('goal',goal)

                now=time.monotonic()
                result=dict(state='allowed',completion_freshness_checked=True,wire_velocity_units=[100,0],
                            velocity=[.1,0.],request=goal,decision_complete_mono=now,remaining_validity_s=.15)
                packet=chassis_authorization(result,arm=arm,emergency=False,manual=False,
                                             active_goal=engine.active_goal,clock_domain='runtime_live')
                self.assertFalse(packet['allowed'])
                self.assertTrue(inbox.agent_live('goal',dict(goal,request_id='new-call',goal_revision=2))['accepted'])
            finally:
                inbox.close()
                session.close()

    def test_external_intent_cannot_be_overwritten_by_recorded_route(self):
        sent=[];inbox=object.__new__(CommandInbox)
        inbox.lock=threading.Lock();inbox.pending=deque();inbox.route_preempted=False
        inbox.session=inbox.agent_owner=inbox.follow_observer=None
        inbox.direct_goal_owner=None;inbox.direct_goal_revisions={}
        inbox.safety=SimpleNamespace(command=lambda *v:sent.append(v))
        cancel=dict(task_id='route',goal_revision=1)
        self.assertTrue(inbox.route_command('cancel',cancel))
        override=dict(manual_override=True,emergency_stop=False)
        inbox.offer('override',override)
        self.assertFalse(inbox.route_command('cancel',dict(cancel,goal_revision=2)))
        self.assertEqual(sent,[('cancel',cancel),('override',override)])
        self.assertEqual(inbox.drain(),[('override',override)])

    def test_long_output_path_retains_local_intent_without_execution_claim(self):
        with tempfile.TemporaryDirectory() as directory:
            folder=Path(directory)/('long-output-'*12);folder.mkdir()
            sent=[];inbox=CommandInbox(folder/'commands.sock',SimpleNamespace(command=lambda *v:sent.append(v)))
            peer=socket.socket(socket.AF_UNIX,socket.SOCK_STREAM);peer.settimeout(2.)
            try:
                peer.connect(str((folder/'commands.sock').resolve()));wire=Connection(peer)
                value=dict(manual_override=True,emergency_stop=False)
                wire.send(dict(kind='override',value=value));reply=wire.recv()
                self.assertEqual(reply,dict(accepted=True,executable=False,execution_feedback=False))
                self.assertEqual(sent,[('override',value)]);self.assertEqual(inbox.drain(),sent)
            finally:peer.close();inbox.close()
            self.assertFalse((folder/'commands.sock').exists())
