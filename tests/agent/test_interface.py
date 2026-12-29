"""Operator commands, task identity and replay startup."""

import importlib.util
import json
import os
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from decision.agent.workflows.interaction import dispatch_structured
from decision.agent.workflows.shadow import hold_after_t2_failure, start_unique_bag_follow


class ManualUiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if importlib.util.find_spec('PyQt5') is not None:
            os.environ.setdefault('QT_QPA_PLATFORM','offscreen')
            from PyQt5.QtWidgets import QApplication
            # Qt processes deferred widget cleanup across consecutive GUI tests.
            cls.application = QApplication.instance() or QApplication([])

    def setUp(self):
        self.calls=[]
        self.session=SimpleNamespace(state=dict(task_id='task',revision=2),
            navigation=SimpleNamespace(scope='manual'),
            task_goals=SimpleNamespace(goals=[dict(status='pending',requirement=dict(goal_id='first'))]),
            skill=SimpleNamespace(record=dict(handle=dict(call_id='call'))))
        self.actor=SimpleNamespace(session=self.session,event=lambda name,text:self.calls.append((name,text)))

    def create_window(self, **options):
        from decision.agent.manual_ui import ManualWindow
        return ManualWindow(**options)

    def command(self,**changes):
        value=dict(command_id='id',name='arrived',task_id='task',revision=2,
                   goal_id='first',call_id='call',text=None)
        value.update(changes)
        return json.dumps(value,ensure_ascii=False)

    def test_delete_last_experiment_bag(self):
        from PyQt5.QtWidgets import QMessageBox
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp).resolve()/'runs'/'trial'
            bag=folder/'bags'/'navigation_test'/'navigation.bag'
            bag.parent.mkdir(parents=True)
            bag.write_bytes(b'sample')
            report=bag.with_name('capture.json')
            state=folder/'bag_recording_1.json'
            (folder/'run.json').write_text(json.dumps(dict(slot_id='R1-full')))
            report.write_text(json.dumps(dict(status='saved',bag=str(bag),size_bytes=6,
                                              note='Agent session: '+str(folder))))
            def status(value):
                state.write_text(json.dumps(dict(status=value,bag=str(bag),capture_report=str(report))))
            status('validating')
            with patch('decision.agent.manual_ui.latest_test_directory',return_value=folder):
                window=self.create_window(execute=True)
            try:
                self.assertFalse(window.delete_bag.isEnabled())
                status('saved')
                window.refresh_recording()
                self.assertTrue(window.delete_bag.isEnabled())
                with patch.object(QMessageBox,'question',return_value=QMessageBox.No):
                    window.delete_bag.click()
                self.assertTrue(bag.exists())
                with patch.object(QMessageBox,'question',return_value=QMessageBox.Yes):
                    window.delete_bag.click()
                self.assertFalse(bag.exists())
                self.assertTrue(report.exists() and state.exists())
                self.assertFalse(window.delete_bag.isEnabled())
            finally:
                window.close();self.application.processEvents()

    def test_replay_uses_guarded_shadow_and_disables_manual_confirmation(self):
        with tempfile.TemporaryDirectory() as root:
            socket=Path(root)/'commands.sock';socket.touch()
            catalog=Path(root)/'catalog.json';catalog.write_text('{}')
            window=self.create_window(socket=str(socket),catalog=str(catalog),replay=True)
            try:
                window.instruction.setText('跟随前方行人')
                with patch.object(window,'set_reader',return_value=True), patch.object(window.process,'start') as start:
                    window.start_task();args=start.call_args.args[1]
                self.assertIn('shadow',args);self.assertIn('--require-bag',args);self.assertNotIn('manual',args)
            finally:
                window.close();self.application.processEvents()

    def test_live_gui_cancel_is_bound_to_the_current_goal(self):
        self.session.navigation.scope='live'
        used=set()
        stale=self.command(command_id='stale',name='cancel',call_id='old')
        self.assertFalse(dispatch_structured(stale,self.actor,used)['accepted'])
        self.assertTrue(dispatch_structured(self.command(name='cancel'),self.actor,used)['accepted'])
        self.assertEqual(self.calls,[('cancel',None)])

    def test_late_elevator_message_does_not_leak_into_a_new_ride(self):
        from decision.agent.workflows.common import make_loop
        args=SimpleNamespace(actions=None,api_config='unused',cache_mode='implicit',thinking_mode='off',max_requests=32)
        old=SimpleNamespace(status='monitoring_ride')
        session=SimpleNamespace(elevator=SimpleNamespace(transition=old))
        received=[]
        with patch('decision.agent.core.model.api_work',return_value=None) as api:
            loop=make_loop(args,session,Path('/unused'),transient_sink=received.append)
            loop.work(dict(current_state=dict(ride=dict(status='monitoring_ride')),decision_phase='monitor'),None,None)
            sink=api.call_args.kwargs['transient_sink']
            sink(dict(kind='current'))
            old.status='awaiting_destination_localization'
            sink(dict(kind='previous_phase'))
            session.elevator.transition=SimpleNamespace(status='monitoring_ride')
            sink(dict(kind='late'))
        self.assertEqual(received,[dict(kind='current',phase='monitoring_ride')])

    def test_command_checks_task_goal_handle_and_never_replays(self):
        used=set()
        bad=dispatch_structured(self.command(call_id='old'),self.actor,used)
        self.assertEqual(bad['reason'],'task_or_goal_changed');self.assertEqual(self.calls,[])
        self.assertEqual(dispatch_structured(self.command(),self.actor,used)['reason'],'duplicate_command')
        ok=dispatch_structured(self.command(command_id='new'),self.actor,used)
        self.assertTrue(ok['accepted']);self.assertEqual(self.calls,[('arrived',None)])
        self.session.navigation.scope='live'
        bad=dispatch_structured(self.command(command_id='live'),self.actor,used)
        self.assertFalse(bad['accepted']);self.assertEqual(len(self.calls),1)

    def test_live_t3_button_uses_current_call_and_confirmation(self):
        from PyQt5 import QtCore, QtWidgets
        window=self.create_window(execute=True)
        self.session.navigation.scope='live'
        try:
            window.status=dict(task_id='task',revision=2,goal_id='first',call_id='call',status='waiting_navigation',
                               navigation_status='running',can_enter_t3=True)
            window.status_received=time.monotonic()
            with patch.object(window.process,'state',return_value=QtCore.QProcess.Running):
                window.refresh_status()
            button=window.buttons['enter_t3']
            self.assertTrue(button.isEnabled())
            with patch.object(QtWidgets.QMessageBox,'question',return_value=QtWidgets.QMessageBox.Yes), patch.object(window.process,'write',return_value=1) as write:
                button.click()
                self.assertTrue(dispatch_structured(write.call_args.args[0].decode(),self.actor,set())['accepted'])
                self.assertEqual(self.calls,[('enter_t3',None)])
        finally:
            window.close();self.application.processEvents()

    def test_skip_button_requires_confirmation_and_submits_current_identity(self):
        from PyQt5 import QtWidgets
        window=self.create_window()
        try:
            window.status=dict(task_id='task',revision=2,goal_id='route',goal_description='绕圈',call_id='call',status='waiting_navigation')
            window.status_received=time.monotonic()
            with patch.object(QtWidgets.QMessageBox,'question',return_value=QtWidgets.QMessageBox.No), patch.object(window.process,'write') as write:
                window.send_command('skip');write.assert_not_called()
            with patch.object(QtWidgets.QMessageBox,'question',return_value=QtWidgets.QMessageBox.Yes), patch.object(window.process,'write',return_value=1) as write:
                window.send_command('skip')
                value=json.loads(write.call_args.args[0])
                self.assertEqual((value['name'],value['task_id'],value['revision'],value['goal_id'],value['call_id']),
                                 ('skip','task',2,'route','call'))
        finally:
            window.close();self.application.processEvents()

    def test_floor_preset_and_live_task_monitor(self):
        import os
        import yaml
        from decision.agent import ROOT
        os.environ.setdefault('QT_QPA_PLATFORM','offscreen')
        from PyQt5 import QtCore
        window=self.create_window(floor='floor2')
        try:
            presets=ROOT/'navigation/commissioning'
            floor2=yaml.safe_load((presets/'interactive.yaml').read_text())
            self.assertEqual(Path(window.catalog.text()),ROOT/floor2['catalog'])
            if not Path(window.catalog.text()).is_file():
                self.assertIn('尚无对应语义标注',window.notice.text())
            window.socket.setText('/old/socket')
            window.floor.setCurrentIndex(window.floor.findData('floor1'))
            floor1=yaml.safe_load((presets/'interactive_floor1.yaml').read_text())
            self.assertEqual(Path(window.catalog.text()),ROOT/floor1['catalog'])
            self.assertEqual(window.socket.text(),'')
            window.status=dict(status='waiting_navigation',navigation_status='running',localization_status='valid',
                input_stale=False,origin_pose=[0.,0.,0.],floor_id='floor1',goal_description='到停靠点',
                goal_distance_m=.1,goal_tolerance_m=.2,arrival_dwell_s=.3,arrival_dwell_required_s=.5,
                goal_yaw_error_rad=.1,goal_yaw_tolerance_rad=.2,stopped=True,stage_type='follow',
                follow_status=dict(status='running'),model_busy=True,
                monitor=dict(focus='关注入口',conditional_review=dict(region_id='region',region_state='inside',phase='reviewing')))
            window.annotation_names={'region':'中转等候区'}
            window.status_received=time.monotonic()
            with patch.object(window.process,'state',return_value=QtCore.QProcess.Running):window.refresh_status()
            value=window.task_monitor.toPlainText()
            for expected in ('floor1','到停靠点','0.10 m','连续停稳','朝向偏差','关注入口','中转等候区','区域内','模型判断中','running','完成时区域检查：未登记'):
                self.assertIn(expected,value)
        finally:
            window.close();self.application.processEvents()


class ReplayAutostartTests(unittest.TestCase):

    def test_local_start_requires_one_associated_candidate_and_uses_current_observation(self):
        candidates=[]
        observation=SimpleNamespace(record=dict(observation_id='frame',follow_candidates=dict(candidates=candidates)))
        navigation=SimpleNamespace(snapshot=lambda:dict(localization_status='valid',map_binding=dict(valid=True)),
                                   observation_record=lambda:observation.record,value={})
        session=SimpleNamespace(navigation=navigation,observation=observation,context=lambda:'context',
            call=Mock(side_effect=[{'status':'available'},{'status':'selected','reference_id':'ref'},{'status':'accepted'}]),
            wait_for_event=Mock(),_save=Mock())
        self.assertEqual(start_unique_bag_follow(session,'g'),'waiting')
        candidates.extend([dict(id=0,track={'track_key':'a/g1'}),dict(id=1,track={'track_key':'b/g1'})])
        self.assertEqual(start_unique_bag_follow(session,'g'),'agent_selection')
        session.call.assert_not_called()
        candidates[1]['track']=None
        self.assertEqual(start_unique_bag_follow(session,'g'),'agent_selection')
        candidates.pop(0)
        self.assertEqual(start_unique_bag_follow(session,'g'),'waiting')
        session.call.assert_not_called()
        candidates[0]=dict(id=0,track={'track_key':'a/g1'})
        self.assertEqual(start_unique_bag_follow(session,'g'),'started')
        self.assertEqual([c.args[0] for c in session.call.call_args_list],
                         ['observe_scene','select_follow_target','start_local_task'])
        self.assertEqual(session.call.call_args_list[1].kwargs['candidate_id'],0)
        self.assertEqual(session.call.call_args_list[1].kwargs['_context'],'context')
        session.wait_for_event.assert_called_once_with('navigation')

    def test_t2_transport_failure_waits_for_operator_instead_of_retrying(self):
        session=SimpleNamespace(skill=SimpleNamespace(record={'stage_type':'follow','status':'failed',
            'reason':'follow_t2_hosted_WriteTimeout'}),state={'status':'ready','reason':None},stop=Mock(),_save=Mock())
        actor=SimpleNamespace(model=SimpleNamespace(invalidate=Mock()))
        self.assertTrue(hold_after_t2_failure(session,actor))
        session.stop.assert_called_once_with('needs_clarification','follow_t2_hosted_WriteTimeout')
        actor.model.invalidate.assert_called_once()
