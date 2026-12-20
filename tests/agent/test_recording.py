"""Task recording, map annotations and separation of live and replay commands."""

import json
import signal
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from decision.agent.adapters.runtime import RuntimeClient
from decision.agent.adapters.shadow import mapped_origin
from decision.agent.map_annotation import Annotation
from decision.agent.tools.places import Catalog
from decision.agent.workflows.task_bag import TaskBagRecorder
from runtime.command import CommandInbox


class Process:
    def __init__(self):self.code=None;self.signals=[]
    def poll(self):return self.code
    def send_signal(self,number):self.signals.append(number)


class TaskBagTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.output=Path(self.temp.name)
        self.session=SimpleNamespace(state=dict(revision=1,status='ready'),
            task_goals=SimpleNamespace(goals=[]),navigation=SimpleNamespace(ros_master_uri='http://127.0.0.1:12345'),
            store=SimpleNamespace(event=Mock()),stop=Mock())
        self.events=[];self.proc=Process();self.popen=Mock(return_value=self.proc)
        self.recorder=TaskBagRecorder(self.output,self.session,self.events.append,output_root=str(self.output),popen=self.popen)

    def tearDown(self):self.temp.cleanup()

    def status(self,status,**fields):
        self.recorder.status_file.write_text(json.dumps(dict(status=status,**fields)))

    def test_live_recording_stays_open_and_relinks_after_switching_floors(self):
        from runtime.agent_bag_link import current_task_bag

        run=self.output/'run';run.mkdir()
        endpoint=self.output/'private'/'command.sock'
        endpoint.parent.mkdir();endpoint.touch()
        visible=run/'commands.sock'
        visible.symlink_to(endpoint)
        destination=self.output/'floor1'
        (destination/'run').mkdir(parents=True)
        (destination/'run/commands.sock').touch()
        self.session.navigation.client=SimpleNamespace(path=visible)
        self.session.task_goals.goals=[{'goal':'first'}]
        self.assertFalse(self.recorder.before_request(None))
        bag=self.output/'synthetic.bag'
        Path(str(bag)+'.active').touch()
        report=self.output/'capture.json';report.write_text('{}')
        self.status('recording',bag=str(bag),capture_report=str(report))
        with patch.object(Path,'is_socket',return_value=True):
            self.assertTrue(self.recorder.before_request(None))
            self.assertIsNone(current_task_bag(self.output,'http://different:11311'))
            info=current_task_bag(self.output,self.session.navigation.ros_master_uri)
            self.assertEqual((info['bag'],info['revision']),(str(bag),1))
            self.session.navigation=SimpleNamespace(ros_master_uri=self.session.navigation.ros_master_uri,
                client=SimpleNamespace(path=destination/'run/commands.sock'))
            self.recorder.update()
            self.popen.assert_called_once()
            self.assertEqual(self.proc.signals,[])
            self.assertIsNone(current_task_bag(self.output,self.session.navigation.ros_master_uri))
            self.assertEqual(current_task_bag(destination,self.session.navigation.ros_master_uri)['bag'],str(bag))
            self.recorder.stop()
            self.assertIsNone(current_task_bag(self.output,self.session.navigation.ros_master_uri))

    def test_rgb_can_be_excluded_from_task_bag(self):
        recorder=TaskBagRecorder(self.output,self.session,self.events.append,output_root=str(self.output),
                                 include_rgb=False,popen=self.popen)
        recorder.start()
        self.assertIn('--without-rgb',self.popen.call_args[0][0])
        self.assertNotIn('--rgb-hz',self.popen.call_args[0][0])
        recorder.stop()

    def test_failure_before_start_stops_task_without_retry(self):
        self.session.task_goals.goals=[{'goal':'first'}]
        self.assertFalse(self.recorder.before_request(None))
        self.status('failed',error='missing sensor')
        self.assertNotIn('--without-rgb',self.popen.call_args[0][0])
        self.assertEqual(self.popen.call_args[0][0][-2:], ['--rgb-hz','10'])
        self.proc.code=1
        self.assertFalse(self.recorder.before_request(None))
        self.session.stop.assert_called_with('needs_clarification','agent_bag_recording_unavailable')
        self.assertFalse(self.recorder.before_request(None))
        self.assertEqual(self.popen.call_count,1)

    def test_unexpected_mid_task_failure_is_visible_and_not_silently_retried(self):
        self.session.task_goals.goals=[{'goal':'first'}]
        self.recorder.before_request(None);self.status('recording',bag='/tmp/test.bag')
        self.assertTrue(self.recorder.before_request(None))
        self.status('failed',error='disk error',bag='/tmp/test.bag');self.proc.code=1
        self.assertTrue(self.recorder.before_request(None))
        self.assertTrue(any(x['status']=='failed' for x in self.events))
        self.assertEqual(self.popen.call_count,1)

    def test_new_task_waits_until_previous_bag_has_finished(self):
        self.session.task_goals.goals=[{'goal':'first'}]
        self.recorder.before_request(None);self.status('recording',bag='/tmp/first.bag')
        self.assertTrue(self.recorder.before_request(None))
        self.session.state['revision']=2
        self.assertFalse(self.recorder.before_request(None))
        self.assertEqual(self.proc.signals,[signal.SIGINT])
        self.status('saved',bag='/tmp/first.bag');self.proc.code=0
        self.popen.return_value=Process()
        self.assertFalse(self.recorder.before_request(None))
        self.assertEqual(self.popen.call_count,2)
        self.assertEqual(self.recorder.revision,2)


class MapAnnotationTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name);self.map=self.root/'map';self.map.mkdir()
        (self.map/'manifest.yaml').write_text('manifest')
        (self.map/'layers.npz').write_bytes(b'layers')
        grid=SimpleNamespace(metadata=dict(map_id='localization',snapshot_id='static',frame_id='map',
            origin_xy=[-2.,-2.],resolution=1.),layers={'occupancy':np.zeros((6,6),dtype=np.int8)})
        self.asset=SimpleNamespace(manifest=dict(snapshot_id='static',frame_id='map'),snapshot=grid)
        self.mock=patch('decision.agent.map_annotation.StaticEnvironmentMap',return_value=self.asset);self.mock.start();self.addCleanup(self.mock.stop)
        self.editor=Annotation(self.map,'floor')

    def test_export_roundtrip_and_map_identity(self):
        self.editor.update('点','entrance','入口',['门'],[0,1],'靠近入口')
        self.editor.update('区域','hall','大厅',[],[[0,0],[2,0],[2,2],[0,2]])
        self.editor.update('点','desk','前台',[],[1,1])
        out=self.root/'catalog.json';digest=self.editor.save(out)
        catalog=Catalog.load(out)
        self.assertEqual(catalog.value['map_snapshot_id'],'static')
        self.assertEqual(catalog.value['localization_map_id'],'localization')
        self.assertEqual(catalog.annotations()['points'][0]['description'],'靠近入口')
        self.assertEqual(catalog.places['mission_start']['pose'],None)
        observation=dict(stamp_s=1,map_base_pose=[0,0,0],map_binding=dict(valid=True,map_id='localization',map_frame='map'))
        self.assertEqual(mapped_origin(catalog,observation)['origin_pose'],[0,0,0])
        observation['map_binding']['map_id']='other'
        self.assertIsNone(mapped_origin(catalog,observation)['origin_pose'])
        self.editor.save(out,digest)
        out.write_text('{}')
        with self.assertRaisesRegex(ValueError,'外部修改'):self.editor.save(out,digest)

    def test_invalid_elements_do_not_change_the_catalog(self):
        original=json.dumps(self.editor.value,sort_keys=True)
        for kind,identity,coordinates in [('点','outside',[99,99]),('区域','cross',[[0,0],[2,2],[0,2],[3,0]]),
                                            ('点','mission_start',[0,0])]:
            with self.assertRaises(ValueError):self.editor.update(kind,identity,'名称',[],coordinates)
        self.assertEqual(json.dumps(self.editor.value,sort_keys=True),original)

    def test_changed_source_map_cannot_be_saved(self):
        (self.map/'layers.npz').write_bytes(b'changed')
        with self.assertRaisesRegex(ValueError,'已改变'):self.editor.save(self.root/'catalog.json')


class ShadowIsolationTests(unittest.TestCase):
    def test_live_session_refuses_agent_goal_and_cancel_before_forwarding(self):
        with tempfile.TemporaryDirectory() as directory:
            sent=[];session=SimpleNamespace(execute=True,note_command=lambda *a:None)
            inbox=CommandInbox(Path(directory)/'commands.sock',SimpleNamespace(command=lambda *args:sent.append(args)),session=session)
            self.addCleanup(inbox.close)
            client=RuntimeClient(Path(directory)/'commands.sock')
            goal=dict(request_id='call',task_id='task',goal_revision=1,mode='mapped',frame_id='map',
                      target_reference='base_link',goal=[1.,2.,0.],map_snapshot_id='static')
            self.assertFalse(client.exchange('goal',goal)['accepted'])
            self.assertFalse(client.exchange('cancel',dict(task_id='task',goal_revision=1))['accepted'])
            self.assertEqual(sent,[]);self.assertEqual(inbox.drain(),[])
            session.execute=False
            self.assertTrue(client.exchange('goal',goal)['accepted'])
            self.assertEqual(sent,[('goal',goal)])
