"""CPU safety keeps stopping when the main computation stops sending packets."""
import socket
import time
import unittest
from runtime.safety import SafetyProcess,SafetyTelemetry
from runtime.transport import Connection
from tests.navigation_fixtures import shadow_inputs, shadow_packet_fixture


def delayed_gate_run(*arguments):
    """Child-only instrumentation; production safety has no test hooks."""
    import os
    from pathlib import Path
    from navigation.safety.shadow import ShadowSafety
    import runtime.safety as module
    original=ShadowSafety.__init__
    def initialize(self,*args,**kwargs):
        original(self,*args,**kwargs);gate=self.guard.gate;first=[True]
        def delayed(*a,**k):
            if first[0]:
                first[0]=False;Path(os.environ['SOCIAL_NAV_TEST_GATE_STARTED']).touch();time.sleep(.04)
            return gate(*a,**k)
        self.guard.gate=delayed
    ShadowSafety.__init__=initialize
    module._run(*arguments)


def delayed_telemetry_run(*arguments):
    import os
    from pathlib import Path
    import runtime.safety as module

    release=Path(os.environ['SOCIAL_NAV_TEST_TELEMETRY_RELEASE'])
    dumps=module.json.dumps
    def delayed(value,*args,**kwargs):
        if isinstance(value,dict) and value.get('scope')=='runtime_CPU_execution_check' and value.get('state')=='allowed':
            deadline=time.monotonic()+.3
            while not release.exists() and time.monotonic()<deadline:
                time.sleep(.001)
        return dumps(value,*args,**kwargs)
    module.json.dumps=delayed
    module._run(*arguments)


def controlled_scene_reader_run(*arguments):
    import os
    from pathlib import Path
    import runtime.safety as module

    directory=Path(os.environ['SOCIAL_NAV_TEST_SCENE_IPC'])
    read=module.read_safety_scene

    def controlled_read(reader,description):
        snapshot=description['grids']['geometry']['snapshot_id']
        if snapshot=='hold-reader':
            (directory/'entered').touch()
            deadline=time.monotonic()+5.
            while not (directory/'resume').exists() and time.monotonic()<deadline:time.sleep(.001)
        if snapshot=='reject-record':
            description=dict(description,record=dict(description['record'],people={'status':'missing'}))
        return read(reader,description)

    module.read_safety_scene=controlled_read
    module._run(*arguments)


class SafetyIsolationTests(unittest.TestCase):
    def test_serial_epoch_changes_disarm_safety_and_reject_delayed_arm(self):
        import json
        import multiprocessing as mp
        from types import SimpleNamespace
        from unittest.mock import patch

        class FakeChassis:
            def __init__(self, *args, **kwargs):
                self.channel, self.remote = socket.socketpair(socket.AF_UNIX, socket.SOCK_DGRAM)
                self.remote.settimeout(.2)
                self.process = SimpleNamespace(is_alive=lambda: True)
                self.serial_link = mp.get_context('spawn').Value('Q', 1)

            def close(self):
                self.channel.close()
                self.remote.close()

        fixture = shadow_inputs()
        fixture.geometry.assumed = False
        motion = dict(fixture.motion, parameters_assumed=False,
            execution_max_longitudinal_speed_mps=fixture.motion['max_forward_mps'],
            execution_max_angular_rps=fixture.motion['max_angular_rps'])
        incoming, producer = socket.socketpair()
        with patch('navigation.control.chassis.ChassisProcess', FakeChassis):
            safety = SafetyProcess(incoming, fixture.config, motion, fixture.geometry, clock_domain='runtime_live',
                                   chassis_port='synthetic', chassis_output='unused')
        incoming.close()
        self.addCleanup(producer.close)
        self.addCleanup(safety.close)

        def receive(predicate):
            deadline = time.monotonic() + 8.
            while time.monotonic() < deadline:
                try:
                    packet = json.loads(safety.chassis.remote.recv(65536))
                except TimeoutError:
                    continue
                if predicate(packet):
                    return packet
            self.fail('Expected serial authorization did not arrive')

        safety.command('arm', dict(enabled=True, serial_link_epoch=1))
        receive(lambda p: p['serial_link_epoch'] == 1 and p['arm'])
        safety.chassis.serial_link.value = 2
        self.assertFalse(receive(lambda p: p['serial_link_epoch'] == 2)['arm'])
        safety.chassis.serial_link.value = 3
        safety.command('arm', dict(enabled=True, serial_link_epoch=1))
        for _ in range(3):
            packet = receive(lambda p: p['serial_link_epoch'] == 3)
            self.assertFalse(packet['arm'])
            self.assertFalse(packet['allowed'])
        safety.command('arm', dict(enabled=True, serial_link_epoch=3))
        self.assertFalse(receive(lambda p: p['serial_link_epoch'] == 3 and p['arm'])['allowed'])
        self.assertTrue(safety.process.is_alive())

    def test_pool_startup_failure_closes_the_acquired_chassis(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        with patch('navigation.control.chassis.ChassisProcess') as chassis, \
                patch('runtime.safety.ScenePool', side_effect=OSError('synthetic pool failure')):
            with self.assertRaisesRegex(OSError, 'synthetic pool failure'):
                SafetyProcess(None, {}, {'parameters_assumed': False}, SimpleNamespace(assumed=False),
                              clock_domain='runtime_live', chassis_port='synthetic', chassis_output='unused')
            chassis.return_value.close.assert_called_once_with()

    def test_safety_reuses_slots_and_retires_maps_dropped_during_congestion(self):
        import os
        import tempfile
        from pathlib import Path
        from unittest.mock import patch
        import numpy as np
        from navigation.control.shadow import load_config as shadow_config
        from perception.environment.context import fingerprint
        from perception.environment.layers import GridSnapshot,load_config
        from perception.environment.scene import assemble_scene
        from tests.navigation_fixtures import bundle

        fixture=shadow_packet_fixture()
        settings=dict(shadow_config(),period_s=.02)

        def snapshot(name):
            grid=fixture.scene.geometry
            return assemble_scene(GridSnapshot(dict(grid.metadata,snapshot_id=name),grid.layers),
                                  clock_domain='synthetic',settings=load_config()['scene'])

        def wait_for(check):
            deadline=time.monotonic()+5.
            reasons=set()
            while time.monotonic()<deadline:
                rows=safety.poll()
                if check(rows):return
                reasons.update(row['reason'] for row in rows)
                time.sleep(.001)
            self.fail(f'Safety IPC did not reach the expected state, decisions: {reasons}')

        def send_proposal(sequence):
            packet=dict(fixture.packet,sequence_id=sequence)
            packet.pop('packet_binding')
            packet['packet_binding']=fingerprint(packet)
            safety.packet(packet)

        with tempfile.TemporaryDirectory() as temp:
            directory=Path(temp)
            incoming,producer=socket.socketpair()
            with incoming,producer,patch.dict(os.environ,SOCIAL_NAV_TEST_SCENE_IPC=temp), \
                    patch('runtime.safety._run',controlled_scene_reader_run):
                safety=SafetyProcess(incoming,fixture.config,fixture.motion,fixture.geometry,
                                     clock_domain='synthetic',settings=settings,slots=1)
                self.addCleanup(safety.close)
                incoming.close()
                wait_for(lambda _:safety.ready)
                safety.command('goal',fixture.req)
                now=time.monotonic()
                sender=Connection(producer)
                for row in fixture.rows:
                    sender.send(dict(kind='state',state=row,clock_s=10.,clock_mono=now,clock_rate=.01))

                self.assertTrue(safety.scene(fixture.scene))
                original=next(iter(safety.pending))
                send_proposal(1)
                wait_for(lambda rows:not safety.pending and any(row['state']=='allowed' for row in rows))

                self.assertTrue(safety.scene(snapshot('hold-reader')))
                pending=next(iter(safety.pending))
                self.assertEqual(pending[:2],original[:2])
                self.assertGreater(pending[2],original[2])
                wait_for(lambda _:(directory/'entered').exists())
                stale=(original,(f'foreign-{pending[0]}',*pending[1:]))
                with patch.object(safety.connection,'poll',side_effect=[True,True,False]), \
                        patch.object(safety.connection,'recv',side_effect=[dict(released=ref) for ref in stale]):
                    safety.poll()
                self.assertEqual(set(safety.pending),{pending})

                obstacle=np.zeros((60,60),np.int8);obstacle[20,24]=100
                dropped=bundle(obstacle)
                for _ in range(8):self.assertFalse(safety.scene(dropped))
                self.assertEqual(safety.scenes_dropped,8)
                wait_for(lambda rows:any(row['reason']=='safety_scene_backpressure' for row in rows))
                self.assertEqual(set(safety.pending),{pending})

                (directory/'resume').touch()
                wait_for(lambda _:not safety.pending)
                # The previously queued map must not clear the congestion stop.
                send_proposal(2)
                wait_for(lambda rows:any(row['reason']=='safety_scene_backpressure' for row in rows))

                self.assertTrue(safety.scene(snapshot('reject-record')))
                wait_for(lambda rows:not safety.pending and any(
                    (row['reason'] or '').startswith('input_rejected:Scene metadata changed') for row in rows))
                self.assertTrue(safety.scene(fixture.scene))
                send_proposal(3)
                wait_for(lambda rows:not safety.pending and any(row['state']=='allowed' and row['as_of']==10. for row in rows))
                self.assertTrue(safety.process.is_alive())

    def test_fresh_live_pose_promptly_rechecks_without_extending_its_lifetime(self):
        import copy
        import json
        import os
        import tempfile
        from pathlib import Path
        from unittest.mock import patch
        from perception.environment.layers import GridSnapshot, load_config as environment_config
        from perception.environment.scene import assemble_scene
        from navigation.control.shadow import DwaShadowController, load_config as shadow_config
        from navigation.planning.planner import Planner
        from navigation.planning.continuity import reference_envelope
        from navigation.safety.config import MAX_CHASSIS_AUTHORIZATION_S, load_safety_config

        class Alive:
            def is_alive(self):return True

        class FakeChassis:
            def __init__(self,*_,**_options):
                self.channel,self.remote=socket.socketpair(socket.AF_UNIX,socket.SOCK_DGRAM)
                self.remote.setblocking(False);self.process=Alive()
            def close(self):self.channel.close();self.remote.close()

        fixture=shadow_inputs();fixture.geometry.assumed=False
        motion=dict(fixture.motion,parameters_assumed=False,
            execution_max_longitudinal_speed_mps=fixture.motion['max_forward_mps'],
            execution_max_angular_rps=fixture.motion['max_angular_rps'])
        scene=assemble_scene(fixture.scene.geometry,clock_domain='runtime_live',settings=environment_config()['scene'])
        planner=Planner(fixture.config,fixture.geometry,require_actual_start=True)
        reference=reference_envelope(planner.query(fixture.req,scene=scene,now=10.,clock_domain='runtime_live'),fixture.req,scene,None)
        packet=DwaShadowController(fixture.config,motion,fixture.geometry).step(
            fixture.req,scene,fixture.rows,reference,now=10.,clock_domain='runtime_live',mono=0.)
        settings=dict(shadow_config(),period_s=.2)
        incoming,producer=socket.socketpair();sender=Connection(producer)
        temporary=tempfile.TemporaryDirectory();self.addCleanup(temporary.cleanup)
        release=Path(temporary.name)/'release_telemetry'
        with patch('navigation.control.chassis.ChassisProcess',FakeChassis), \
                patch('runtime.safety._run',delayed_telemetry_run), \
                patch.dict(os.environ,SOCIAL_NAV_TEST_TELEMETRY_RELEASE=str(release)):
            safety=SafetyProcess(incoming,fixture.config,motion,fixture.geometry,
                clock_domain='runtime_live',settings=settings,chassis_port='synthetic-only',chassis_output='unused')
        incoming.close()
        try:
            deadline=time.monotonic()+10.
            while not safety.ready:
                safety.poll()
                if time.monotonic()>deadline:self.fail('Safety startup timed out')
                time.sleep(.005)
            safety.command('goal',fixture.req);safety.command('arm',dict(enabled=True));safety.scene(scene)
            origin=time.monotonic()
            for row in fixture.rows:
                sender.send(dict(kind='state',state=row,clock_s=10.,clock_mono=origin,clock_rate=1.))
            safety.packet(packet)
            def next_authorization(predicate,timeout):
                deadline=time.monotonic()+timeout
                while time.monotonic()<deadline:
                    try:
                        item=json.loads(safety.chassis.remote.recv(65536))
                        if predicate(item):return item
                    except BlockingIOError:time.sleep(.001)
                self.fail('Expected authorization was not observed')
            first=next_authorization(lambda x:x.get('allowed'),1.)
            self.assertFalse(any(row['state']=='allowed' for row in safety.poll()))
            release.touch()
            time.sleep(.02)
            # Empty any earlier datagrams before sending a genuinely new pose.
            try:
                while True:safety.chassis.remote.recv(65536)
            except BlockingIOError:pass
            receipt=time.monotonic();stamp=10.+receipt-origin
            sender.send(dict(kind='state',state=dict(fixture.rows[-1],stamp_s=stamp),
                             clock_s=stamp,clock_mono=receipt,clock_rate=1.))
            fresh=next_authorization(lambda x:x.get('allowed') and
                (x.get('diagnostics') or {}).get('pose_velocity_estimate',{}).get('stamp_s')==stamp,.14)
            self.assertLess(fresh['mono']-receipt,.14)
            expiry_limit = receipt + load_safety_config(navigation_execution=True)['feedback_max_age_s'] + .005
            self.assertLessEqual(fresh['expires_mono'],expiry_limit)
            self.assertLessEqual(fresh['expires_mono'],fresh['mono']+MAX_CHASSIS_AUTHORIZATION_S)
            timing=fresh['diagnostics']
            self.assertLessEqual(receipt,timing['localization_received_mono'])
            self.assertLessEqual(timing['localization_received_mono'],timing['decision_complete_mono'])
            self.assertLessEqual(timing['decision_started_mono'],timing['decision_complete_mono'])
            self.assertLessEqual(timing['decision_complete_mono'],fresh['mono'])
            self.assertLessEqual(first['diagnostics']['scene_received_mono'],timing['decision_started_mono'])

            # A complete new scene independently wakes the safety process, even
            # when localization and planner packets stay unchanged.
            metadata=copy.deepcopy(scene.geometry.metadata)
            metadata.update(snapshot_id='next-complete-scene',stamp_s=stamp)
            newer=assemble_scene(GridSnapshot(metadata,scene.geometry.layers),
                clock_domain='runtime_live',settings=environment_config()['scene'])
            published=time.monotonic();safety.scene(newer)
            checked=next_authorization(lambda x:x.get('allowed') and x['diagnostics'].get('scene_stamp_s')==stamp,.12)
            self.assertLess(checked['mono']-published,.12)
            self.assertLessEqual(published,checked['diagnostics']['scene_received_mono'])
            self.assertLessEqual(checked['expires_mono'],expiry_limit)
            self.assertLessEqual(checked['expires_mono'],checked['mono']+MAX_CHASSIS_AUTHORIZATION_S)
            # The source pose then stops: the previous authorization cannot be
            # kept alive by heartbeats or by the scheduler wake.
            stale=next_authorization(lambda x:not x.get('allowed') and x['mono']>checked['expires_mono'],.5)
            self.assertFalse(stale['allowed'])
        finally:sender.close();safety.close()

    def test_map_received_during_gate_is_rechecked_before_emitting_a_velocity(self):
        import tempfile
        from pathlib import Path
        from unittest.mock import patch
        import os
        import copy
        from perception.environment.scene import assemble_scene
        from perception.environment.layers import GridSnapshot,load_config
        fixture=shadow_packet_fixture()
        incoming,producer=socket.socketpair();sender=Connection(producer)
        with tempfile.TemporaryDirectory() as temporary:
            marker=Path(temporary)/'started'
            with patch.dict(os.environ,SOCIAL_NAV_TEST_GATE_STARTED=str(marker)),patch('runtime.safety._run',delayed_gate_run):
                safety=SafetyProcess(incoming,fixture.config,fixture.motion,fixture.geometry,
                    clock_domain='synthetic',trace_timing=True);incoming.close()
                try:
                    deadline=time.monotonic()+10
                    while not safety.ready:
                        safety.poll()
                        if time.monotonic()>deadline:self.fail('Safety startup timed out')
                        time.sleep(.005)
                    safety.command('goal',fixture.req);safety.scene(fixture.scene)
                    for row in fixture.rows:
                        mono=time.monotonic();sender.send(dict(kind='state',state=row,clock_s=10.,clock_mono=mono,clock_rate=1.))
                    safety.packet(fixture.packet)
                    deadline=time.monotonic()+5
                    while not marker.exists():
                        if time.monotonic()>deadline:self.fail('Safety never entered the full gate')
                        time.sleep(.001)
                    metadata=copy.deepcopy(fixture.scene.geometry.metadata);metadata.update(stamp_s=10.01,snapshot_id='changed-during-check')
                    layers={k:v.copy() for k,v in fixture.scene.geometry.layers.items()};layers['occupancy'][20,20]=100
                    scene=assemble_scene(GridSnapshot(metadata,layers),clock_domain='synthetic',settings=load_config()['scene'])
                    safety.scene(scene);time.sleep(.12)
                    outputs=safety.poll();self.assertTrue(outputs)
                    self.assertFalse(any(r['state']=='allowed' for r in outputs),outputs)
                    self.assertTrue(any(r.get('as_of')==10.01 for r in outputs),outputs)
                    stamps={use['measurement_stamp_s'] for r in outputs for use in r.get('grid_uses',())}
                    self.assertIn(10.,stamps)
                    self.assertIn(10.01,stamps)
                finally:sender.close();safety.close()

    def test_main_stall_does_not_block_independent_stop_decisions(self):
        from tests.test_navigation_prediction import tracked_scene,track
        from navigation.control.shadow import DwaShadowController
        from navigation.planning.planner import Planner
        from navigation.planning.continuity import reference_envelope
        fixture=shadow_inputs()
        fixture.scene=tracked_scene([track(5.,5.)])
        planner=Planner(fixture.config,fixture.geometry,require_actual_start=True)
        result=reference_envelope(planner.query(fixture.req,scene=fixture.scene,now=10.,clock_domain='synthetic'),fixture.req,fixture.scene,None)
        controller=DwaShadowController(fixture.config,fixture.motion,fixture.geometry)
        packet=controller.step(fixture.req,fixture.scene,fixture.rows,result,now=10.,clock_domain='synthetic',mono=0.)
        incoming,producer=socket.socketpair();sender=Connection(producer)
        safety=SafetyProcess(incoming,fixture.config,fixture.motion,fixture.geometry,clock_domain='synthetic');incoming.close()
        recorder=None;received=[]
        try:
            deadline=time.monotonic()+10
            while not safety.ready:
                safety.poll()
                if time.monotonic()>deadline:self.fail('Safety process did not start')
                time.sleep(.01)
            recorder=SafetyTelemetry(safety,lambda _,row:received.append(row))
            safety.command('goal',fixture.req);safety.scene(fixture.scene)
            for row in fixture.rows:
                mono=time.monotonic();sender.send(dict(kind='state',state=row,clock_s=10.,clock_mono=mono,clock_rate=1.))
            safety.packet(packet)
            # No parent work or packet refresh during this watchdog window.
            time.sleep(.45)
            rows=list(received);self.assertTrue(rows)
            self.assertTrue(any(r['state']=='allowed' for r in rows),rows)
            self.assertTrue(any(r['reason']=='proposal_timeout' and r['velocity']==[0.,0.] for r in rows),rows)
            self.assertTrue(safety.process.is_alive())
            self.assertTrue(all(not r['executable'] and not r['task_completed'] for r in rows))
            safety.command('goal',dict(fixture.req,goal_revision=fixture.req['goal_revision']-1))
            time.sleep(.1)
            self.assertTrue(safety.process.is_alive())
            self.assertTrue(any((r['reason'] or '').startswith('input_rejected:') for r in received))
        finally:
            if recorder is not None:recorder.close()
            sender.close();safety.close()
