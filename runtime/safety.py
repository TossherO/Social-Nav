"""Independent CPU safety with direct localization and optional live authorization."""
import copy
import multiprocessing as mp
from multiprocessing.connection import wait
from multiprocessing.reduction import DupFd
import os
import socket
import time
import json
import threading
import signal
from .transport import Connection
from interfaces.runtime import FrameRef
from interfaces.shared import SharedArrayReader
from perception.environment.shared_scene import ScenePool,read_safety_scene


def _apply_command(engine, arm, chassis, kind, value, *, vehicle_limits=None,clock=None):
    window=getattr(engine,'commissioning_window',None)
    if kind == 'arm':
        if chassis is None or not isinstance(value,dict) or type(value.get('enabled')) is not bool:
            raise ValueError('No live chassis or invalid arming request')
        if window is not None:
            if value.get('commissioning_token')!=window.plan.token:
                raise ValueError('commissioning_arm_token_mismatch')
            if value['enabled']:
                if window.stopped or engine.manual or engine.emergency:
                    raise ValueError('commissioning_arm_unavailable')
                if not window.plan.matches(engine.active_goal):
                    raise ValueError('Commissioning requires an accepted velocity test goal before arming')
                if arm['enabled']:return
            else:
                if window.stopped and not arm['enabled']:return
                window.stop()
        elif value['enabled'] and value.get('expected_arm_revision', arm['revision']) != arm['revision']:
            # Another arm or cancel was processed before this status snapshot caught up.
            return
        arm.update(enabled=value['enabled'],revision=arm['revision']+1)
        if window is not None:engine.wake.set()
    elif kind == 'operator_cancel':
        if chassis is None or window is not None or value != {}:
            raise ValueError('Operator cancel requires ordinary live execution')
        arm.update(enabled=False,revision=arm['revision']+1)
        if engine.active_goal is not None:
            engine.command('cancel',{key:engine.active_goal[key] for key in ('task_id','goal_revision')})
        engine.wake.set()
    elif kind == 'commissioning_prepare':
        if chassis is None or window is None or arm['enabled']:
            raise ValueError('commissioning_prepare_requires_disarm')
        if engine.prepare_commissioning(value,vehicle_limits=vehicle_limits):
            arm['revision']+=1
    elif kind == 'goal_hold':
        if chassis is None:
            raise ValueError('Goal hold requires live chassis')
        engine.command('cancel',value)
    elif kind == 'direct_goal_retire':
        from .command import direct_rviz_goal, validate

        request=validate('goal',value)
        if window is not None or not direct_rviz_goal(request):
            raise ValueError('invalid_direct_goal_retirement')
        if engine.active_goal is None or engine.active_goal==request:
            engine.command('cancel',{k:request[k] for k in ('task_id','goal_revision')})
    elif kind=='goal' and clock:
        engine.command(kind,value,now=clock['stamp']+(time.monotonic()-clock['mono'])*clock['rate'])
    else:
        engine.command(kind,value)
        if kind in ('cancel','override'):
            arm.update(enabled=False,revision=arm['revision']+1)


def _run(control,pose_fd,output_fd,buffer_fd,owner,slots,slot_bytes,scene_overrun,planning,motion,geometry,clock_domain,
         asset_path,navigation_window,shadow_settings,chassis_fd=None,trace_timing=False,commissioning=None,vehicle_limits=None,
         asset_identity=None,ramp_polygons=(),passage_keepout_segments=(),parking_polygons=(),serial_link=None,
         surveyed_slopes=()):
    signal.signal(signal.SIGINT,signal.SIG_IGN)
    os.environ['CUDA_VISIBLE_DEVICES']=''
    from navigation.safety.shadow import ShadowSafety,chassis_authorization
    from navigation.control.commissioning import state_matches_scene
    from perception.environment.storage import StaticEnvironmentMap
    reader=SharedArrayReader(buffer_fd.detach(),owner,slots,slot_bytes)
    pose=Connection(socket.socket(fileno=pose_fd.detach()));output=socket.socket(fileno=output_fd.detach());output.setblocking(False)
    settings=copy.deepcopy(motion);settings['collision_backend']='cpu';settings['collision_library']=None
    asset=None if asset_path is None else StaticEnvironmentMap(asset_path,navigation_window=navigation_window)
    if asset is not None:
        if (asset.manifest['snapshot_id'],asset.manifest['layers_sha256'])!=asset_identity:
            raise ValueError('Static map changed before independent safety startup')
        asset.ramp_polygons=ramp_polygons
        asset.surveyed_slopes=surveyed_slopes
        asset.passage_keepout_segments=passage_keepout_segments
        asset.parking_polygons=parking_polygons
        from perception.environment.context import layer_binding
        from perception.environment.flat_map import warm_projection
        _ = asset.flat_prior
        layer_binding(asset.snapshot)
        warm_projection()
    chassis=None if chassis_fd is None else socket.socket(fileno=chassis_fd.detach())
    if chassis is not None:chassis.setblocking(False)
    arm=dict(enabled=False,revision=0)
    engine=ShadowSafety(planning,settings,geometry,clock_domain=clock_domain,asset=asset,settings=shadow_settings,
                        execution=chassis is not None,commissioning=commissioning)
    clock={};stopping=threading.Event();cpu_start=time.process_time()
    handled_overrun=0
    handled_link=0

    def sync_serial_link():
        nonlocal handled_link
        if serial_link is None:
            return None
        epoch = serial_link.value
        if epoch != handled_link:
            if epoch > 1:
                _apply_command(engine, arm, chassis, 'operator_cancel', {})
            handled_link = epoch
        return epoch

    def invalidate_overrun():
        # Called under the engine lock, before accepting a replacement or authorizing motion.
        nonlocal handled_overrun
        overrun=scene_overrun.value
        if overrun>handled_overrun:
            engine.invalidate_scene('safety_scene_backpressure')
            handled_overrun=overrun
        return overrun

    def receive():
        pose_alive=control_alive=True
        try:
            while not stopping.is_set():
                available=wait(([control] if control_alive else [])+([pose.socket] if pose_alive else []),timeout=.05)
                if pose_alive and pose.socket in available:
                    try:message=pose.recv()
                    except EOFError:message=dict(kind='end')
                    received=time.monotonic()
                    with engine.lock:
                        if message.get('kind')=='state':
                            engine.push_state(message['state'],mono=received)
                            clock.update(stamp=message['clock_s'],mono=message['clock_mono'],rate=message['clock_rate'])
                        else:
                            pose_alive=False;engine.rows.clear();engine.barrier='input_disconnected';engine.wake.set()
                            if engine.commissioning_window is not None:engine.commissioning_window.stop()
                if control_alive and control in available:
                    try:message=control.recv()
                    except EOFError:
                        control_alive=False
                        engine.command('override',dict(manual_override=False,emergency_stop=True))
                        continue
                    if message is None:stopping.set();engine.wake.set();return
                    kind=None
                    try:
                        kind=message['kind']
                        if kind=='scene':
                            received=time.monotonic()
                            description=message['shared_scene'];ref=description['frame']
                            if (not isinstance(ref,FrameRef) or ref.owner!=owner or
                                    type(ref.slot) is not int or not 0<=ref.slot<slots or
                                    type(ref.epoch) is not int or ref.epoch<1):
                                raise ValueError('Invalid safety scene lease')
                            try:
                                sequence=message['scene_sequence']
                                if sequence<=scene_overrun.value:continue
                                scene,people=read_safety_scene(reader,description)
                            finally:
                                # The verified scene owns immutable private arrays, including those
                                # kept by the inbox and any check already in progress.
                                control.send(dict(released=(ref.owner,ref.slot,ref.epoch)))
                        with engine.lock:
                            if kind=='scene':
                                if sequence<=invalidate_overrun():continue
                                engine.push_grid(scene.geometry,mono=received);engine.push_record(scene.record)
                                if people is not None:engine.push_people(people)
                                if engine.active_goal is not None:engine.wake.set()
                            elif kind=='invalidate_scene':engine.invalidate_scene(message['reason'])
                            elif kind=='packet':
                                goal = message.get('goal')
                                if goal is not None:
                                    epoch = sync_serial_link()
                                    if epoch is not None and (not epoch % 2 or message.get('serial_link_epoch') != epoch):
                                        continue
                                previous=engine.packet
                                engine.push_packet(message['packet'],goal=goal)
                                if (engine.packet is not previous and engine.packet['reason']=='direct_goal_holding' and
                                        (previous is None or previous['reason']!='direct_goal_holding')):
                                    # Retire any CPU check that began before the zero request arrived.
                                    engine.scene_epoch+=1
                            elif kind=='command':
                                epoch = sync_serial_link()
                                value = message['value']
                                if epoch is not None and message['command'] in ('arm', 'goal'):
                                    enabling = isinstance(value, dict) and value.get('enabled') is True
                                    if message['command'] == 'goal' or enabling:
                                        if not epoch % 2 or message.get('serial_link_epoch') != epoch:
                                            continue
                                _apply_command(engine,arm,chassis,message['command'],value,vehicle_limits=vehicle_limits,clock=clock)
                    except (ValueError,KeyError,TypeError) as error:
                        with engine.lock:
                            reason='input_rejected:'+str(error)
                            if kind=='scene':engine.invalidate_scene(reason)
                            else:engine.barrier=reason;engine.wake.set()
        except Exception as error:
            with engine.lock:
                engine.command('override',dict(manual_override=False,emergency_stop=True))
                engine.barrier='receiver_failed:'+str(error)
        finally:engine.wake.set()
    dropped=0;next_tick=time.monotonic();control.send(dict(ready=True))
    receiver=threading.Thread(target=receive,name='safety-receive',daemon=True);receiver.start()
    try:
        while not stopping.is_set():
            engine.wake.wait(max(0.,next_tick-time.monotonic()))
            with engine.lock:
                if stopping.is_set():break
                overrun_at_start=invalidate_overrun()
                # Consume notifications for the input already visible to this check.
                # Messages arriving during the check remain pending for the next one.
                engine.wake.clear()
                mono=time.monotonic();source=dict(clock)
                previous_guard=engine.guard;previous_target=previous_guard.last_target
            result=None
            if source:
                # Freeze this conversion for one check; source measurements may
                # update concurrently and are revalidated by ShadowSafety.
                now=lambda:source['stamp']+(time.monotonic()-source['mono'])*source['rate']
                if trace_timing:decision_cpu=time.thread_time()
                result=engine.tick(now(),mono=mono,clock_now=now,trace_scenes=trace_timing)
                if trace_timing:result['decision_thread_cpu_ms']=1000*(time.thread_time()-decision_cpu)
                result.update(scope='runtime_CPU_shadow',telemetry_dropped=dropped,process_cpu_s=time.process_time()-cpu_start,
                    decision_complete_mono=time.monotonic())
                if chassis is not None:result['scope']='runtime_CPU_execution_check'
            with engine.lock, scene_overrun.get_lock():
                if invalidate_overrun()>overrun_at_start and result is not None and result['state']=='allowed':
                    if engine.guard is previous_guard:previous_guard.last_target=previous_target
                    result.update(state='stop_request',velocity=[0.,0.],reason='safety_scene_backpressure')
                if chassis is not None:
                    epoch = sync_serial_link()
                    current=result if result is not None and result.get('scene_epoch')==engine.scene_epoch else None
                    if current is not None and current['state']=='allowed':
                        latest=engine.rows[-1] if engine.rows else None
                        reason=engine.barrier
                        if (latest is None or latest['health']!=0 or
                                [latest[k] for k in ('session_id','generation','frame_id')]!=current['feedback']['local_identity']):
                            reason='localization_changed_before_authorization'
                        if engine.checked_scene_selection!=engine.inbox.selection()[0]:
                            reason='observation_changed_before_authorization'
                        if reason is not None:
                            # The candidate never reached the chassis; the next sweep
                            # still needs to account for the previous pending motion.
                            if engine.guard is previous_guard:previous_guard.last_target=previous_target
                            current.update(state='stop_request',velocity=[0.,0.],reason=reason)
                    packet=chassis_authorization(current,arm=arm,emergency=engine.emergency,
                        manual=engine.manual,active_goal=engine.active_goal,clock_domain=clock_domain)
                    if epoch is not None:
                        packet['serial_link_epoch'] = epoch
                        if not epoch % 2:
                            packet.update(arm=False, allowed=False, units=[0, 0])
                    window=engine.commissioning_window
                    if window is not None:
                        if (not arm['enabled'] or window.stopped or not current or
                                current.get('commissioning_token')!=window.plan.token or 'commissioning_expiry_mono' not in current):
                            packet['allowed']=False
                        if packet['allowed']:
                            selected=engine.inbox.current_scene
                            latest=engine.rows[-1] if engine.rows else None
                            check_now=clock['stamp']+(packet['mono']-clock['mono'])*clock['rate']
                            if (selected is None or current.get('scene_binding')!=selected.record['input_fingerprint'] or
                                    not state_matches_scene(latest,selected,check_now,engine.guard.settings['feedback_max_age_s'])):
                                packet['allowed']=False
                        if not packet['allowed'] and engine.commissioning_last_wire and any(engine.commissioning_last_wire['units']):
                            window.stop()
                        if arm['enabled'] and window.stopped:
                            arm.update(enabled=False,revision=arm['revision']+1)
                            packet.update(arm=False,arm_revision=arm['revision'],allowed=False,units=[0,0])
                        packet.update(commissioning_token=window.plan.token,commissioning_binding=window.plan.binding,
                            commissioning_retired=window.stopped and engine.active_goal is None)
                        if not packet['allowed']:packet['units']=[0,0]
                        if not arm['enabled'] and engine.commissioning_previous_token is not None:
                            packet['commissioning_previous_token']=engine.commissioning_previous_token
                        if engine.manual or engine.emergency:
                            packet['diagnostics']['reason']='emergency_stop' if engine.emergency else 'manual_override'
                    try:chassis.send(json.dumps(packet,allow_nan=False).encode())
                    except BlockingIOError:pass
                    except (BrokenPipeError,ConnectionResetError,ConnectionRefusedError) as error:
                        raise RuntimeError('Chassis authorization channel disconnected') from error
                    else:
                        if trace_timing and packet['allowed'] and result is not None:
                            result['authorization_sent_mono'] = time.monotonic()
                        if window is not None and packet['allowed']:
                            engine.commissioning_last_wire=packet
            if result is not None:
                try:output.send(json.dumps(result,allow_nan=False,separators=(',',':')).encode())
                except (BlockingIOError,BrokenPipeError,ConnectionResetError):dropped+=1
            next_tick=mono+engine.settings['period_s']
    finally:
        stopping.set();receiver.join(timeout=1)
        if receiver.is_alive():raise RuntimeError('Safety receiver did not stop')
        reader.close();pose.close();output.close();control.close()
        if chassis is not None:chassis.close()


class SafetyProcess:
    def __init__(self,pose_socket,planning,motion,geometry,*,clock_domain,asset=None,slots=16,slot_bytes=256*1024,settings=None,chassis_port=None,chassis_output=None,trace_timing=False,commissioning=None,vehicle_limits=None):
        from contextlib import ExitStack
        if commissioning is not None and chassis_port is None:raise ValueError('Commissioning requires the live chassis process')
        with ExitStack() as startup:
            self.chassis=None
            if chassis_port is not None:
                if clock_domain!='runtime_live' or geometry.assumed or motion.get('parameters_assumed',True):
                    raise ValueError('Chassis output requires confirmed live vehicle parameters')
                from navigation.control.chassis import ChassisProcess
                if commissioning is None:
                    self.chassis=ChassisProcess(chassis_port,chassis_output,motion,recover_serial=True)
                else:
                    self.chassis=ChassisProcess(chassis_port,chassis_output,motion,commissioning=commissioning,vehicle_limits=vehicle_limits)
                startup.callback(self.chassis.close)
            self.scenes=ScenePool(slots,slot_bytes);pool=self.scenes.pool
            startup.callback(self.scenes.close)
            self.out,child_out=socket.socketpair(socket.AF_UNIX,socket.SOCK_DGRAM)
            startup.callback(self.out.close)
            startup.callback(child_out.close)
            self.out.setblocking(False)
            context=mp.get_context('spawn');self.connection,child=context.Pipe()
            startup.callback(self.connection.close)
            startup.callback(child.close)
            self.scene_overrun=context.Value('Q',0)
            asset_identity=None if asset is None else (asset.manifest['snapshot_id'],asset.manifest['layers_sha256'])
            self.process=context.Process(target=_run,args=(child,DupFd(pose_socket.fileno()),DupFd(child_out.fileno()),DupFd(pool.fd),
                pool.owner,pool.slots,pool.slot_bytes,self.scene_overrun,planning,motion,geometry,clock_domain,None if asset is None else str(asset.directory),
                None if asset is None else asset.navigation_window,settings,
                None if self.chassis is None else DupFd(self.chassis.channel.fileno()),trace_timing,commissioning,vehicle_limits,
                asset_identity,getattr(asset,'ramp_polygons',()),getattr(asset,'passage_keepout_segments',()),
                getattr(asset,'parking_polygons',()),getattr(self.chassis,'serial_link',None),
                getattr(asset,'surveyed_slopes',())),daemon=True)
            self.ready=False;self.pending={}
            self.scene_sequence=0;self.scenes_dropped=0
            self.send_lock=threading.Lock()
            self.process.start()
            startup.pop_all()
        child.close()
        child_out.close()

    def _send(self,message):
        with self.send_lock:self.connection.send(message)

    def _poll_control(self):
        if self.chassis is not None and not self.chassis.process.is_alive():
            raise RuntimeError('Chassis process stopped; inspect chassis/status.json')
        while self.connection.poll():
            message=self.connection.recv()
            if message.get('ready'):self.ready=True
            if 'released' in message:
                identity=message['released']
                ref=self.pending.get(identity)
                if ref is not None:
                    self.scenes.pool.release(ref,'safety')
                    del self.pending[identity]
    def poll(self):
        self._poll_control();return self.read_output()

    def read_output(self):
        """Telemetry only; lease/control acknowledgements remain with the owner."""
        rows=[]
        while True:
            try:
                row=json.loads(self.out.recv(262144));row['telemetry_receive_mono']=time.monotonic()
                row['telemetry_receive_delay_ms']=(row['telemetry_receive_mono']-row['decision_complete_mono'])*1000
                rows.append(row)
            except BlockingIOError:break
        return rows

    def scene(self,scene):
        self._poll_control()
        self.scene_sequence+=1
        if len(self.pending)==self.scenes.pool.slots:
            # The separate marker can reach safety even while scene messages are backed up.
            self.scene_overrun.value=self.scene_sequence
            self.scenes_dropped+=1
            return False
        description=self.scenes.publish(scene,'safety');ref=description['frame']
        self.pending[ref.owner,ref.slot,ref.epoch]=ref
        self._send(dict(kind='scene',shared_scene=description,scene_sequence=self.scene_sequence))
        return True
    def invalidate_scene(self,reason):self._send(dict(kind='invalidate_scene',reason=reason))
    def packet(self,packet,*,goal=None,serial_link_epoch=None):
        message=dict(kind='packet',packet=packet)
        if goal is not None:
            message.update(goal=goal,serial_link_epoch=serial_link_epoch)
        self._send(message)
    @property
    def serial_link_epoch(self):
        link = getattr(self.chassis, 'serial_link', None)
        return None if link is None else link.value

    def command(self,kind,value,*,serial_link_epoch=None):
        message = dict(kind='command',command=kind,value=value)
        if kind == 'goal':
            message['serial_link_epoch'] = serial_link_epoch
        elif kind == 'arm':
            message['serial_link_epoch'] = value.get('serial_link_epoch')
        self._send(message)
    def close(self):
        if self.process.is_alive():
            try:self._send(None)
            except (EOFError,BrokenPipeError):pass
        self.process.join(timeout=2)
        if self.process.is_alive():self.process.terminate();self.process.join(timeout=1)
        if self.process.is_alive():self.process.kill();self.process.join(timeout=1)
        for ref in self.pending.values():self.scenes.pool.release(ref,'safety')
        self.pending.clear();self.scenes.close();self.connection.close();self.out.close()
        if self.chassis is not None:self.chassis.close()


class SafetyTelemetry:
    """Record emitted decisions without waiting for a GPU perception iteration."""
    def __init__(self,safety,record):
        self.safety=safety;self.record=record;self.count=0;self.error=None;self.done=threading.Event()
        self.worker=threading.Thread(target=self._work,name='safety-telemetry',daemon=True);self.worker.start()

    def _work(self):
        try:
            while True:
                for row in self.safety.read_output():self.record('safety',row);self.count+=1
                if self.done.is_set():return
                self.done.wait(.002)
        except Exception as error:self.error=type(error).__name__+': '+str(error)

    def close(self):
        self.done.set();self.worker.join(timeout=3)
        if self.worker.is_alive():raise RuntimeError('Safety telemetry failed to drain')
        if self.error:raise RuntimeError('Safety telemetry failed: '+self.error)
