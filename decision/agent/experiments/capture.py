"""Trial lifetime, operator-only markers and motion sampling. Never waits in a control callback."""
import json
import os
import platform
import queue
import threading
import time
from pathlib import Path

from ..workflows.interaction import Console, dispatch, dispatch_structured
from ..core.store import Store
from .data import compact,load,require


class Stream:
    def __init__(self,path,clock):
        self.clock=clock
        self.origin=clock()
        self.path=path
        self.queue=queue.Queue(4096)
        self.drops=0
        self.failure=None
        self.sequence=0
        self.thread=threading.Thread(target=self._write,daemon=True)
        self.thread.start()
        self.put('segment_started',clock_origin_s=self.origin,host=platform.node(),clock='virtual' if clock!=time.perf_counter else 'perf_counter')

    def put(self,kind,**data):
        self.sequence+=1
        try:
            self.queue.put_nowait(dict(seq=self.sequence,kind=kind,process_id=os.getpid(),segment_id=1,
                                     t_run_s=self.clock()-self.origin,wall_s=time.time(),**data))
        except queue.Full:
            self.drops+=1

    def _write(self):
        try:
            with self.path.open('x',encoding='utf8') as f:
                while True:
                    row=self.queue.get()
                    if row is None:
                        break
                    f.write(compact(row)+'\n')
                    if row['kind']!='motion' or row['seq']%16==0:
                        f.flush()
        except (OSError,ValueError,TypeError) as exc:
            self.failure=type(exc).__name__

    def sample(self,nav):
        f=nav.snapshot()
        keys=('stamp_s','clock_domain','origin_pose','origin_stamp_s','origin_frame_id','velocity',
              'stop_measurement_stamp_s','stopped','chassis_state','chassis_reason','chassis_arm_revision',
              'chassis_status_fresh','localization_status','input_stale','environment_fault','status',
              'planning_status','planning_reason','command_reason','stop_reason','route_visits','route_index',
              'planning_observation','goal_idle','arrival_observation','stop_observation')
        self.put('motion',**{k:f.get(k) for k in keys},nav_action_id=(f.get('handle') or {}).get('call_id'))

    def close(self):
        try:
            self.queue.put(None,timeout=2)
        except queue.Full:
            self.failure='queue_full'
        self.thread.join(5)
        return dict(drops=self.drops,failure=self.failure,closed=not self.thread.is_alive(),samples=self.sequence)


class AuditStore(Store):
    """Cross-reference the existing SQLite events without copying RGB or complete state."""
    def __init__(self,path,stream):
        self.stream=stream
        super().__init__(path)

    def save(self,state,kind,value):
        super().save(state,kind,value)
        self.stream.put('db',event=kind,db_seq=self.db.execute('SELECT last_insert_rowid()').fetchone()[0])

    def event(self,kind,value):
        super().event(kind,value)
        self.stream.put('db',event=kind,db_seq=self.db.execute('SELECT last_insert_rowid()').fetchone()[0])


class TrialConsole(Console):
    def __init__(self,stream):
        self.stream=stream
        super().__init__()

    def poll(self,actor,emit):
        try:
            line=self.inbox.get_nowait()
        except queue.Empty:
            return
        try:
            if line.startswith('mark '):
                require(0<len(line[5:])<=512,'标记太长或为空')
                self.stream.put('field_marker',text=line[5:])
                emit(dict(field_marker=line[5:]))
                return
            if line.startswith('{'):
                command=json.loads(line)
                require(isinstance(command,dict) and command.get('name') in
                        ('continue','cancel','pause','resume','answer'),'实验不支持此操作')
                result=dispatch_structured(line,actor,self.consumed)
                actor.session.store.event('operator_command',result)
                emit(result)
                if not result['accepted']:
                    return
                line=command['name']+(' '+command['text'] if command.get('text') else '')
                self.stream.put('operator',command=line)
                return
            require(line in ('continue','cancel','pause','resume') or line.startswith('answer '),'仅允许口令、答复、暂停、恢复、取消或 mark')
            dispatch(line,actor)
            self.stream.put('operator',command=line)
        except ValueError as exc:
            emit(dict(rejected=str(exc)))


def initial_observation(nav):
    deadline=time.monotonic()+6
    while time.monotonic()<deadline:
        nav.tick()
        observation=nav.observe()
        if observation and observation.verify().record['rgb']['status']=='valid':
            return observation
        time.sleep(.05)
    raise ValueError('缺少首帧有效 RGB，不启动任务')


class Capture:
    def __init__(self,folder,session,emit,external=None,recording="rgb"):
        self.recording=recording
        self.folder=folder
        self.session=session
        self.emit=emit
        self.external=Path(external) if external else None
        self.bag=None
        self.state=None

    def start(self):
        if self.session.navigation.scope=='simulation':
            self.state='fixture'
            return
        from ..workflows.task_bag import TaskBagRecorder
        if self.external:
            state=load(self.external)
            require(state['status']=='recording' and state.get('capture_report') and state.get('bag') and
                    Path(state['bag']+'.active').is_file(),'外部录制服务未就绪或没有活动文件')
            self.state='external'
        elif self.recording=='off':
            self.state='disabled'
        else:
            self.bag=TaskBagRecorder(self.folder,self.session,self.emit,output_root=self.folder/'bags',include_rgb=self.recording=='rgb')
            self.bag.start()
            while not self.bag.ready:
                self.bag.update()
                self.session.navigation.tick()
                require(not self.bag.failed,'录制失败，未下发指令')
                time.sleep(.05)
            self.state='recording'
        return initial_observation(self.session.navigation)

    def update(self):
        if self.external:
            try:
                if load(self.external)['status']!='recording':
                    self.state='failed'
            except (OSError,ValueError,KeyError):
                self.state='failed'
        if self.bag and self.session.state['status'] not in ('succeeded','partial','failed','cancelled'):
            self.bag.update()
            if self.bag.failed:
                self.state='failed'

    def close(self):
        if self.bag:
            try:
                self.bag.close()
            except (OSError,ValueError,RuntimeError):
                self.state='failed'
        return dict(state=self.state,recording=self.recording,status_file=str(self.external.resolve() if self.external else
                    self.bag.status_file.name if self.bag and self.bag.status_file else ''))


def quality(folder):
    if not (folder/'summary.json').exists():
        return dict(state='unfinished')
    rec=load(folder/'summary.json')
    if rec['backend']=='mock':
        return dict(state='fixture')
    if rec.get('capture',{}).get('state')=='disabled':
        return dict(state='disabled')
    try:
        status=load(folder/rec['capture']['status_file'])
        path=Path(status['capture_report'])
        if not path.is_file() and 'bags' in path.parts:
            path=folder.joinpath(*path.parts[path.parts.index('bags'):])
        raw=load(path)
        info=raw['bag_info']
        counts=info['topic_counts']
        rgb=sum(v for k,v in counts.items() if 'image' in k.lower() or 'rgb' in k.lower())
        ready=(rec['capture']['state']!='failed' and status['status']=='saved' and raw.get('bag_closed_and_index_readable') and
               all(counts.get(k,0)>0 for k in raw['topics']) and (rgb or rec['capture'].get('recording')=='sensors') and raw.get('sha256'))
        return dict(state='saved' if ready else 'needs_review',bag=status.get('bag'),rgb_frames=rgb,
                    sha256=raw.get('sha256'),**info)
    except (OSError,ValueError,TypeError,KeyError):
        return dict(state='needs_review')
