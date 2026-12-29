"""Operator-only preparation outside the trial timeline and model session."""
import fcntl
import select
import sys
import time
import uuid

from ..core.recovery import can_restart
from .batch import batch,catalog_for
from .data import digest,require
from .offline import preplanning_navigation
from .plans import compatible_pose
from .runner import remember_start,start_navigation


def return_to_start(nav,cat,pose,limits,cancelled,timeout):
    from ..workflows.live import cleanup_goal
    state=nav.tick()
    require(can_restart(state,cat),'请确认已使能、停稳、定位有效且无活动目标')
    if cancelled():
        return '已取消，未下发目标'
    if compatible_pose(state['origin_pose'],pose,limits):
        return '已在起点容差内并停稳，未下发目标'
    arm=state['chassis_arm_revision']
    place=dict(pose=pose)
    require(nav.check_route(place).get('proposal_allowed'),'当前定位或地图不可用')
    handle=dict(task_id='departure-'+uuid.uuid4().hex,call_id=uuid.uuid4().hex,goal_revision=1)
    reason='返航超时'
    arrived=False
    try:
        ack=nav.start(place,handle)
        require(ack.get('accepted') and ack.get('handle')==handle,'导航目标未被接收')
        deadline=time.monotonic()+timeout
        while time.monotonic()<deadline:
            if cancelled():
                reason='已取消返航'
                break
            state=nav.tick()
            if (state.get('chassis_arm_revision')!=arm or state.get('chassis_state')!='armed'
                    or not state.get('chassis_status_fresh') or state.get('input_stale')
                    or state.get('environment_fault') or state.get('localization_status')!='valid'
                    or state.get('origin_pose') is None or not (state.get('map_binding') or {}).get('valid')
                    or state['map_binding'].get('map_id')!=cat.value['localization_map_id']):
                reason='使能、定位或环境状态变化，返航中止'
                break
            if state.get('status') in ('interrupted','preempted','failed'):
                reason='返航已中断或被接管'
                break
            if (state.get('handle')==handle and state.get('arrival_observation') and state.get('stopped')):
                arrived=True
                break
            time.sleep(.1)
    finally:
        if nav.handle==handle:
            cleanup=cleanup_goal(nav)
            require(cleanup['stop_observed'],'未确认返航目标已撤销并停稳，请立即核对底盘，必要时按急停')
    if not arrived:
        return reason+'，已确认停稳'
    final=nav.snapshot()
    require(final.get('goal_idle') and final.get('stop_observation') and not final.get('input_stale') and
            compatible_pose(final.get('origin_pose'),pose,limits),'请核对最终位姿和停稳状态，尚未确认回到起点')
    return '已回到实验起点并停稳，请核对使能后手动开始实验'


def operate(root,args):
    runs=root/'runs'
    runs.mkdir(exist_ok=True)
    with (runs/'.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        cfg,_,_=batch(root)
        task=args.task
        scene=cfg['scenarios'][task]
        require(not cfg['test'] and digest(scene)==args.scene,'实验起点或配置已变化，请重新打开窗口')
        cat=catalog_for(cfg,task)
        reset=args.action=='reset'
        nav=start_navigation('live',cat,args.runtime_socket,args.confirm_live,record_only=reset)
        if reset:
            remember_start(root,task,nav,cat,reset=True)
            return dict(message='已保存当前位姿和出发观察')
        pose=scene['start']
        require(pose is not None,'尚未设置实验起点')
        saved=preplanning_navigation(cfg,task,cat).snapshot()
        require(saved.get('origin_pose')==pose and saved.get('origin_frame_id')==cat.value['frame_id'],
                '起点与原始观察或地图不符，请重设起点')
        # Closing the GUI pipe also cancels an outstanding return.
        def cancelled():
            return bool(select.select([sys.stdin],[],[],0)[0])
        return dict(message=return_to_start(nav,cat,pose,cfg['limits'],cancelled,cfg['budget']['seconds']))
