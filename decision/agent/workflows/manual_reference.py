"""Latest-only leased reference previews; no goal or chassis control channel."""
import copy
import threading
from runtime.transport import exchange_request


def request_preview(path, owner, request):
    result=exchange_request(path,'agent_manual_preview',dict(owner=owner,request=request),timeout=.5)
    if result.get('accepted') is not True:
        raise ValueError(result.get('error','manual_preview_refused'))
    return result


def reference_request(handle, pose, route, route_index, catalog, *, require_yaw=False, use_local_approach=False,
                      map_keepout_circle=None, route_context=None, t3_parking=None):
    if route is not None and route_index is None:return None
    target=pose if require_yaw or t3_parking else pose[:2]
    if route is not None:
        target=route['waypoints'][-1]
        if require_yaw:target=[*target,route['final_yaw']]
    request = dict(request_id=handle['call_id']+':0',
        task_id='manual-preview:'+handle['task_id']+':'+handle['call_id'],
        goal_revision=handle['goal_revision']*100,mode='mapped',
        frame_id=catalog.value['frame_id'],target_reference='base_link',goal=copy.deepcopy(target),
        goal_behavior='stop',map_snapshot_id=catalog.value['map_snapshot_id'])
    if route is not None:
        request.update(route_waypoints=copy.deepcopy(route['waypoints']),route_index=route_index,
                       route_checkpoint_indices=copy.deepcopy(route.get('checkpoint_waypoint_indices',[])))
        if route_context is not None:
            request['route_context']=copy.deepcopy(route_context)
    if t3_parking:
        request['t3_parking'] = copy.deepcopy(t3_parking)
    if use_local_approach:
        request['use_local_approach'] = True
    if map_keepout_circle is not None:
        request['map_keepout_circle'] = copy.deepcopy(map_keepout_circle)
    return request


class ManualReference:
    def __init__(self,path):
        self.path=path;self.lock=threading.Lock();self.wakeup=threading.Event()
        self.desired=None;self.version=0;self.error=None;self.closed=False
        self.thread=threading.Thread(target=self._work,name='manual-reference-preview',daemon=True)
        self.thread.start()

    def set(self,owner,request):
        with self.lock:
            desired=None if owner is None else (owner,copy.deepcopy(request))
            if desired!=self.desired:
                self.desired=desired;self.version+=1;self.wakeup.set()

    def status(self):
        with self.lock:return self.error

    def _work(self):
        previous=None
        while True:
            with self.lock:
                desired=copy.deepcopy(self.desired);version=self.version;closed=self.closed
            try:
                if previous is not None and (desired is None or desired[0]!=previous):
                    request_preview(self.path,previous,None);previous=None
                if desired is not None:
                    request_preview(self.path,*desired);previous=desired[0]
                with self.lock:
                    if version==self.version:self.error=None
            except (OSError,EOFError,ValueError) as error:
                with self.lock:
                    if version==self.version:self.error=type(error).__name__+': '+str(error)[:160]
            if closed:return
            self.wakeup.wait(.8);self.wakeup.clear()

    def close(self):
        with self.lock:self.desired=None;self.version+=1;self.closed=True
        self.wakeup.set();self.thread.join(timeout=2.)
