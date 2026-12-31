"""Optional bounded RGB preparation and explicit nonexecuting runtime client."""
import base64
import copy
from dataclasses import replace
from pathlib import Path
import queue
import threading
import time
from urllib.parse import urlsplit
import numpy as np
from runtime.export import drain_worker
from runtime.metrics import trace_slow
from runtime.transport import exchange_request
from interfaces.runtime import AGENT_IMAGE_MAX_BYTES, rgb_age_s
from ..tools.observations import Observation


def navigation_ros_master(navigation):
    """Read the live sensor connection from the selected navigation session."""
    uri = getattr(navigation, 'ros_master_uri', None)
    if isinstance(uri, str) and not any(c.isspace() for c in uri):
        try:
            master = urlsplit(uri)
            if (master.scheme == 'http' and master.hostname and master.username is None and
                    master.password is None and master.path in ('', '/') and not master.query and
                    not master.fragment and master.port != 0):
                return uri
        except ValueError:
            pass
    raise ValueError('导航会话未提供有效的 ROS master 地址，请检查来源导航会话')


def follow_observation(scene,pixels,association,geometry,camera_info,*,image_metadata=None,
                       bound_candidates=None,reid_observation=None,vlm_observation=None,fast_png=False):
    """Expose the exact frame and associations already prepared by the T2 worker."""
    from decision.vlm.t2.target import candidates,raw_candidates
    from ..tools.sensors import sensor_context
    image=association['image_input'] if association is not None else image_metadata
    stamp_ns=image['rgb_stamp_ns']
    stamp=stamp_ns/1_000_000_000
    frame=image.get('camera_frame',image.get('rgb_frame'))
    people=scene.record['people'].get('data') or {}
    if bound_candidates is not None:
        detected=bound_candidates
    elif association is None:
        detected=raw_candidates(scene,pixels,stamp,rgb_stamp_ns=stamp_ns)
    else:
        if association['perception_input_fingerprint']!=people.get('input_fingerprint'):
            raise ValueError('T2 associations do not refer to this scene')
        detected=candidates(scene,pixels,stamp,association['detections'],association['result'],
                            detector=dict(identity=association['detector_identity']),rgb_stamp_ns=stamp_ns)
        if detected['rgb_pixel_sha256']!=image['raw_rgb_sha256']:
            raise ValueError('T2 associations do not refer to these RGB pixels')
    source=dict(kind='t2_window_current_rgb')
    if reid_observation is not None:
        source['reid']=reid_observation
    if vlm_observation is not None:
        source['vlm']=vlm_observation
    return Observation.from_scene(scene,geometry=geometry,
        rgb=dict(pixels=pixels,stamp_s=stamp,stamp_ns=stamp_ns,frame_id=frame,source=source),
        sensors=sensor_context(geometry,camera_info,rgb_shape=pixels.shape,rgb_frame=frame,rgb_stamp=stamp,rgb_stamp_ns=stamp_ns),
        include_local_grid=True,follow_candidates=detected,fast_png=fast_png)


class FollowAgentFrame:
    """One owned RGB frame and its sealed T2 inputs, encoded only on demand."""
    def __init__(self,scene,pixels,association,geometry,camera_info,*,image_metadata=None,
                 bound_candidates=None,reid_observation=None,vlm_observation=None,metrics=None):
        if not pixels.flags.owndata:
            raise ValueError('Agent follow RGB needs its own storage')
        pixels.setflags(write=False)
        image = association['image_input'] if association is not None else image_metadata
        record = scene.record
        stamp_ns = image['rgb_stamp_ns']
        if type(stamp_ns) is not int or not 0 <= rgb_age_s(
                record['as_of'],stamp_ns/1_000_000_000,record.get('stamp_ns'),stamp_ns) <= .15:
            raise ValueError('Agent follow RGB is missing or stale')
        self.source = dict(observation_id=record['observation_id'],stamp_s=record['as_of'],
            stamp_ns=record.get('stamp_ns'),clock_domain=record['clock_domain'],
            scene_binding=record['input_fingerprint'],
            local_identity=[record[k] for k in ('session_id','generation','frame_id')],
            map_binding={k:copy.deepcopy(record['prior'].get(k)) for k in
                ('valid','map_id','map_frame','map_revision','association_session','association_generation')},
            rgb_stamp_ns=stamp_ns,rgb_stamp_s=stamp_ns/1_000_000_000,
            rgb_frame=image.get('camera_frame',image.get('rgb_frame')))
        # The sealed scene arrays are shared, but verification's mutable
        # navigation cache belongs to this reader.
        self.scene = replace(scene,_navigation_checks={})
        self.pixels,self.geometry = pixels,geometry
        if bound_candidates is not None:
            association = dict(image_input=image)
        self.association,self.camera_info = copy.deepcopy(association),copy.deepcopy(camera_info)
        self.image_metadata = copy.deepcopy(image_metadata)
        self.bound_candidates = copy.deepcopy(bound_candidates)
        self.reid_observation = copy.deepcopy(reid_observation)
        self.vlm_observation = copy.deepcopy(vlm_observation)
        self.metrics = metrics
        self.lock = threading.Lock()
        self.encoded = None

    def materialize(self):
        with self.lock:
            if self.encoded is None:
                started=time.monotonic()
                result=follow_observation(self.scene,self.pixels,self.association,self.geometry,self.camera_info,
                    image_metadata=self.image_metadata,bound_candidates=self.bound_candidates,
                    reid_observation=self.reid_observation,vlm_observation=self.vlm_observation,fast_png=True)
                if len(result.image) > AGENT_IMAGE_MAX_BYTES:
                    raise ValueError('Agent follow observation exceeds IPC budget')
                encoded=base64.b64encode(result.image).decode('ascii')
                self.encoded=(result.record,encoded)
                if self.metrics is not None:
                    self.metrics.trace('agent_follow_frame_materialized',measurement_stamp_s=self.source['stamp_s'],
                        rgb_stamp_ns=self.source['rgb_stamp_ns'],scene_binding=self.source['scene_binding'],
                        elapsed_s=time.monotonic()-started,png_bytes=len(result.image))
            return self.encoded


class ObservationWorker:
    def __init__(self, publish, *, metrics=None, geometry=None, seating=None):
        self.publish, self.metrics, self.geometry = publish, metrics, geometry
        self.queue = queue.Queue(1)
        self.next_stamp = -float('inf')
        self.identity = None
        self.error = None
        self.dropped = 0
        self.last_drop = None
        self.last_published_stamp_s = None
        self.closed = False
        self.seating=seating
        self.observation_lock=threading.Lock()
        self.observation_epoch=0
        self.thread = threading.Thread(target=self._work, name='agent-observation', daemon=True)
        self.thread.start()

    def submit(self, scene, pixels, rgb_stamp, rgb_frame, camera_info=None, rgb_stamp_ns=None, *, clock=None):
        identity = [scene.record[k] for k in ('session_id', 'generation', 'frame_id')]
        stamp = scene.record['as_of']
        epoch = self.observation_epoch
        if self.closed or self.queue.full() or identity == self.identity and stamp < self.next_stamp:
            return False
        if (pixels is None or rgb_stamp is None or
                not 0 <= rgb_age_s(stamp,rgb_stamp,scene.record.get('stamp_ns'),rgb_stamp_ns) <= .15):
            return False
        # Producer slots are released after submit. The sealed scene retains its CPU safety grid.
        image = np.array(pixels, dtype=np.uint8, copy=True)
        if self.metrics:
            self.metrics.transfer('host_copy', image.nbytes, 'agent_rgb_observation')
        with self.observation_lock:
            if epoch != self.observation_epoch:return False
            self.queue.put_nowait((scene, image, rgb_stamp, rgb_frame, copy.deepcopy(camera_info), rgb_stamp_ns,clock,epoch))
            self.next_stamp, self.identity = stamp+1., identity
        return True

    def invalidate_observations(self, reason):
        with self.observation_lock:
            self.observation_epoch+=1
            self.next_stamp=-float('inf')
            if self.seating is not None:self.seating.invalidate_observations(reason)

    def _work(self):
        from ..tools.sensors import sensor_context
        while True:
            item = self.queue.get()
            if item is None:
                return
            scene, image, stamp, frame, camera_info, stamp_ns,clock,epoch = item
            try:
                with trace_slow(self.metrics, 'agent_observation'):
                    sensors = sensor_context(self.geometry,camera_info,rgb_shape=image.shape,rgb_frame=frame,rgb_stamp=stamp,rgb_stamp_ns=stamp_ns)
                    observation = Observation.from_scene(scene, geometry=self.geometry, rgb=dict(pixels=image, stamp_s=stamp, stamp_ns=stamp_ns, frame_id=frame,
                        source=dict(kind='runtime_shared_host_rgb_copy', observation_id=scene.record['observation_id'])), sensors=sensors,
                        include_local_grid=True, fast_png=True)
                if len(observation.image) > AGENT_IMAGE_MAX_BYTES:
                    self._drop('image_exceeds_ipc_budget')
                    continue
                with trace_slow(self.metrics, 'agent_publish'), self.observation_lock:
                    if epoch!=self.observation_epoch:continue
                    if self.seating is not None:
                        self.seating.observe(scene,observation,clock)
                    self.publish(observation.record, observation.image)
                    self.last_published_stamp_s = scene.record['as_of']
                    self.error = None
            except Exception as error:
                self._drop(type(error).__name__)

    def _drop(self, reason):
        self.error = self.last_drop = reason
        self.dropped += 1
        if self.metrics is not None:
            self.metrics.event('agent_observation_dropped_' + reason)

    def close(self):
        self.closed = True
        drain_worker(self.thread, self.queue, timeout=3.)
        return dict(error=self.error, dropped=self.dropped, last_drop=self.last_drop,
                    last_published_stamp_s=self.last_published_stamp_s)


SEATING_COMMANDS = frozenset(('agent_seating_operator', 'agent_seating_select', 'agent_seating_cancel',
                              'agent_seating_recheck', 'agent_seating_reselect'))


class RuntimeClient:
    follow_channel = 'shadow'
    state_scope = 'shadow_recommendation_not_execution'
    def __init__(self, path):
        self.path = Path(path)
        self._last_observation = None

    def exchange(self, kind, value):
        if kind not in SEATING_COMMANDS and kind not in ('agent_state', 'goal', 'cancel','follow_start','follow_finish','follow_cancel','follow_lost'):
            raise ValueError('Agent runtime client cannot issue override or safety-management commands')
        if kind.startswith('follow_'):
            wire_kind = 'agent_'+self.follow_channel+'_'+kind
        elif kind in ('goal','cancel'):
            wire_kind = 'agent_shadow_'+kind
        else:
            wire_kind = kind
        result = exchange_request(self.path,wire_kind,value,timeout=2.5 if kind=='agent_seating_recheck' else .5)
        if result.get('executable') is not False or result.get('execution_feedback') is True:
            raise ValueError('Agent client only supports a nonexecuting shadow runtime')
        return result

    def snapshot(self, *, with_image=False, follow_call_id=None, with_follow_candidates=False, warm_follow=False):
        value=dict(with_image=with_image)
        cached = self._last_observation
        if not with_image and cached and cached.get('input_fingerprint'):
            value['known_observation'] = cached['input_fingerprint']
        if warm_follow:value['warm_follow']=True
        if follow_call_id is not None:value['follow_call_id']=follow_call_id
        if with_follow_candidates:value['with_follow_candidates']=True
        result = self.exchange('agent_state', value)
        if result.get('scope') != self.state_scope:
            raise ValueError('Unexpected runtime scope')
        if 'unchanged_observation' in result:
            if ('known_observation' not in value or result.pop('unchanged_observation') != value['known_observation']
                    or result.get('observation') is not None):
                raise ValueError('Unexpected Agent observation reuse')
            result['observation'] = copy.deepcopy(cached)
        else:
            self._last_observation = copy.deepcopy(result.get('observation'))
        return result

    def save_follow_reference(self, reference):
        result = exchange_request(self.path, 'agent_follow_reference_save', dict(reference=reference), timeout=.5)
        if result.get('accepted') is not True:
            raise ValueError(result.get('error', 'Follow visual reference was not saved by runtime'))
        if (result.get('reference_id') != reference['reference_id'] or
                result.get('executable') is True or result.get('execution_feedback') is True or
                type(result.get('reusable')) is not bool):
            raise ValueError('Follow visual reference acknowledgement is invalid')
        return result['reusable']

    @staticmethod
    def observation(value):
        record, image = value.get('observation'), value.get('image_base64')
        if record is None or record['rgb']['status'] == 'valid' and image is None:
            return None
        return Observation(copy.deepcopy(record), None if image is None else base64.b64decode(image, validate=True)).verify()

    @staticmethod
    def local_grid(value):
        record = value.get('observation')
        return None if record is None else Observation.local_grid_from_record(record)


class LiveRuntimeClient(RuntimeClient):
    """Explicit live intent channel; it cannot arm or manage safety."""
    state_scope = 'live_observation'

    def session_status(self):
        return exchange_request(self.path,'session_status',{},timeout=.5)

    def release_idle_execution(self, *, arm_revision, map_binding):
        """The local floor handoff may disarm an idle runtime before retiring it."""
        result=exchange_request(self.path,'agent_live_release_idle',
                                dict(arm_revision=arm_revision,map_binding=map_binding),timeout=.5)
        if result.get('accepted') is not True or result.get('execution_feedback') is not False:
            raise ValueError(result.get('error','Idle execution release was not accepted'))

    def exchange(self, kind, value):
        if kind not in SEATING_COMMANDS and kind not in ('agent_state', 'goal', 'cancel', 'hold','replan_hold','retarget','cancel_owned','follow_start','follow_finish','follow_cancel','follow_lost','follow_takeover','follow_resume'):
            raise ValueError('Live Agent cannot arm or manage safety')
        if kind == 'agent_state':
            wire_kind = 'agent_live_state'
        elif kind in SEATING_COMMANDS:
            wire_kind = kind
        else:
            wire_kind = 'agent_live_'+kind
        result = exchange_request(self.path,wire_kind,value,timeout=2.5 if kind=='agent_seating_recheck' else .5)
        if result.get('accepted') is False and kind not in SEATING_COMMANDS:
            from ..tools.navigation import IntentRejected
            raise IntentRejected(result.get('error', 'Live intent rejected'))
        if result.get('execution_feedback') is True:
            raise ValueError('IPC acknowledgements are not execution evidence')
        return result

class ManualRuntimeClient(RuntimeClient):
    """Observation and display-only follow channel."""
    follow_channel = 'manual'
    def exchange(self, kind, value):
        if kind not in SEATING_COMMANDS and kind not in ('agent_state','follow_start','follow_cancel','follow_finish','follow_lost'):
            raise ValueError('Manual Agent client is read-only')
        return super().exchange(kind,value)

    def require_observation_only(self):
        status=exchange_request(self.path,'session_status',{},timeout=.5)
        if status.get('live') is not True or status.get('hardware_enabled') is not False:
            raise ValueError('Manual Agent requires a live observation session without chassis output')
        return status
