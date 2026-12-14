"""Optional bounded planning evidence; retains sealed observations, never waits on disk."""
import json
from pathlib import Path
import queue
import threading

from .export import drain_worker


class PlanningRecorder:
    def __init__(self,directory,*,metrics=None):
        self.directory=Path(directory);self.directory.mkdir(parents=True,exist_ok=False)
        self.metrics=metrics;self.queue=queue.Queue(8);self.error=None
        self.safety_dropped=0
        self.written=self.dropped=0
        self.scene_count=self.query_count=self.reply_count=0
        self.next_capture=float('-inf');self.worker=threading.Thread(target=self._work,name='planning-record',daemon=True)
        self.worker.start()

    def submit_safety_scene(self, scene):
        """Keep the sealed CPU input, including maps published between DWA cycles."""
        if self.error:return
        try:self.queue.put_nowait(('safety_scene',scene))
        except queue.Full:self.safety_dropped+=1

    def submit(self,packet,scene,device,reference,trajectory,job,reply,*,dt,timing,capture_required=False,
               preview_reference=None):
        if self.error:return False
        periodic=scene is not None and packet['stamp_s']>=self.next_capture
        capture=scene is not None and (periodic or capture_required)
        item=(packet,scene,device if capture else None,reference,trajectory,job,reply,dt,dict(timing),capture,preview_reference)
        try:self.queue.put_nowait(item)
        except queue.Full:self.dropped+=1;return False
        if periodic:self.next_capture=packet['stamp_s']+.5
        return True

    def _save_scene(self,scene):
        name=scene.record['input_fingerprint']
        # Only the recorder thread writes this new directory. Its files are
        # the index, so long runs need no growing in-memory collection of IDs.
        path = self.directory/'scenes'/name
        if not path.is_dir():
            scene.save(path)
            self.scene_count += 1
        return name

    def _json(self,path,value):
        path.parent.mkdir(parents=True,exist_ok=True)
        with path.open('x') as stream:json.dump(value,stream,allow_nan=False,separators=(',',':'))

    def _work(self):
        stream=None
        try:
            with (self.directory/'cycles.jsonl').open('x') as output, (self.directory/'safety_grids.jsonl').open('x') as grids:
                while True:
                    item=self.queue.get()
                    if item is None:return
                    if len(item)==2 and item[0]=='safety_scene':
                        scene=item[1]
                        binding=self._save_scene(scene)
                        geometry=scene.record['geometry']
                        grids.write(json.dumps(dict(as_of=scene.record['as_of'],saved_scene=binding,
                            grid_layer_binding=geometry['layer_binding'],grid_snapshot_id=geometry['snapshot_id']))+'\n')
                        grids.flush()
                        continue
                    packet,scene,device,reference,trajectory,job,reply,dt,timing,capture,preview_reference=item
                    row=dict(sequence_id=packet['sequence_id'],stamp_s=packet['stamp_s'],dt=dt,
                        packet_binding=packet['packet_binding'],scene_binding=packet.get('scene_binding'),
                        reference_binding=None if reference is None else reference['binding'],
                        trajectory=trajectory,timing=timing,saved_scene=None)
                    if preview_reference is not None:
                        row['manual_preview_reference_binding']=preview_reference['binding']
                    for envelope in (reference,preview_reference):
                        if envelope is not None:
                            path = self.directory/'references'/(envelope['binding']+'.json')
                            if not path.is_file():
                                self._json(path,envelope)
                    if capture:
                        name=self._save_scene(scene);row['saved_scene']=name
                        if device is not None:
                            if device.metadata['snapshot_id']!=scene.geometry.metadata['snapshot_id']:
                                raise ValueError('Planning record device/scene mismatch')
                            path=self.directory/'scenes'/name/'display_layers.npz'
                            if not path.exists():
                                import torch
                                if stream is None:stream=torch.cuda.Stream(device=next(iter(device._layers.values())).device)
                                with torch.cuda.stream(stream):
                                    grid=device.materialize(consumer='planning_record',metrics=self.metrics)
                                grid.save(path)
                    query_path = self.directory/'queries'/(str(job['job_id'])+'.json') if job is not None else None
                    if query_path is not None and not query_path.is_file():
                        name=self._save_scene(job['scene'])
                        fields={k:job[k] for k in ('job_id','epoch','request','now','clock_rate','sent_mono')}
                        fields.update((key,job[key]) for key in ('start_motion','fresh_route',
                            'verified_reference_cursor','people_detour','rolling') if key in job)
                        self._json(query_path,dict(fields,scene_binding=name))
                        self.query_count += 1
                    reply_path = self.directory/'replies'/(str(reply[0]['job_id'])+'.json') if reply is not None else None
                    if reply_path is not None and not reply_path.is_file():
                        original,response=reply;name=self._save_scene(original['scene'])
                        self._json(reply_path,dict(response,scene_binding=name))
                        self.reply_count += 1
                    output.write(json.dumps(row,allow_nan=False,separators=(',',':'))+'\n');self.written+=1
        except Exception as error:self.error=type(error).__name__+': '+str(error)

    def close(self):
        drain_worker(self.worker, self.queue)
        return dict(written=self.written,dropped=self.dropped,scenes=self.scene_count,queries=self.query_count,
            replies=self.reply_count,safety_scenes_dropped=self.safety_dropped,error=self.error,
            complete=self.error is None and self.dropped==0 and self.safety_dropped==0)
