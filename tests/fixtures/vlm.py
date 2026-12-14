"""Visual annotations, model requests and trajectory samples."""

import hashlib
import io
import json
import shutil
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from decision.vlm import vlm_api_common as common
from decision.vlm.annotation.rules import digest, dumps
from decision.vlm.annotation.store import initialize_labels, initialize_observations
from decision.vlm.t1.schema import groups_schema


def fixture(path):
    db = initialize_observations(path)
    db.execute('INSERT INTO sources VALUES(?,?,?)', ('source', '室内事件', dumps(dict(root_group='recording', frame_id='rslidar'))))
    image = Image.new('RGB', (640, 480), '#809cad')
    raw = io.BytesIO()
    image.save(raw, format='PNG')
    cloud = io.BytesIO()
    np.save(cloud, np.array([[2., .5, 0., 8.], [3., -.3, 1., 10.]], dtype='<f4'), allow_pickle=False)
    for i in range(31):
        people = [dict(key='track:'+key, eligible=True, box=[2.+j, float(j), 0., .7, .7, 1.7, 0., .9],
                       rgb_box=[50.+200*j, 50., 150.+200*j, 350.], kind='track', observed=True, confirmed=True)
                  for j, key in enumerate(('A', 'B'))]
        metadata = dict(people=people, image_size=[640, 480], has_rgb=True, fingerprint=digest(['frame', i]),
                        timestamp_source='sensor', clock_domain='bag', sensor_frame='rslidar', health='valid',
                        model_scan_binding=dict(kind='full_height_single_scan',stamp_ns=1700000000000000000+i*100000000,
                            sensor_frame='rslidar',perception_input_fingerprint='synthetic-'+str(i),
                            sha256=hashlib.sha256(cloud.getvalue()).hexdigest()))
        db.execute('INSERT INTO frames VALUES(?,?,?,?,?,?,?,?,?)',
                   ('source/'+str(i), 'source', i, 1700000000000000000+i*100000000, i/10,
                    dumps(metadata), raw.getvalue(), raw.getvalue(), cloud.getvalue()))
    db.execute('INSERT INTO meta VALUES(?,?)', ('asset_identity', dumps('asset-fixture')))
    db.execute('UPDATE meta SET value=? WHERE key=?', ('true', 'complete'))
    db.commit()
    db.close()
    initialize_labels(path)


class AnnotationCase(unittest.TestCase):
    """Build the synthetic project once and isolate all edits per test."""
    @classmethod
    def setUpClass(cls):
        directory = tempfile.TemporaryDirectory()
        cls.addClassCleanup(directory.cleanup)
        cls.template = Path(directory.name) / 'project'
        fixture(cls.template)

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.project = shutil.copytree(self.template, self.root / 'project')


def request_fixture(directory):
    directory.mkdir()
    images=[]
    for i in range(3):
        path=directory/('image_%d.png'%i)
        Image.new('RGB',(8,8),(20*i,60,90)).save(path)
        images.append(path)
    fields=dict(v=[0,1],dt=[-1,-.5,0],ts={},e=[-5,15,-10,10],o=[],d=[])
    case=dict(paths=images,model=dict(fields=fields,response_schema=groups_schema(fields['v']),
              user_prompt=json.dumps(fields,separators=(',',':'))))
    return common.make_body('Identify social groups.',case,max_tokens=128)


def entry(index, x=0., yaw=0., state='observed'):
    c,s=np.cos(yaw),np.sin(yaw)
    matrix=np.array([[c,-s,0,x],[s,c,0,0],[0,0,1,0],[0,0,0,1]],dtype=float)
    stamp=1000+index*.1
    row=dict(stamp_s=stamp,pose_stamp_s=stamp,health='valid',pose_health='valid',pose_source='localization',
             world_from_lidar=matrix.tolist(),sequence_id='bag',session_id='people',generation=0,
             clock_domain='sim',frame_id='odom',detection_frame_id='rslidar',input_fingerprint=str(index),
             localization_binding=dict(session_id='local',generation=0,frame_id='odom',source='roll_fast_lio'),
             tracks=[dict(track_id='person',lifecycle_generation=0,confirmed=True,state=state,
                          box=[8.,2.,0.,.7,.7,1.7,0.,.9])])
    return dict(id=str(index),stamp_ns=round(stamp*1e9),result=row)
