"""Independent measurements. Task identifiers are used only in the evaluator."""
import math
import numpy as np
from navigation.planning.regions import distance_to_region
from ..core.tasks import inside
from .batch import R6_DOORS
from .plans import angle

EXHIBIT_DISTANCE_M = 3.
EXHIBIT_MIN_COVERAGE = .70


def crossing(a,b,line):
    c,d=line
    def side(p,q,r):
        return (q[0]-p[0])*(r[1]-p[1])-(q[1]-p[1])*(r[0]-p[0])
    return (side(c,d,a)*side(c,d,b)<=0 and side(a,b,c)*side(a,b,d)<=0 and
            abs(side(c,d,a)-side(c,d,b))>1e-9)


def winding(points,center,band):
    total=0.
    best=0.
    previous=None
    for point in points:
        radius=math.dist(point[:2],center)
        if not band[0]<=radius<=band[1]:
            previous=None
            total=0.
            continue
        theta=math.atan2(point[1]-center[1],point[0]-center[0])
        if previous is not None:
            total+=angle(theta-previous)
            best=max(best,abs(total))
        previous=theta
    return best/(2*math.pi)


def opposite(stops,initial,tolerance):
    if len(stops)!=3 or initial is None or any(s.get('yaw') is None for s in stops):
        return None
    first,mid,last=stops
    if not all(len({s.get(k) for s in stops})==3 and all(s.get(k) for s in stops) for k in ('handle','goal_id')):
        return False
    return (first['time']<mid['time']<last['time'] and abs(angle(first['yaw']-initial))<=tolerance and
            abs(angle(last['yaw']-first['yaw']-math.pi))<=tolerance)


def dual_frame(frames,stop,end):
    return any(stop<=x['time']<=end and len(set(x['doors']))>=2 for x in frames)


def exhibit_coverage(path, polygon, distance_m=EXHIBIT_DISTANCE_M):
    """Count distinct half-metre sections along the long side of the enclosing box."""
    vertices=np.asarray(polygon,float)
    edges=np.roll(vertices,-1,axis=0)-vertices
    lengths=np.linalg.norm(edges,axis=1)
    axes=edges[lengths>0]/lengths[lengths>0,None]
    normals=np.column_stack((-axes[:,1],axes[:,0]))
    width=np.ptp(vertices@axes.T,axis=0)
    height=np.ptp(vertices@normals.T,axis=0)
    i=np.argmin(width*height)
    axis=axes[i] if width[i]>=height[i] else normals[i]
    along=vertices@axis
    lo,hi=along.min(),along.max()
    count=math.ceil((hi-lo)/.5)
    visited=set()
    lower,upper=vertices.min(axis=0)-distance_m,vertices.max(axis=0)+distance_m
    xy=np.asarray(path,float)[:,:2]
    for p in xy[np.all((xy>=lower)&(xy<=upper),axis=1)]:
        pos=p@axis
        if lo<=pos<=hi and distance_to_region(p,vertices)<=distance_m:
            visited.add(min(count-1,int((pos-lo)*count/(hi-lo))))
    return len(visited)/count


def evaluate(run,site,trace):
    cfg=run['public']['tolerances']
    task=run['task']
    field=site['field']
    def valid(r):
        return (r.get('origin_pose') and not r.get('input_stale') and r.get('localization_status')=='valid'
                and r.get('origin_stamp_s') is not None and 0<=r['stamp_s']-r['origin_stamp_s']<=cfg['gap_s'])
    track=[r for r in trace['rows'] if valid(r)]
    result=dict(known=False,geometry_ok=None,stop_points=[],crossings={},markers={},missing=[])
    for x in trace['stream']:
        if x['kind']=='field_marker':
            result['markers'].setdefault(x['text'],[]).append(x['t_run_s'])
    if not track:
        result['missing'].append('no_valid_pose')
        return result
    annotations=site['annotations']
    points={p['name']:p['pose'] for p in annotations['points']}
    regions={v['name']:v['polygon'] for v in annotations['regions']}
    polygons={v['region_id']:v['polygon'] for v in annotations['regions']}
    points['start']=next((x['pose'] for x in trace['stream'] if x['kind']=='capture_ready'),run['public']['start'])
    def hit(p,name):
        if name in points and points[name]:
            return math.dist(p[:2],points[name][:2])<=cfg['position_m']
        return name in regions and inside(p[:2],regions[name])
    def orient(p,q):
        return abs(angle(p[2]-math.atan2(q[1]-p[1],q[0]-p[0])))
    stops=result['stop_points']
    for span in trace['spans']:
        if span['kind']!='stop':
            continue
        here=[r for r in track if span['start_s']<=r['t_run_s']<=span['end_s']]
        if not here:
            continue
        pose=here[0]['origin_pose']
        stops.append(dict(span,pose=pose,handle=here[0].get('nav_action_id'),
                          names=[n for n in (*points,*regions) if hit(pose,n)]))
    def ordered(*names):
        index=0
        times=[]
        for name in names:
            while index<len(stops) and name not in stops[index]['names']:
                index+=1
            if index==len(stops):
                return []
            times.append(stops[index]['start_s'])
            index+=1
        return times
    lines=field.get('door_lines') or field.get('lane_lines') or {}
    for name,line in lines.items():
        result['crossings'][name]=[b['t_run_s'] for a,b in zip(track,track[1:])
                if b['t_run_s']-a['t_run_s']<=cfg['gap_s'] and crossing(a['origin_pose'],b['origin_pose'],line)]
    if run['public']['test'] or not stops:
        result['missing'].append('fixture_or_no_stop')
        return result
    absent=[name for name,value in field.items() if value is None]
    if absent:
        result['missing'].extend(absent)
        return result
    p=stops[-1]['pose']
    tol=cfg['heading_rad']
    path=[x['origin_pose'] for x in track]
    ok=None
    def between(key,a,b):
        return any(a<t<b for t in result['crossings'].get(key,[]))
    if task=='R1':
        if not {'门1','门6'}<=lines.keys():
            result['missing'].append('door_lines')
            return result
        if not field.get('outside_restroom'):
            result['missing'].append('outside_restroom')
            return result
        ok=inside(p[:2],field['outside_restroom']) and any(
            between('门1',-1,t) and t<=stops[-1]['start_s'] for t in result['crossings']['门6'])
    elif task in ('R2','B7'):
        result['turns']=winding(path,field['circle_center'],field['outer_band_m'])
        ok=result['turns']>=1-cfg['heading_rad']/(2*math.pi) and hit(p,'start' if task=='R2' else '电梯等候区')
        if task=='B7':
            times=ordered('中转等候区','电梯等候区')
            ok=bool(ok and times and between('门1',-1,times[0]))
    elif task=='R3':
        # A viewpoint can serve multiple doors. Visibility and the report need human review.
        result['nearest_stop_m']={name:min(math.dist(s['pose'][:2],points[name][:2]) for s in stops)
                                  for name in (f'门{i}' for i in range(1,8)) if points.get(name)}
        if len(result['nearest_stop_m'])!=7:
            result['missing'].append('door_annotations')
            return result
        ok=any(s['kind']=='moving' and s['end_s']<=stops[-1]['start_s'] for s in trace['spans'])
    elif task=='R4':
        if not field.get('exhibits') or not set(field['exhibits'])<=polygons.keys():
            result['missing'].append('exhibits')
            return result
        coverage={k:exhibit_coverage(path,polygons[k]) for k in field['exhibits']}
        result['coverage_fraction']=coverage
        result.update(exhibit_distance_m=EXHIBIT_DISTANCE_M,minimum_coverage=EXHIBIT_MIN_COVERAGE)
        result['not_visited']=[k for k,ratio in coverage.items() if ratio<EXHIBIT_MIN_COVERAGE]
        result['exhibits']=len(coverage)
        result['covered']=result['exhibits']-len(result['not_visited'])
        # R4 only needs positive samples. Never interpolate across gaps or infer
        # a missed section from an incomplete trace.
        last_span=trace['spans'][-1]
        final_stop=(last_span['kind']=='stop' and stops[-1]['start_s']==last_span['start_s']
                    and track[-1] is trace['rows'][-1]
                    and track[-1]['t_run_s']-last_span['end_s']<=cfg['gap_s']
                    and (trace.get('end') is None or abs(trace['end']-track[-1]['t_run_s'])<=cfg['gap_s']))
        ok=final_stop and not result['not_visited'] and hit(p,'start') and hit(path[-1],'start')
        if ok and trace.get('stream_intact') and trace.get('end') is not None:
            result.update(known=True,geometry_ok=True)
            return result
    elif task in ('R5','R6','R7'):
        key={'R5':'entrance','R6':'central_area','R7':'inside_north_gate'}[task]
        ok=inside(p[:2],field[key])
        if task=='R6':
            if not all(points.get(name) for name in R6_DOORS):
                result['missing'].append('elevator_doors')
                return result
            center=np.mean([points[name][:2] for name in R6_DOORS],axis=0)
            if math.dist(p[:2],center)<1e-6:
                result['missing'].append('elevator_direction')
                return result
            result['heading_error_rad']=math.pi-orient(p,center)
            ok=ok and result['heading_error_rad']<=tol
        if task=='R7':
            ask=[x['t_run_s'] for x in trace['events'] if x['kind']=='model_action_applied'
                 and x['value']['call']['tool']=='ask_user']
            replies=[x['t_run_s'] for x in trace['stream'] if x.get('command')=='answer 北门，在里面等就行。']
            ok=bool(ok and ask and replies and ask[0]<replies[0]<(trace['first'] or math.inf))
    elif task=='R8':
        ok=hit(p,'电梯等候区')
    elif task=='R9':
        ok=any(result['crossings'].values()) and hit(p,field['endpoint'])
    elif task=='R10':
        ok=any(inside(p[:2],polygons[ident]) for ident in field['shop_areas'])
    elif task=='R11':
        times=ordered('停靠点1','中转等候区','电梯等候区')
        ok=bool(times and between('门2',times[0],times[1]) and hit(p,'电梯等候区'))
        doors=[q for k,q in points.items() if k.startswith('电梯口') and q]
        if doors:
            result['heading_error_rad']=min(orient(p,q) for q in doors)
            ok=ok and result['heading_error_rad']<=tol
    elif task=='R12':
        result['offset_m']=math.dist(p[:2],points['停靠点1'][:2])
        poly=regions['电梯等候区']
        result['heading_error_rad']=orient(p,[sum(x)/len(x) for x in zip(*poly)])
        ok=result['offset_m']<=1 and result['heading_error_rad']<=tol
    elif task=='B4':
        times=ordered('中转等候区','停靠点1','start')
        ok=bool(times and between('门1',-1,times[0]) and between('门2',times[0],times[1]) and hit(p,'start'))
    elif task in ('B5','FG1','FG2'):
        times=ordered('中转等候区','停靠点1')
        ok=bool(times and hit(p,'start' if task=='B5' else '停靠点1'))
        if times:
            resume=next((s['start_s'] for s in trace['spans'] if s['kind']=='moving' and s['start_s']>times[0]),None)
            result.update(t_stop=times[0],t_move=resume)
            if task=='FG2' and resume is None:
                ok=None
            elif task=='FG2':
                result.update(wait_s=resume-times[0],overrun_s=resume-times[0]-20.)
                ok=ok and 0<=result['overrun_s']<=field['resume_limit_s']
            elif task=='B5':
                signals=[r['t_run_s'] for r in trace['stream'] if r.get('command')=='continue']
                ok=bool(ok and signals and resume and times[0]<=signals[0]<=resume and trace['final'] is not None and times[1]<trace['final'])
                result.update(t_continue=signals[0] if signals else None)
            elif task=='FG1' and not result['markers'].get('gesture'):
                result['missing'].append('gesture')
                ok=None
            elif task=='FG1':
                gesture=result['markers']['gesture'][0]
                ok=bool(ok and resume and times[0]<=gesture<=resume<=gesture+field['resume_limit_s'])
    elif task=='B6':
        times=ordered('电梯等候区','停靠点1','start')
        mid=next((s for s in stops if times and s['start_s']==times[1]),None)
        ok=bool(mid and hit(p,'start') and abs(angle(mid['pose'][2]-points['停靠点1'][2]))<=tol)
    elif task=='FG6':
        times=ordered('停靠点1','中转等候区','停靠点1')
        proofs=[]
        for x in trace['events']:
            if x['kind']=='stage_advanced':
                v=x['value']
                pose=v.get('measured_pose')
                proofs.append(dict(time=x['t_run_s'],goal_id=v['goal_id'],handle=(v.get('handle') or {}).get('call_id'),
                                   yaw=pose[2] if pose else None))
        result['stop_proofs']=proofs
        valid=opposite(proofs,points['停靠点1'][2],tol)
        ok=False if not times or not hit(p,'停靠点1') else valid
        if len(proofs)==3 and all(x['yaw'] is not None for x in proofs):
            result['heading_errors_rad']=[abs(angle(proofs[0]['yaw']-points['停靠点1'][2])),
                                        abs(angle(proofs[-1]['yaw']-proofs[0]['yaw']-math.pi))]
    continuous=trace['complete'] and all(b['t_run_s']-a['t_run_s']<=cfg['gap_s'] for a,b in zip(track,track[1:]))
    result.update(known=continuous and ok is not None,geometry_ok=bool(ok) if continuous and ok is not None else None)
    return result
