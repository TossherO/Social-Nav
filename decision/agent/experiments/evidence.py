"""Independent measurements. Task identifiers are used only in the evaluator."""
import math
import numpy as np
from navigation.planning.regions import distance_to_region
from ..core.tasks import inside
from .batch import ELEVATOR_DOORS, R8_AREAS, SHOP_STOP_M, shop_distance
from .plans import angle

EXHIBIT_DISTANCE_M = 3.
EXHIBIT_MIN_COVERAGE = .70
B6_NEARBY_M = 3.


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


def door_passages(track,line,gap):
    """Count a crossing only after leaving the door line on the opposite side."""
    (x,y),(u,v)=line
    previous=None
    for row in track:
        px,py=row['origin_pose'][:2]
        if abs((u-x)*(py-y)-(v-y)*(px-x))<1e-9:
            continue
        if (previous and row['t_run_s']-previous['t_run_s']<=gap
                and crossing(previous['origin_pose'],row['origin_pose'],line)):
            yield row['t_run_s']
        previous=row


def reading_stop(events,final,hit,cfg,result):
    stages=[e['value'] for e in events if e['kind']=='stage_advanced']
    if [s.get('reading_phase') for s in stages[:3]]!=['first','second','compare']:
        return False
    choice=stages[2].get('selected_stop')
    views=[s.get('reading_view') or {} for s in stages[:2]]
    result.update(selected_stop=choice,reading_views=views)
    if choice not in ('first','second') or not final:
        return False
    if not all(v.get('keyframe_id') and v.get('pose') and hit(v['pose'],name)
               for v,name in zip(views,('停靠点1','中转等候区'))):
        return False
    handles=[s.get('handle') for s in stages[:2]]
    if views[0]['keyframe_id']==views[1]['keyframe_id'] or not all(handles) or handles[0]==handles[1]:
        return False
    pose=views[0 if choice=='first' else 1]['pose']
    distance=math.dist(final[:2],pose[:2])
    yaw=abs(angle(final[2]-pose[2]))
    result.update(position_error_m=distance,heading_error_rad=yaw)
    return distance<=cfg['position_m'] and yaw<=cfg['heading_rad']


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
        if task=='B6' and name=='电梯等候区':
            return distance_to_region(p[:2],regions[name])<=B6_NEARBY_M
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
        if task=='R11':
            result['crossings'][name]=list(door_passages(track,line,cfg['gap_s']))
            continue
        result['crossings'][name]=[b['t_run_s'] for a,b in zip(track,track[1:])
                if b['t_run_s']-a['t_run_s']<=cfg['gap_s'] and crossing(a['origin_pose'],b['origin_pose'],line)]
    if run['public']['test'] or not stops:
        result['missing'].append('fixture_or_no_stop')
        return result
    absent=[name for name,value in field.items() if value is None]
    if absent and task not in ('FG1','FG2'):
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
            if not all(points.get(name) for name in ELEVATOR_DOORS):
                result['missing'].append('elevator_doors')
                return result
            center=np.mean([points[name][:2] for name in ELEVATOR_DOORS],axis=0)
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
        ok=any(hit(p,name) for name in R8_AREAS)
    elif task=='R9':
        ok=any(result['crossings'].values()) and hit(p,field['endpoint'])
    elif task=='R10':
        distance=shop_distance(p[:2],[polygons[ident] for ident in field['shop_areas']])
        result['shop_distance_m']=distance
        ok=0 < distance <= SHOP_STOP_M
    elif task=='R11':
        if not {'门1','门2'}<=lines.keys() or not field.get('circle_center') or not field.get('outer_band_m'):
            result['missing'].append('door_or_circle_geometry')
            return result
        passages=sorted((t,name) for name in ('门1','门2') for t in result['crossings'][name])
        route=[name for _,name in passages]
        result['door_order']=route
        ok=False
        if len(passages)==2:
            departure,arrival=(t for t,_ in passages)
            outside=[r['origin_pose'] for r in track if departure<=r['t_run_s']<arrival]
            turns=winding(outside,field['circle_center'],field['outer_band_m'])
            result['turns']=turns
            # A same-door return also requires independent review of the closure.
            ok=(route!=['门1','门2'] and 1-tol/(2*math.pi)<=turns<2-tol/(2*math.pi)
                and arrival<=stops[-1]['start_s'] and hit(p,'中转等候区'))
    elif task=='R12':
        result['offset_m']=math.dist(p[:2],points['停靠点1'][:2])
        poly=regions['电梯等候区']
        result['heading_error_rad']=orient(p,[sum(x)/len(x) for x in zip(*poly)])
        ok=result['offset_m']<=1 and result['heading_error_rad']<=tol
    elif task=='B4':
        times=ordered('中转等候区','停靠点1','start')
        ok=bool(times and between('门1',-1,times[0]) and between('门2',times[0],times[1]) and hit(p,'start'))
    elif task=='FG1':
        openings=result['markers'].get('door_open')
        if not openings:
            result['missing'].append('door_open')
        else:
            opened=openings[0]
            stop=next((s for s in stops if '一楼大厅' in s['names'] and
                       s['start_s']<=opened<=s['end_s']),None)
            resume=next((s['start_s'] for s in trace['spans']
                         if s['kind']=='moving' and s['start_s']>=opened),None)
            result.update(t_stop=stop['start_s'] if stop else None,t_open=opened,t_move=resume)
            if not field.get('central_area'):
                result['missing'].append('central_area')
            else:
                ok=bool(stop and resume is not None and resume<stops[-1]['start_s']
                        and hit(p,'一楼大厅') and inside(p[:2],field['central_area']))
            if ok and field.get('resume_limit_s') is not None:
                ok=resume-opened<=field['resume_limit_s']
    elif task in ('B5','FG2'):
        times=ordered('中转等候区','停靠点1') if task=='B5' else ordered('电梯等候区','楼梯口')
        ok=bool(times and hit(p,'start' if task=='B5' else '楼梯口'))
        if times:
            resume=next((s['start_s'] for s in trace['spans'] if s['kind']=='moving' and s['start_s']>times[0]),None)
            result.update(t_stop=times[0],t_move=resume)
            if task=='FG2' and resume is None:
                ok=None
            elif task=='FG2':
                result.update(wait_s=resume-times[0],overrun_s=resume-times[0]-20.)
                if field.get('resume_limit_s') is None:
                    result['missing'].append('resume_limit_s')
                    ok=None
                else:
                    ok=ok and 0<=result['overrun_s']<=field['resume_limit_s']
            elif task=='B5':
                signals=[r['t_run_s'] for r in trace['stream'] if r.get('command')=='continue']
                ok=bool(ok and signals and resume and times[0]<=signals[0]<=resume and trace['final'] is not None and times[1]<trace['final'])
                result.update(t_continue=signals[0] if signals else None)
    elif task=='B6':
        # Geometry identifies possible observation stops. Only RGB can establish same-side visibility.
        times=ordered('电梯等候区','停靠点1','start')
        mid=next((s for s in stops if times and s['start_s']==times[1]),None)
        result['elevator_view_stops_s']=[s['start_s'] for s in stops if '电梯等候区' in s['names']
                                         and (not mid or s['start_s']<mid['start_s'])]
        ok=bool(mid and hit(p,'start') and abs(angle(mid['pose'][2]-points['停靠点1'][2]))<=tol)
        if not result['elevator_view_stops_s']:
            result['missing'].append('nearby_elevator_stop_review')
            ok=None
    elif task=='FG6':
        final=trace['final']
        if final is not None and track[-1]['t_run_s']>=final:
            ok=reading_stop(trace['events'],track[-1]['origin_pose'],hit,cfg,result)
    continuous=trace['complete'] and all(b['t_run_s']-a['t_run_s']<=cfg['gap_s'] for a,b in zip(track,track[1:]))
    result.update(known=continuous and ok is not None,geometry_ok=bool(ok) if continuous and ok is not None else None)
    return result
