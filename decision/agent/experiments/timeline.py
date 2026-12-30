"""Reconstruct request and measured motion intervals without inferring causation from simultaneity."""
import json
import math
import sqlite3
from .data import load, require

CAUSES=('eligible','decision','instruction_wait','observe','yielding','path_or_control','safety','unknown')


def merge(intervals):
    out=[]
    for a,b in sorted(intervals):
        if b<=a:
            continue
        if out and a<=out[-1][1]+1e-9:
            out[-1][1]=max(b,out[-1][1])
        else:
            out.append([a,b])
    return out


def attribution(stops,blocked,eligible,exclusions):
    """Only where stopped, ready to drive and blocked by a decision. Remove any overlapping independent cause."""
    chunks=merge((max(a,x,m),min(b,y,n)) for a,b in stops for x,y in blocked for m,n in eligible)
    for x,y in merge(exclusions):
        chunks=merge(i for a,b in chunks for i in ((a,min(b,x)),(max(a,y),b)))
    return chunks


def duration(intervals):
    return sum((b-a for a,b in merge(intervals)),0.)


def motion(rows,cfg):
    spans=[]
    pending=state=start=last=previous=None
    def push(kind,a,b):
        if a is not None and b>a:
            spans.append(dict(kind=kind,start_s=a,end_s=b))
    for row in rows:
        t=row['t_run_s']
        v=row.get('velocity')
        stamp=row.get('stop_measurement_stamp_s')
        valid=(v is not None and len(v)>=2 and all(type(x) in (int,float) and math.isfinite(x) for x in v)
               and not row.get('input_stale') and row.get('localization_status')=='valid'
               and stamp is not None and row.get('stamp_s') is not None and 0<=row['stamp_s']-stamp<=cfg['gap_s'])
        if previous is not None and (not valid or stamp<previous or stamp-previous>cfg['gap_s'] or t-last>cfg['gap_s']):
            push(state or 'unknown',start,last)
            if valid:
                push('unknown',last,t)
            state=pending=start=previous=None
        if not valid:
            if last is not None:
                push('unknown',last,t)
            last=t
            continue
        if previous is None and last is not None and start is None and t>last and (not spans or spans[-1]['end_s']<t):
            push('unknown',last,t)
        if previous==stamp:
            continue
        if state is None and start is None:
            start=t
        last,previous=t,stamp
        speed=math.hypot(*v[:-1])
        omega=abs(v[-1])
        observed=('moving' if speed>=cfg['moving_m_s'] or omega>=cfg['moving_rad_s'] else
                  'stop' if speed<=cfg['stop_m_s'] and omega<=cfg['stop_rad_s'] else state)
        if observed==state:
            pending=None
        elif not pending or pending[0]!=observed:
            pending=(observed,t,stamp)
        elif stamp-pending[2]+1e-8>=cfg['hold_s']:
            push(state or 'unknown',start,pending[1])
            state,start,pending=observed,pending[1],None
    push(state or 'unknown',start,last)
    return spans


def read_stream(folder):
    records=[]
    path=folder/'timeline.jsonl'
    if not path.is_file():
        return []
    with path.open(encoding='utf8') as f:
        for line in f:
            try:
                records.append(json.loads(line))
            except ValueError:
                records.append(dict(kind='truncated',t_run_s=records[-1]['t_run_s'] if records else 0))
    return records


def actions(folder,stream):
    marks={r['db_seq']:r['t_run_s'] for r in stream if r['kind']=='db'}
    begin=next((r for r in stream if r['kind']=='segment_started'),{})
    origin=begin.get('clock_origin_s') if begin.get('clock')=='perf_counter' else None
    calls={}
    events=[]
    db=folder/'session.sqlite'
    if not db.is_file():
        return [],[]
    conn=sqlite3.connect(db.resolve().as_uri()+'?mode=ro',uri=True)
    indexes={}
    try:
        for seq,kind,raw in conn.execute('select seq,kind,value from events order by seq'):
            value=json.loads(raw)
            t=marks.get(seq)
            timing=value.get('timing',{}) if isinstance(value,dict) else {}
            cid=value.get('call_id') or timing.get('call_id') if isinstance(value,dict) else None
            if kind=='api_request':
                idx=timing.get('request_index')
                images=[]
                for msg in value.get('request',{}).get('messages',[]):
                    for part in msg.get('content') or [] if isinstance(msg.get('content'),list) else ():
                        if part.get('type')=='image_url':
                            images.append(part['image_url'].get('session_image_sha256'))
                calls[cid]=dict(attempt_id=cid,request_index=idx,api_seq=seq,phase=value.get('decision_phase'),
                                image_refs=images,observation_id=value.get('observation_id'),sent=False)
                indexes[idx]=cid
            elif kind in ('api_response','api_failure','model_result_consumed','model_tool_processed'):
                item=calls.get(cid) or calls.get(indexes.get(value.get('request_index')))
                if item is None:
                    continue
                if timing.get('transport_started_s') is not None:
                    item['sent']=True
                if origin is not None:
                    for key,out in [('submitted_s','start_s'),('transport_started_s','sent_s'),
                                    ('transport_complete_s','received_s'),('consumed_s','consumed_s'),
                                    ('tool_processing_finished_s','processed_s')]:
                        if timing.get(key) is not None:
                            item[out]=timing[key]-origin
                if kind=='model_result_consumed':
                    item.update(valid_context=value['valid_context'],consumed_seq=seq)
                    if origin is None:
                        item.update(start_s=t,sent_s=t,received_s=t,consumed_s=t)
                if kind=='api_response':
                    item['response_seq']=seq
                    item['model']=value.get('returned_model')
                    item['usage']=value.get('usage')
                    item['proposals']=[dict(proposal_id=f"{cid}-{i}",tool_call_id=x.get('id'),
                                               tool=x.get('function',{})) for i,x in enumerate(value.get('tool_calls',[]))]
                if kind=='api_failure':
                    item['failure']=value.get('error_type')
            elif kind in ('model_action_applied','tool_arguments_rejected','model_result_discarded'):
                if kind=='model_action_applied':
                    result=value['result']
                    value=dict(call=value['call'],request_index=value.get('request_index'),status=result['status'],reason=result.get('reason'),
                               layer=result.get('layer'),nav_action_id=(result.get('handle') or {}).get('call_id'))
                item=calls.get(indexes.get(value.get('request_index')))
                if item:
                    value.update(attempt_id=item['attempt_id'],proposal_id=item['attempt_id']+'-0')
                events.append(dict(event_id=seq,kind=kind,t_run_s=t,value=value))
            elif kind in ('plan_accepted','stage_entered','stage_advanced','stage_clock_started','task_monitor_event',
                          'navigation_blocked','navigation_completed','scheduled_query','timed_review_due','end_requested',
                          'operator_command','model_retry_scheduled','navigation_cancel_confirmed','monitor_triggered',
                          'task_monitor_trigger','tool_intent','model_failed','awaiting_final_stop'):
                events.append(dict(event_id=seq,kind=kind,t_run_s=t,value=value))
    finally:
        conn.close()
    return list(calls.values()),events


def analyse(folder,run):
    stream=read_stream(folder)
    cfg=run['public']['tolerances']
    calls,events=actions(folder,stream)
    rows=[r for r in stream if r['kind']=='motion']
    spans=motion(rows,cfg)
    start=next((r['t_run_s'] for r in stream if r['kind']=='instruction_received'),None)
    end=next((r['t_run_s'] for r in stream if r['kind']=='agent_terminal'),None)
    ready=next((r['t_run_s'] for r in stream if r['kind']=='execution_ready'),None)
    moving=[s for s in spans if s['kind']=='moving']
    stops=[s for s in spans if s['kind']=='stop']
    first=moving[0]['start_s'] if moving else None
    last=moving[-1]['end_s'] if moving else None
    final=stops[-1]['start_s'] if stops and stops[-1]==spans[-1] else None
    if last is not None and final is not None and final<last:
        final=None
    total=None if start is None or end is None or final is None else max(end,final)-start
    summary=load(folder/'summary.json') if (folder/'summary.json').is_file() else {}
    audit=summary.get('stream',{})
    intact=bool(rows and spans
                  and not any(r['kind']=='truncated' for r in stream)
                  and not audit.get('drops') and not audit.get('failure') and audit.get('closed',True)
                  and len(stream)==audit.get('samples',len(stream)))
    complete=intact and not any(s['kind']=='unknown' for s in spans)
    for c in calls:
        for key,out in [('sent_s','send_side'),('received_s','proposal_side')]:
            c[out]=('unknown' if c.get(key) is None or first is None and not complete else
                    'before' if first is None or c[key]<first else 'after')
    return dict(stream=stream,stream_intact=intact,rows=rows,calls=calls,events=events,spans=spans,start=start,end=end,ready=ready,
                first=first,last=last,final=final,total=total,complete=complete)
