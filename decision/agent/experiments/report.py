"""Read-only evidence joins. Exports are derived, never used by the runtime."""
from collections import Counter
from statistics import mean

from .batch import batch,reviewed_reuse
from .plans import compatible_pose
from .capture import quality
from .data import digest,load,require,save,table,version
from .evidence import evaluate
from .offline import BRANCHES
from .review import checked_reviews,key
from .runner import histories
from .timeline import analyse,attribution,duration


def ratio(n,d):
    return n/d if d else None


def transitions(pairs,correctable=True):
    counts=Counter(('right' if a else 'wrong')+'_'+('right' if b else 'wrong') for a,b in pairs)
    wrong=counts['wrong_right']+counts['wrong_wrong']
    return dict(n=len(pairs),valid=sum(b for a,b in pairs),valid_rate=ratio(sum(b for a,b in pairs),len(pairs)),
                corrected=counts['wrong_right'] if correctable else None,
                correction_rate=ratio(counts['wrong_right'],wrong) if correctable else None,
                damaged=counts['right_wrong'] if correctable else None,
                **{k:counts[k] for k in ('right_right','right_wrong','wrong_right','wrong_wrong')})


def offline_rows(root,reviews):
    rows=[]
    ratings={b:[] for b in BRANCHES}
    common=[]
    frozen=root/'offline/frozen.json'
    archive=load(frozen) if frozen.exists() else None
    subjects=archive['samples'] if archive else load(root/'offline/samples.json')
    if archive:
        require(archive['digest']==digest(subjects),'冻结输入摘要不符')
    for sample in subjects:
        folder=root/'offline/plans'/sample
        draft=load(folder/'draft.json') if (folder/'draft.json').exists() else {}
        if draft:
            require(archive and draft['draft_id']==digest([sample,archive['digest'],
                    {k:v for k,v in draft.items() if k!='draft_id'}]),'初稿来源不符')
        decisions=[]
        for b in BRANCHES:
            path=folder/(b+'.json')
            v=load(path) if path.exists() else {}
            require(not v or (v['draft_id']==draft.get('draft_id') and v['branch']==b),'初稿或分支不一致')
            review=reviews.get(key(sample,b),{})
            if v and not v['requested']:
                require(v['calls']==0 and v['proposal']==draft['proposal'],'未调用分支改写了初稿')
            missing='not_collected' if not v else 'technical_missing' if v['technical_missing'] else None
            if missing:
                verdict=None
            elif v['proposal'] is None:
                verdict=False
            else:
                verdict={'pass':True,'fail':False}.get(review.get('verdict'))
            decisions.append(verdict)
            row=dict(sample_id=sample,branch=b,draft_id=v.get('draft_id'),valid=verdict,requested=v.get('requested'),
                     calls=v.get('calls'),labels=review.get('labels'),evidence_ref=str(path.relative_to(root)),
                     missing_reason=missing or ('pending' if verdict is None else None),
                     draft_path=str((folder/'draft.json').relative_to(root)),initial_calls=draft.get('calls'),
                     accepted=v.get('diagnosis',{}).get('accepted'),proposal_digest=digest(v.get('proposal')) if v else None)
            rows.append(row)
        for r in rows[-3:]:
            r['initial_valid']=decisions[0]
        if all(x is not None for x in decisions):
            common.append(sample)
            for b,success in zip(BRANCHES,decisions):
                ratings[b].append((decisions[0],success))
    stats=[]
    for b in BRANCHES:
        group=[x for x in rows if x['branch']==b and x['sample_id'] in common]
        stats.append(dict(branch=b,planned=36,logical_additional=sum(bool(x['requested']) for x in group),
                          actual_additional=sum(x['calls'] for x in group),mean_additional_calls=mean(x['calls'] for x in group) if group else None,
                          **transitions(ratings[b],b!='direct')))
    return rows,stats


def run_row(root,run,reviews,output):
    rid=run['run_id']
    folder=root/'runs'/rid
    row=dict(run_id=rid,profile=run['profile'],slot_id=run['slot_id'],task=run['task'],
             status='incomplete',success=None,evidence_ref='runs/'+rid)
    if not (folder/'summary.json').exists() or not (folder/'timeline.jsonl').exists():
        return row
    summary=load(folder/'summary.json')
    trace=analyse(folder,run)
    site=load(folder/'site.json')
    facts=evaluate(run,site,trace)
    def review(which,event=''):
        return reviews.get(key(rid,which,event),{})
    errors=Counter()
    for c in trace['calls']:
        for proposal in c.get('proposals',[]):
            verdict=review('proposal',proposal['proposal_id'])
            if verdict.get('verdict')=='fail':
                errors[c['proposal_side']]+=1
            elif verdict.get('verdict')!='pass':
                errors['pending']+=1
    if run['plan_source']=='shared':
        plan=run['plan_digest']
    else:
        plan=load(folder/'plan.json')['plan_digest'] if (folder/'plan.json').exists() else None
    intervention=review('interventions').get('count')
    end_errors=review('wrong_end').get('count')
    progress=review('wrong_progress').get('count')
    human=review('requirements').get('verdict')
    success=None
    visual=review('same_frame').get('verdict') if run['task']=='R8' else 'pass'
    if (summary.get('status') in ('failed','cancelled','partial') or
            summary.get('exit_reason') in ('simulation_time_limit','wall_time_limit') or
            human=='fail' or visual=='fail' or intervention or end_errors or facts['geometry_ok'] is False):
        success=False
    elif (human=='pass' and visual=='pass' and intervention==0 and end_errors==0 and facts['geometry_ok'] is True
          and summary.get('status')=='succeeded' and trace['final'] is not None and trace['total'] is not None):
        success=trace['total']<=run['remaining']['seconds']
    tagged=review('pauses')
    tags=tagged.get('intervals',[])
    first,last=trace['first'],trace['last']
    stops=[(max(first,s['start_s']),min(last,s['end_s'])) for s in trace['spans']
           if s['kind']=='stop' and first is not None and last is not None]
    pauses=[(a,b) for a,b,c in tags if c=='decision']
    exclude=[(a,b) for a,b,c in tags if c not in ('decision','eligible')]
    eligible=[(a,b) for a,b,c in tags if c=='eligible']
    actual=attribution(stops,pauses,eligible,exclude)
    known=trace['complete'] and tagged.get('verdict') in ('pass','fail') and (not pauses or bool(eligible)) and not any(x[2]=='unknown' for x in tags)
    timings=[(c['start_s'],c.get('processed_s',c.get('consumed_s',c.get('received_s')))) for c in trace['calls']
             if c.get('start_s') is not None and (c.get('consumed_s') is not None or c.get('received_s') is not None)]
    early=attribution([(trace['start'],first or trace['end'])],timings,timings,exclude) if (
        trace['start'] is not None and trace['end'] is not None) else []
    opportunity=review('critical').get('verdict','pending')
    if run['task']=='B5' and facts.get('t_continue') is not None:
        facts['instruction_wait_s']=facts['t_continue']-facts['t_stop']
    if facts.get('t_stop') is not None:
        for event in trace['events']:
            t=event['t_run_s']
            if t is None or t<facts['t_stop']:
                continue
            kind=event['kind']
            if kind=='stage_clock_started':
                facts.setdefault('t_monitor',t)
            elif kind in ('timed_review_due','scheduled_query'):
                facts.setdefault('t_due',t)
            elif kind=='model_action_applied' and event['value']['status']=='accepted':
                facts.setdefault('t_decide',t)
    row.update(status=summary['status'],exit=summary.get('exit_reason'),success=success,critical=opportunity,
               wrong_progress=progress,wrong_end=end_errors,interventions=intervention,plan_digest=plan,
               calls=sum(c['sent'] for c in trace['calls']),before_calls=sum(c['sent'] and c['send_side']=='before' for c in trace['calls']),
               after_calls=sum(c['sent'] and c['send_side']=='after' for c in trace['calls']),
               before_errors=errors['before'] if not errors['pending'] else None,
               after_errors=errors['after'] if not errors['pending'] else None,unknown_errors=errors['unknown'],
               confirmed_errors=errors['before']+errors['after']+errors['unknown'],
               pending_proposals=errors['pending'],
               geometry=facts['geometry_ok'],same_frame=review('same_frame').get('verdict'),
               reposition=review('reposition').get('verdict'),total_s=trace['total'],first_motion_s=first,
               final_stop_s=trace['final'],timeline_complete=trace['complete'],early_decision_s=duration(early) if trace['complete'] else None,
               pauses=len(actual) if known else None,pause_s=duration(actual) if known else None,
               executed_s=max(trace['end'],trace['final'])-trace['ready'] if trace['ready'] is not None and trace['total'] is not None else None,
               missing_reason='pending_or_missing_evidence' if success is None else None)
    for typ,values in [('trajectory',trace['rows']),('requests',trace['calls']),('decisions',trace['events']),
                       ('intervals',trace['spans']+[dict(kind=c,start_s=a,end_s=b) for a,b,c in tags]+[
                           dict(kind='decision_stop',start_s=a,end_s=b) for a,b in actual]),
                       ('markers',[x for x in trace['stream'] if x['kind'] not in ('motion','db')])]:
        output[typ].extend(dict(run_id=rid,**v) for v in values)
    output['evidence'].append(dict(run_id=rid,**facts,lines=site['field'].get('door_lines')))
    return row


def group_summary(rows):
    valid={r['pair_id'] for r in rows if r['paired'] and r.get('success') is True}
    timed={p for p in valid if sum(r['pair_id']==p and r.get('success') is True and r.get('total_s') is not None
                                and r.get('timeline_complete') for r in rows)==2}
    result=[]
    for role in ('full','control'):
        group=[r for r in rows if r['role']==role]
        actual=[r for r in group if r.get('run_id')]
        verdict=[r for r in actual if r.get('success') is not None]
        common=[r for r in group if r['pair_id'] in timed]
        def average(field):
            values=[r[field] for r in common if r.get(field) is not None]
            return mean(values) if len(values)==len(common) and values else None
        counts={}
        for name in ('calls','before_calls','after_calls','before_errors','after_errors','interventions',
                     'wrong_progress','wrong_end','pending_proposals'):
            numbers=[r[name] for r in actual if r.get(name) is not None]
            counts[name]=sum(numbers) if numbers else None
            counts[name+'_n']=len(numbers)
        result.append(dict(role=role,planned=len(group),attempted=len(actual),judged=len(verdict),
                           success=sum(r['success'] for r in verdict),common_timed_pairs=len(common),
                           total_s=average('total_s'),before_s=average('early_decision_s'),
                           decision_stops=average('pauses'),decision_stop_s=average('pause_s'),
                           opportunities=sum(r.get('critical') in ('pass','fail') for r in group),
                           handled=sum(r.get('critical')=='pass' for r in group),**counts))
    return result


def summarize(root):
    cfg,slots,pairs=batch(root)
    reviews=checked_reviews(root)
    all_runs=histories(root)
    selected={}
    inclusion=root/'review/inclusion.json'
    overrides=load(inclusion) if inclusion.is_file() else {}
    previous={rid for rid,run in all_runs.items()
              if run['public'].get('start_revision')!=cfg['scenarios'][run['task']].get('start_revision')}
    for slot,rid in list(overrides.items()):
        require(rid in all_runs and all_runs[rid]['slot_id']==slot,'无效场次引用')
        if rid in previous:
            del overrides[slot]
    output={name:[] for name in ('trajectory','requests','decisions','intervals','markers','evidence')}
    attempts=[]
    for rid,r in all_runs.items():
        require(rid==r['run_id'] and r['slot_id'] in slots,'场次身份错误')
        require(all(r[k]==v for k,v in slots[r['slot_id']].items()) and r['public']['test']==cfg['test'],
                '运行记录的策略、顺序或批次类型已改变')
        eligible=r['backend']==('mock' if cfg['test'] else 'live') and rid not in previous
        include=eligible and (overrides.get(r['slot_id'])==rid if r['slot_id'] in overrides else
                              r['slot_id'] not in selected)
        if include:
            selected[r['slot_id']]=rid
        attempts.append(dict(run_id=rid,slot_id=r['slot_id'],backend=r['backend'],included=include,
                             started=r['started_wall_s'],
                             exclusion=None if include else 'previous_start' if rid in previous else 'other_attempt'))
    require(all(selected.get(k)==v for k,v in overrides.items()),'无效场次引用')
    rows={rid:run_row(root,all_runs[rid],reviews,output) for rid in selected.values()}
    files={'R':'main','B':'planning','FG':'management'}
    groups={v:[] for v in files.values()}
    issues=[]
    pair_index=[]
    for pair in pairs:
        left,right=(selected.get(pair[role]) for role in ('full','control'))
        reason=None
        reviewed=bool(left and right and pair['comparison']=='FG'
                      and all_runs[right].get('plan_source_id')==left
                      and reviewed_reuse(root,all_runs[left],pair['control'],
                                         all_runs[right]['version']['agent'],rows[left].get('plan_digest')))
        if not (left and right):
            reason='missing_side'
        elif left==right or all_runs[left]['public']!=all_runs[right]['public'] or (
                not reviewed and all_runs[left]['version']!=all_runs[right]['version']):
            reason='config_mismatch'
        elif any(rows[r]['status']=='incomplete' for r in (left,right)):
            reason='unfinished_attempt'
        elif not compatible_pose(load(root/'runs'/left/'summary.json').get('actual_start'),
                                 load(root/'runs'/right/'summary.json').get('actual_start'),
                                 all_runs[left]['public']['tolerances']):
            reason='start_mismatch'
        elif pair['comparison']=='FG' and (not rows[left].get('plan_digest') or
                rows[left]['plan_digest']!=rows[right].get('plan_digest')):
            reason='plan_mismatch'
        if reason:
            issues.append(dict(pair=pair['pair_id'],reason=reason))
        for role in ('full','control'):
            rid=selected.get(pair[role])
            ref=dict(pair_id=pair['pair_id'],comparison=pair['comparison'],role=role,slot_id=pair[role],
                     run_id=rid,paired=reason is None,pair_reason=reason,reviewed_reuse=reviewed)
            pair_index.append(ref)
            groups[files[pair['comparison']]].append(dict(rows.get(rid,dict(status='not_collected')),**ref))
    crows,cstats=offline_rows(root,reviews)
    stats={name:group_summary(values) for name,values in groups.items()}
    stats['plan_check']=cstats
    uses=Counter(r['run_id'] for r in pair_index if r['run_id'])
    quality_rows=[dict(run_id=k,**quality(root/'runs'/k)) for k in all_runs]
    source=version()['agent']
    revision=digest([cfg,attempts,groups,output,crows,reviews,quality_rows,stats,source])
    target=root/'exports'/revision
    results=target/'results'
    summary=dict(test=cfg['test'],batch_id=cfg['batch_id'],attempts=len(attempts),included=len(rows),
                 analysis_rev=source,units=dict(time='s',distance='m',angle='rad'),
                 slots=len(slots),valid_pairs=len(pairs)-len(issues),issues=issues,
                 roles=len(pair_index),reused=[k for k,n in uses.items() if n>1],
                 c_observed=sum(bool(r['draft_id']) for r in crows),c_expected=len(crows),
                 revision=revision,output=str(target.relative_to(root)),pending=sum(
                     r.get('success') is None for r in rows.values()))
    if not (target/'complete.json').exists():
        for name,values in dict(groups,**output,plan_check=crows,plan_transitions=cstats).items():
            table(results/(name+'.csv'),values)
        for name,values in stats.items():
            table(results/'summary'/(name+'.csv'),values)
        table(results/'reviews.csv',reviews.values(),('review_id','source_id','criterion_id','verdict'))
        table(results/'plan_errors.csv',[dict(sample_id=r['sample_id'],branch=r['branch'],label=label,
                  evidence_ref=r['evidence_ref']) for r in crows for label in r.get('labels') or []],
                  ('sample_id','branch','label','evidence_ref'))
        for name in ('trajectory','requests','markers','intervals','decisions','evidence'):
            for pair in ('R11','B1'):
                ids={r['run_id']:r['role'] for r in pair_index if r['pair_id']==pair and r['run_id']}
                table(results/'figures'/(pair+'_'+name+'.csv'),
                      [dict(role=ids[r['run_id']],**r) for r in output[name] if r['run_id'] in ids])
        for name,values in [('runs',attempts),('pairs',pair_index),('quality',quality_rows),
                            ('effective_config',list(all_runs.values()))]:
            table(target/'manifest'/(name+'.csv'),values)
        save(results/'audit.json',summary,replace=True)
        save(target/'complete.json',summary)
    save(root/'latest.json',summary,replace=True)
    return summary
