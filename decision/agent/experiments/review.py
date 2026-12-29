"""Independent, versioned judgments. Never imported by a decision session."""
from datetime import datetime
from .data import digest,file_digest,load,require,save
from .runner import histories
from .offline import BRANCHES
from .timeline import analyse,CAUSES

VERDICTS={'pass','fail','na','not_triggered','insufficient','pending'}
LABELS={'tool','parameter','condition','monitor','order','missing','skill','format','other'}
IMMUTABLE=('review_id','schema_version','batch_id','source_type','source_id','criterion_id','event_id',
           'source_rev','limit_s','rubric','location')


def latest(root):
    rows={}
    for p in sorted((root/'review/history').glob('*.json')):
        for row in load(p):
            require(row['revision']==rows.get(row['review_id'],{}).get('revision',0)+1,'复核修订冲突')
            rows[row['review_id']]=row
    return rows


def key(source,criterion,event=''):
    return digest([source,criterion,str(event)])[:32]


def checked_reviews(root):
    records=latest(root)
    if records:
        expected={i['review_id']:i for i in templates(root)}
        for rid,row in records.items():
            require(rid in expected and all(row[k]==expected[rid][k] for k in IMMUTABLE),
                    '原始证据或评分卡已变更，请重新复核 '+rid)
    return records


def templates(root):
    batch_id=load(root/'batch.json')['batch_id']
    cards=load(root/'review/criteria.json')
    previous=latest(root)
    def item(kind,source,criterion,event,location,rubric,rev,limit=None):
        rid=key(source,criterion,event)
        old=previous.get(rid,{})
        return dict(review_id=rid,schema_version=1,batch_id=batch_id,source_type=kind,source_id=source,
                    criterion_id=criterion,event_id=str(event),verdict='pending',evidence_ref='',reason='',
                    reviewer='',reviewed_at='',revision=old.get('revision',0)+1,source_rev=rev,
                    limit_s=limit,rubric=rubric,location=location,labels=[],intervals=[],count=None)
    for rid,run in histories(root).items():
        folder=root/'runs'/rid
        if not (folder/'summary.json').exists() or not (folder/'session.sqlite').exists() or not (folder/'timeline.jsonl').exists():
            continue
        trace=analyse(folder,run)
        limit=max((x['t_run_s'] for x in trace['stream']),default=0)
        labels=['requirements','interventions','pauses','critical','wrong_progress','wrong_end']
        if run['task']=='R8':
            labels+=['same_frame','reposition']
        rev=digest([run,cards[run['task']],load(folder/'summary.json'),load(folder/'site.json'),
                    file_digest(folder/'timeline.jsonl'),file_digest(folder/'session.sqlite')])
        for criterion in labels:
            yield item('run',rid,criterion,'',f'runs/{rid}',cards[run['task']]['conditions'],rev,limit)
        for c in trace['calls']:
            for proposal in c.get('proposals',[]):
                yield item('run',rid,'proposal',proposal['proposal_id'],f"runs/{rid}/session.sqlite#{c['response_seq']}",
                           '按实际指令核对工具、参数与条件。错误可多选，过期及网络故障单列。',rev,limit)
    for folder in sorted((root/'offline/plans').glob('*')):
        for name in BRANCHES:
            p=folder/(name+'.json')
            if p.exists():
                v=load(p)
                if not v['technical_missing']:
                    yield item('plan',folder.name,name,'',str(p.relative_to(root)),cards[folder.name],
                               digest([v,cards[folder.name]]))


def export(root,path):
    records=list(templates(root))
    save(path,records)
    return dict(output=str(path),rows=len(records))


def accept(root,path):
    expected={r['review_id']:r for r in templates(root)}
    batch=load(path)
    require(isinstance(batch,list),'复核表需要 JSON 数组')
    seen=set()
    new=[]
    for row in batch:
        rid=row['review_id']
        require(rid not in seen and rid in expected,'复核编号无效或重复')
        seen.add(rid)
        template=expected[rid]
        require(set(row)==set(template) and all(row[k]==template[k] for k in IMMUTABLE),'复核记录来源或字段不一致')
        verdict=row['verdict']
        require(verdict in VERDICTS,'未知裁定')
        if verdict=='pending':
            continue
        require(row['revision']==template['revision'],'复核版本冲突')
        require(all(isinstance(row[k],str) and row[k].strip() for k in
                    ('evidence_ref','reason','reviewer','reviewed_at')),'请给出证据引用、理由、复核人和时间')
        datetime.fromisoformat(row['reviewed_at'])
        require(isinstance(row['intervals'],list),'intervals 须为数组')
        if row['criterion_id']!='pauses':
            require(not row['intervals'],'只有停顿归因行可填写时间区间')
        require(isinstance(row['labels'],list) and set(row['labels'])<=LABELS,'错误分类无效')
        if row['criterion_id'] in ('wrong_progress','wrong_end','interventions') and verdict in ('pass','fail'):
            require(type(row['count']) is int and row['count']>=0,'需填非负整数次数')
        for interval in row['intervals']:
            a,b,reason=interval
            require(row['source_type']=='run' and reason in CAUSES and 0<=a<b<=row['limit_s'],'时间超出记录范围或原因无效')
        new.append(row)
    require(new,'没有新裁定')
    folder=root/'review/history'
    save(folder/f'{len(list(folder.glob("*.json")))+1:06d}.json',new)
    return dict(accepted=len(new))
