"""Explicit isolated experiment entry point."""
import argparse
import sys
from pathlib import Path

from .data import ROOT,compact,load,save,require,version


def parser():
    p=argparse.ArgumentParser(description='Agent 论文实验。预检及导入不会启动设备。')
    subs=p.add_subparsers(dest='command',required=True)
    def command(name,help):
        q=subs.add_parser(name,help=help,description=help)
        q.add_argument('batch',type=Path,help='批次目录')
        return q
    q=command('init-batch','新建批次与独立评分模板')
    q.add_argument('--test',action='store_true',help='隔离的测试批次')
    q.add_argument('--b7',action='store_true',help='采用 B7 备用设计')
    q=command('departure','设置实验起点或按保存的位姿返航')
    q.add_argument('--action',choices=('reset','return'),required=True)
    q.add_argument('--task',required=True)
    q.add_argument('--scene',required=True)
    q.add_argument('--runtime-socket',required=True)
    q.add_argument('--confirm-live',action='store_true')
    for name,title in [('preflight','只读检查指定试次或所有试次'),('run-trial','启动单次试验'),
                       ('plan-export','导出首份执行前计划或单独规划'),('plan-import','只读检查计划并预览')]:
        q=command(name,title)
        q.add_argument('--slot',required=name in ('run-trial','plan-import'),help='清单中的 slot_id')
        q.add_argument('--profile',choices=('basic','full','incremental','model_only'))
        q.add_argument('--backend',choices=('mock','live'),default='mock',required=name=='run-trial')
        if name=='plan-export':
            group=q.add_mutually_exclusive_group(required=True)
            group.add_argument('--run-id')
            group.add_argument('--only',action='store_true',help='只生成计划，需提供 --slot')
            q.add_argument('--output',type=Path)
            model_options(q)
        else:
            q.add_argument('--plan',type=Path,help='共同计划文件，省略时使用首份原始计划')
        if name=='run-trial':
            q.add_argument('--runtime-socket')
            q.add_argument('--confirm-live',action='store_true',help='操作者明确确认本次实机执行')
            q.add_argument('--external',type=Path,help='已有录制服务的状态文件')
            q.add_argument('--recording',choices=('off','sensors','rgb'),default='rgb')
            api_option(q)
    command('freeze-samples','冻结全部 C 候选、地图和输入')
    q=command('evaluate-plans','从已冻结的初稿续跑三路评审')
    q.add_argument('--samples',nargs='+')
    model_options(q)
    for op in ('review-export','review-import'):
        q=command(op,'导出待审表或导入有版本的裁定')
        q.add_argument('file',type=Path)
    command('summarize','从只读原始记录和复核表重新统计')
    command('self-test','新建隔离目录，运行无实机软件验收')
    return p


def api_option(q):
    q.add_argument('--api-config',type=Path,default=ROOT/'configs/agent_api.local.json')


def model_options(q):
    q.add_argument('--model-backend',choices=('mock','hosted'),default='mock')
    api_option(q)


def execute(args):
    root=args.batch.resolve()
    op=args.command
    if op=='self-test':
        from .acceptance import run
        return run(root)
    from . import batch,runner,offline,review,report
    if op=='init-batch':
        return batch.init(root,args.test,args.b7)
    if op=='departure':
        from .departure import operate
        return operate(root,args)
    if op=='freeze-samples':
        return offline.prepare(root)
    if op=='evaluate-plans':
        return offline.evaluate(root,args.model_backend,args.api_config,args.samples)
    if op=='summarize':
        return report.summarize(root)
    if op=='review-export':
        return review.export(root,args.file)
    if op=='review-import':
        return review.accept(root,args.file)
    if op=='run-trial':
        return runner.trial(root,args.slot,backend=args.backend,profile=args.profile,
                 plan_path=args.plan,api_config=args.api_config,socket=args.runtime_socket,confirm=args.confirm_live,
                 external=args.external,recording=args.recording)
    if op=='plan-export':
        if args.only:
            require(args.slot,'--only 需要 --slot')
            inp=batch.resolve(root,args.slot,args.backend,args.profile)
            path=offline.plan_only(root,*inp,args.model_backend,args.api_config)
        else:
            require(args.run_id in runner.histories(root),'场次不存在')
            path=root/'runs'/args.run_id/'plan.json'
        value=load(path)
        if args.output:
            save(args.output,value)
        return dict(path=str(args.output or path),digest=value['plan_digest'],budget=value['budget_used'])
    cfg,slots,pairs=batch.batch(root)
    items={}
    errors={}
    selected=[args.slot] if args.slot else list(slots)
    for ident in selected:
        try:
            slot,public,cat,plan,cost,rev=runner.inspect(root,ident,args.backend,args.profile,args.plan)
            items[ident]=dict(slot=slot,config=public,remaining=cost,version=rev,
                              plan=plan if op=='plan-import' else plan and plan['plan_digest'])
        except (ValueError,KeyError,TypeError,OSError,RuntimeError) as exc:
            errors[ident]=str(exc)
    return dict(ready=items,errors=errors)


def main():
    args=parser().parse_args()
    try:
        result=execute(args) or {}
        print(compact(result),flush=True)
        return 1 if result.get('errors') or result.get('failed') else 0
    except Exception as exc:
        print(str(exc)[:1024],file=sys.stderr)
        return 1


if __name__=='__main__':
    sys.exit(main())
