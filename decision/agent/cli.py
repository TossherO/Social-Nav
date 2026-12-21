"""Command parsing and workflow selection for the long-horizon Agent."""
import argparse
import json
from pathlib import Path
from . import CONFIG_DIR, ROOT
from .core.model_settings import DEFAULT_MODEL, MODEL_EFFORTS
from .tools.places import Catalog
from .workflows.common import emit, model_options


def main():
    parser = argparse.ArgumentParser(description='单VLM工具循环：仿真、观察及显式开启的实机目标执行')
    sub = parser.add_subparsers(dest='command', required=True)
    p = sub.add_parser('catalog', help='只读查看地点，不读取API凭证')
    p.add_argument('--catalog', help='语义目录，默认使用二楼 Agent 预设')
    p.add_argument('--map-condition', choices=('complete','simple','none'))
    p = sub.add_parser('status', help='只读检查任务，不自动恢复执行')
    p.add_argument('--session', required=True)
    effort_choices = tuple(dict.fromkeys(effort for efforts in MODEL_EFFORTS.values() for effort in efforts))
    workflows = {
        'manual': '人工驾驶，Agent 监督任务进度',
        'execute': '向已明确授权的导航会话提交目标，仍需人工使能',
        'shadow': '用录制观察或运行时会话检查决策，不执行目标',
        'run': '在合成地图中模拟任务',
    }
    for name, description in workflows.items():
        p = sub.add_parser(name, help=description)
        p.add_argument('--instruction', required=name!='manual')
        p.add_argument('--catalog', default=str(CONFIG_DIR/'simulation.json') if name == 'run' else None)
        p.add_argument('--map-condition', choices=('complete','simple','none'), help='地图先验条件；当前仅complete支持目标执行')
        p.add_argument('--output', required=True)
        if name in ('run', 'shadow'):
            p.add_argument('--actions', help='回放工具调用 JSON 数组，不调用外层模型')
        p.add_argument('--max-requests', type=int, default=512)
        p.add_argument('--api-config', default=str(ROOT/'configs/agent_api.local.json'))
        p.add_argument('--model', choices=tuple(MODEL_EFFORTS), default=DEFAULT_MODEL, help='托管模型，默认 %(default)s')
        p.add_argument('--cache-mode',choices=('explicit','implicit'),default='implicit',
                       help='默认隐式缓存；explicit显式标记稳定前缀，不自动降级或重试')
        p.add_argument('--thinking-mode', choices=('planning', *effort_choices), default='planning',
                       help='planning 按任务阶段使用思考强度，也可为全程指定同一强度')
        p.add_argument('--planning-thinking-mode', choices=effort_choices, help='任务要求登记阶段的思考强度')
        p.add_argument('--execution-thinking-mode', choices=effort_choices, help='任务执行阶段的思考强度')
        p.add_argument('--monitor-thinking-mode', choices=effort_choices, help='任务监控与复核阶段的思考强度')
        p.add_argument('--interactive', action='store_true')
        p.add_argument('--no-memory', action='store_true', help='关闭附加证据记忆，仍保留原任务与有界工具历史')
        if name == 'run':
            p.add_argument('--max-s', type=float, default=180)
        elif name == 'shadow':
            group = p.add_mutually_exclusive_group(required=True)
            group.add_argument('--observations')
            group.add_argument('--runtime-socket')
            p.add_argument('--sequences', nargs='+', type=int)
            p.add_argument('--duration', type=float, default=60)
            p.add_argument('--gui-commands', action='store_true', help=argparse.SUPPRESS)
            p.add_argument('--require-bag', action='store_true', help='仅连接不启用底盘的 bag 回放会话')
            p.add_argument('--reuse-session', help='复用历史任务登记，不复用执行进度')
            p.add_argument('--reuse-digest', help=argparse.SUPPRESS)
            p.add_argument('--auto-follow', action='store_true', help='回放定位就绪后自动启动已登记的第一项跟随任务')
            p.add_argument('--auto-follow-single-person',action='store_true',
                           help='回放画面只有一人且具备三维轨迹时直接跟随，多人时由 Agent 选人')
        else:
            p.add_argument('--runtime-socket', required=True)
            p.add_argument('--duration', type=float, default=600)
            p.add_argument('--gui-commands', action='store_true', help=argparse.SUPPRESS)
            p.add_argument('--cross-floor', action='store_true', help='启用跨楼层任务；乘梯时由人工驾驶和操作电梯')
            p.add_argument('--t3-selection',choices=('auto','assisted','manual'),default='auto')
            p.add_argument('--record-bag',action='store_true',help='任务登记后自动录制原始导航传感器话题')
            p.add_argument('--bag-without-rgb',action='store_true',help='自动录包时省略 RGB 图像，保留相机内参')
            p.add_argument('--bag-output-root',default='/home/tl/rosbag',help='自动录包输出根目录')
            history = p.add_mutually_exclusive_group()
            history.add_argument('--reuse-session', help='从只读历史会话复用已登记要求，从第一项重新执行')
            if name == 'execute':
                history.add_argument('--resume-session', help='从未完成的自主执行会话恢复进度')
            p.add_argument('--reuse-digest', help=argparse.SUPPRESS)
    args = parser.parse_args()
    if hasattr(args, 'model'):
        try:
            model_options(args)
        except ValueError as error:
            parser.error(str(error))
    if hasattr(args, 'catalog') and args.catalog is None:
        from . import floor_files
        args.catalog = str(floor_files('floor2')[1])
    if args.command == 'catalog':
        emit(Catalog.for_agent(args.catalog,condition=args.map_condition).prompt())
    elif args.command == 'status':
        import sqlite3
        db = sqlite3.connect(Path(args.session).resolve().as_uri()+'?mode=ro', uri=True)
        try:
            row = db.execute('SELECT value FROM state WHERE id=1').fetchone()
            emit(dict(task=None if row is None else json.loads(row[0]), auto_resume=False,
                      recovery_status='requires_navigation_reconciliation'))
        finally:
            db.close()
    else:
        if not 1 <= args.max_requests <= 4096:
            raise ValueError('Use one to 4096 decision turns')
        if args.command == 'run':
            if args.max_s <= 0:
                raise ValueError('Positive simulation time required')
            from .workflows.run import run_simulation
            run_simulation(args)
        elif args.command == 'shadow':
            from .workflows.shadow import run
            run(args)
        elif args.command == 'execute':
            from .workflows.live import run
            run(args)
        else:
            from .workflows.manual import run
            run(args)


if __name__ == '__main__':
    main()
