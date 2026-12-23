"""Select a bag's starting pose and produce reviewable offline map candidates."""
import argparse
import json
import math
from datetime import datetime
import os
from pathlib import Path
import subprocess

import yaml

from .build_map import add_people_filter_arguments
from .coverage import PriorCoverage, asset_digest, full_map_coverage
from .update_map import add_survey_arguments, survey_policy

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT/'navigation/commissioning/interactive.yaml'


def arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    add_survey_arguments(parser)
    parser.add_argument('--catalog', help='Region catalog for the parent static map')
    parser.add_argument('--bag', required=True, help='Read-only survey bag or directory containing mapping.bag')
    parser.add_argument('--trim-end-s', type=float, default=0., help='Ignore this many seconds at the end of the recording')
    parser.add_argument('--near', nargs=3, type=float, metavar=('X', 'Y', 'YAW_DEG'),
                        help='Refine an approximate first LiDAR pose instead of opening the picker')
    parser.add_argument('--map', help='Complete old ROLL map; defaults to the interactive configuration')
    parser.add_argument('--coverage', help='Coverage bound to the old map; otherwise use configured or automatic full-map coverage')
    static = parser.add_mutually_exclusive_group()
    static.add_argument('--static-map', help='Old static package bound to the ROLL map; defaults to the interactive configuration when --map is omitted')
    static.add_argument('--3d-only', dest='only_3d', action='store_true', help='Produce only the ROLL candidate')
    parser.add_argument('--config', default=str(DEFAULT_CONFIG), help='Interactive configuration used for map, static map and coverage defaults')
    parser.add_argument('--out', help='New run directory under outputs/ or /tmp/; default is timestamped')
    parser.add_argument('--gpu', help='CUDA_VISIBLE_DEVICES selection for mapping and localization')
    add_people_filter_arguments(parser)
    parser.add_argument('--max-voxels', type=int, help='CPU voxel limit for the 3D update; defaults to the static settings')
    args = parser.parse_args(argv)
    if not math.isfinite(args.trim_end_s) or args.trim_end_s < 0 or not all(map(math.isfinite, args.near or [])):
        parser.error('Expected finite pose values and a nonnegative trim time')
    if args.max_voxels is not None:
        from .update_map import _validate_max_voxels
        try:
            _validate_max_voxels(args.max_voxels)
        except ValueError as error:
            parser.error(str(error))
    return args


def _configured_path(value):
    path = Path(value).expanduser()
    return (path if path.is_absolute() else ROOT/path).resolve()


def prepare(args):
    bag = Path(args.bag).expanduser().resolve()
    if bag.is_dir():
        bag = (bag/'mapping.bag').resolve()
    if not bag.is_file() or not bag.stat().st_size:
        raise ValueError('Input bag must be an existing nonempty file')
    config = {}
    if args.map is None:
        config = yaml.safe_load(Path(args.config).expanduser().read_text()) or {}
    map_value = args.map if args.map is not None else config.get('map')
    coverage_value = args.coverage if args.coverage is not None else config.get('coverage')
    static_value = args.static_map if args.static_map is not None else config.get('static_map')
    if not map_value:
        raise ValueError('An old map is required; supply --map or configure one')
    old_map = _configured_path(map_value)
    coverage = _configured_path(coverage_value) if coverage_value else None
    old_static = _configured_path(static_value) if static_value and not args.only_3d else None
    if not (old_map/'COMPLETE').is_file() or not (old_map/'GlobalMap.pcd').is_file():
        raise ValueError('Old map must be a complete ROLL map with GlobalMap.pcd')
    if coverage:
        PriorCoverage.load(coverage, asset_fingerprint=asset_digest(old_map))
    else:
        full_map_coverage(old_map)
    default = ROOT/'outputs/perception'/('local_update_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    requested = Path(args.out).expanduser().absolute() if args.out else default
    if os.path.lexists(requested):
        raise FileExistsError('Refusing an existing output: '+str(requested))
    out = requested.resolve()
    if not any(parent in out.parents for parent in (ROOT/'outputs', Path('/tmp').resolve())):
        raise ValueError('Output must be a new directory beneath project outputs/ or /tmp/')
    if out in bag.parents or out in old_map.parents or old_map in out.parents:
        raise ValueError('Output must not contain the input bag or overlap the old map')
    parent = None
    if old_static is not None:
        from perception.environment.incremental import validate_static_parent
        if out == old_static or out in old_static.parents or old_static in out.parents:
            raise ValueError('Output must not overlap the old static map')
        parent = validate_static_parent(old_static, old_map)
    catalog = args.catalog or config.get('catalog')
    args.catalog = _configured_path(catalog) if catalog and args.replace_region else None
    survey_policy(parent, args.update_bounds, args.catalog, args.replace_region)
    return bag, old_map, coverage, old_static, out


def refine_start(local, old_map, near):
    """Estimate a seed only. Fixed-map localization must still accept the survey."""
    import numpy as np
    from scipy.spatial import cKDTree
    from scipy.spatial.transform import Rotation
    from perception.environment.scans import read_scans
    from .manual_edit import read_xyzi

    record, scan = next(read_scans(local/'environment/scans.sqlite'))
    keys = np.loadtxt(local/'map/keyframes/poses.txt', ndmin=2)
    if abs(keys[0, 0]-record['stamp_ns']/1e9) > .25:
        raise ValueError('First scan and first keyframe differ; use the interactive picker')
    points = scan['points']
    ranges = np.linalg.norm(points, axis=1)
    points = points[(ranges > 1) & (ranges < 20)][::3]
    x, y, yaw = near
    parent = np.loadtxt(old_map/'keyframes/poses.txt', ndmin=2)
    z = parent[np.argmin(np.linalg.norm(parent[:, 1:3]-[x,y], axis=1)), 3]
    origin = np.array([x,y,z])
    initial = Rotation.from_euler('xyz', [*keys[0, 4:6], math.radians(yaw)])
    position, rotation = origin, initial
    tree = cKDTree(read_xyzi(old_map/'GlobalMap.pcd')[:, :3])
    for step in range(45):
        world = rotation.apply(points)+position
        distances, indices = tree.query(world, distance_upper_bound=.81)
        keep = distances < max(.22, .8-step*.023)
        if keep.sum() < 100:
            raise ValueError('Too few matches; use the interactive picker')
        a, b = world[keep], tree.data[indices[keep]]
        delta = Rotation.align_vectors(b-b.mean(0), a-a.mean(0))[0]
        position = delta.apply(position-a.mean(0))+b.mean(0)
        rotation = delta*rotation
    score = float(np.mean(tree.query(rotation.apply(points)+position)[0] < .25))
    if score < .75 or np.linalg.norm(position-origin) > .8 or (rotation*initial.inv()).magnitude() > math.radians(12):
        raise ValueError('Ambiguous starting pose; rerun without --near and use the interactive picker')
    return dict(near_xy_yaw_deg=near, inlier_fraction_25cm=score, stamp_ns=record['stamp_ns'],
                pose_rpy_xyz=[*rotation.as_euler('xyz'), *position])


def prepare_annotations(config_path, candidate):
    """Carry same-frame annotations into a review directory, never into the active preset."""
    import numpy as np
    from perception.environment.storage import StaticEnvironmentMap
    from .initial_pose import supported_ground_height
    from .results import map_fingerprint

    scene = yaml.safe_load(Path(config_path).read_text())
    if not scene.get('catalog') or not scene.get('initial_pose_hint'):
        return
    parent = _configured_path(scene['map'])
    old = StaticEnvironmentMap(_configured_path(scene['static_map'])).snapshot
    new = StaticEnvironmentMap(candidate/'static_map').snapshot
    catalog = json.loads(_configured_path(scene['catalog']).read_text())
    hint = json.loads(_configured_path(scene['initial_pose_hint']).read_text())
    keys = np.loadtxt(parent/'keyframes/poses.txt', ndmin=2)
    current = np.loadtxt(candidate/'map/keyframes/poses.txt', ndmin=2)
    if (not np.array_equal(keys, current[:len(keys)]) or
            catalog['map_snapshot_id'] != old.metadata['snapshot_id'] or
            catalog['localization_map_id'] != old.metadata['map_id'] or
            catalog['frame_id'] != new.metadata['frame_id'] or
            hint['map']['fingerprint'] != map_fingerprint(parent)):
        raise ValueError('Review parent annotation identities and coordinate frame before transferring')
    ground = supported_ground_height(new, hint['pose']['position_m'][:2])
    if ground['status'] != 'available':
        raise ValueError('Initial height hint needs a new ground reference')
    catalog['incremental_transfer'] = dict(source_map_snapshot_id=catalog['map_snapshot_id'],
                                           source_localization_map_id=catalog['localization_map_id'],
                                           positions_changed=False)
    catalog.update(map_asset=str(candidate/'static_map'), map_snapshot_id=new.metadata['snapshot_id'],
                   localization_map_id=new.metadata['map_id'])
    hint['map'].update(path=str(candidate/'map'), fingerprint=map_fingerprint(candidate/'map'))
    hint['source'].update(ground=ground, static_snapshot_id=new.metadata['snapshot_id'])
    for name, data in [('catalog', catalog), ('initial_pose_hint', hint)]:
        with (candidate/(name+'.json')).open('x') as output:
            json.dump(data, output, ensure_ascii=False, indent=2, allow_nan=False)
            output.write('\n')


def run(args):
    bag, old_map, coverage, old_static, out = prepare(args)
    out.mkdir(parents=True, exist_ok=False)
    seed, local, reference, candidate = (out/'initial_pose.json', out/'local_mapping',
                                         out/'local_reference', out/'candidate')
    print(f'输入 bag：{bag}\n旧地图：{old_map}\n关联区域：{coverage or "自动全图范围"}\n输出目录：{out}', flush=True)
    if old_static is not None:
        print(f'旧静态地图：{old_static}', flush=True)
    gpu = ['--gpu', args.gpu] if args.gpu is not None else []
    scripts = ROOT/'perception/scripts'
    stage = '准备起点初值' if args.near else '人工选择 bag 首帧雷达位姿'
    try:
        print('\n[1/4] '+stage, flush=True)
        if not args.near:
            subprocess.run(['bash', str(scripts/'pick_start.sh'), '--bag', str(bag),
                            '--localization-map', str(old_map), '--out', str(seed)], check=True, cwd=ROOT)
            if not seed.is_file() or seed.is_symlink():
                raise RuntimeError('未保存起点，已取消后续处理。')
        stage = '局部建图'
        print('\n[2/4] '+stage, flush=True)
        # Local updates are registered to an existing map; independently
        # levelling the short local run would impose an unrelated floor frame.
        subprocess.run(['bash', str(scripts/'build_map.sh'), '--pipeline', 'raw', '--bag', str(bag), '--out', str(local),
                        '--people-filter', args.people_filter, '--trim-end-s', str(args.trim_end_s),
                        *(['--detector-python', args.detector_python] if args.detector_python else []),
                        *gpu], check=True, cwd=ROOT)
        stage = '在旧图中定位'
        print('\n[3/4] '+stage, flush=True)
        pose = ['--pose-file', str(seed)]
        if args.near:
            estimate = refine_start(local, old_map, args.near)
            (out/'refined_start.json').write_text(json.dumps(estimate, indent=2)+'\n')
            pose = ['--pose', *map(str, estimate['pose_rpy_xyz'])]
        subprocess.run(['bash', str(scripts/'build_map.sh'), '--register-update', '--mapping-run', str(local),
                        '--map', str(old_map), *pose, *(['--coverage', str(coverage)] if coverage else []),
                        '--out', str(reference), *gpu], check=True, cwd=ROOT)
        stage = '生成候选地图'
        print('\n[4/4] '+stage, flush=True)
        subprocess.run([os.environ.get('SOCIAL_NAV_PYTHON', os.sys.executable), '-B', '-m',
                        'perception.mapping_localization.update_map', '--old-map', str(old_map),
                        '--mapping-run', str(local), '--localization-run', str(reference),
                        *(['--update-bounds', *map(str, args.update_bounds)] if args.update_bounds else []),
                        *(['--catalog', str(args.catalog)] if args.catalog else []),
                        *(v for name in args.replace_region for v in ('--replace-region', name)),
                        *(['--static-map', str(old_static)] if old_static is not None else []),
                        *(['--max-voxels', str(args.max_voxels)] if args.max_voxels is not None else []),
                        '--out', str(candidate)], check=True, cwd=ROOT)
        if old_static and not args.map and not args.static_map:
            stage = '生成同坐标系标注和高度初值草稿'
            prepare_annotations(args.config, candidate)
    except (subprocess.CalledProcessError, OSError, RuntimeError, ValueError) as error:
        raise RuntimeError(f'{stage}未完成；已保留中间结果：{out}。请查看上方错误及相应运行目录。') from error
    print(f'\n候选已生成：{candidate}/map\n查看变化：{candidate}/comparison.png\n'
          f'详细报告：{candidate}/report.json', flush=True)
    if old_static is not None:
        print(f'静态地图候选：{candidate}/static_map\n静态更新报告：{candidate}/static_map/update_report.json', flush=True)
        if (candidate/'catalog.json').is_file():
            print(f'同坐标系标注：{candidate}/catalog.json\n高度初值：{candidate}/initial_pose_hint.json', flush=True)
    print('候选不会自动启用，请先核查配准与变化。', flush=True)
    return candidate


def main(argv=None):
    try:
        run(arguments(argv))
    except (ValueError, OSError, RuntimeError) as error:
        raise SystemExit(str(error)) from error


if __name__ == '__main__':
    main()
