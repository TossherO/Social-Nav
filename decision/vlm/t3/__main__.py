"""复看 T3 桌边停靠输入。默认离线制图，不发送导航目标。"""
import argparse
import json
from pathlib import Path

from decision.agent.tools.observations import Observation
from navigation.control.vehicle import load_observation_geometry
from perception.environment.scene import SceneInputs
from .direct import API_CONFIG, MAX_HISTORY, prepare_direct, request_direct


def review(scenes, instruction, profile, out, *, execute=False, private_config=None):
    if not 1 <= len(scenes) <= MAX_HISTORY + 1:
        raise ValueError(f'Provide at most {MAX_HISTORY} historical scenes followed by the current scene')
    if any(out.resolve().is_relative_to(path.resolve()) for path in scenes):
        raise ValueError('Output must be outside the source scene directories')
    if out.exists():
        raise FileExistsError(out)
    vehicle = load_observation_geometry(profile)
    views = []
    for index, path in enumerate(scenes):
        scene = SceneInputs.load(path)
        observation = Observation.from_scene(scene, geometry=vehicle)
        views.append(prepare_direct(scene, observation, vehicle, selection_id=f'review-{index}',
                                    task_binding='offline-review', instruction=instruction, history=views))
    out.mkdir(parents=True, exist_ok=False)
    frames = []
    for i, (path, view) in enumerate(zip(scenes, views)):
        filename = f'view_{i}.jpg'
        (out/filename).write_bytes(view.view_jpeg)
        frames.append(dict(image=filename, scene=str(path.resolve()), source=view.source, bounds_xy_m=view.bounds_xy_m))
    current = views[-1]
    summary = dict(instruction=instruction, input_binding=current.input_binding, frames=frames)
    (out/'input.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2)+'\n')
    if execute:
        result = request_direct(current, private_config=private_config or API_CONFIG)
        (out/'response.json').write_text(json.dumps(result, ensure_ascii=False, indent=2)+'\n')
        if result['status'] != 'complete':
            raise RuntimeError(f"T3 request failed: {result.get('reason')}; see {out/'response.json'}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--scene', type=Path, nargs='+', required=True,
                        help='同一任务按时间排序的场景目录，最后一份为当前场景，最多保留两个历史视角')
    parser.add_argument('--instruction', required=True)
    parser.add_argument('--vehicle-profile', type=Path, default=Path('configs/wheelchair_vehicle.yaml'))
    parser.add_argument('--out', type=Path, required=True, help='新建的复看目录')
    parser.add_argument('--execute', action='store_true', help='向托管模型提交一次选点请求')
    parser.add_argument('--api-config', type=Path, help='仅用于 --execute 的私有配置')
    args = parser.parse_args(argv)
    review(args.scene, args.instruction, args.vehicle_profile, args.out,
           execute=args.execute, private_config=args.api_config)


if __name__ == '__main__':
    main()
