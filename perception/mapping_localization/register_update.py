"""Register the selected mapping interval using fixed-map localization settings."""
import argparse
import json
import math
import os
from pathlib import Path

import yaml

from .configuration import algorithm_config, REPLAY_GRAVITY_DEG
from .results import file_fingerprint, map_fingerprint
from .runtime import registered_bag_rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mapping-run', type=Path, required=True)
    parser.add_argument('--map', type=Path, required=True)
    parser.add_argument('--coverage')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--gpu')
    seed = parser.add_mutually_exclusive_group(required=True)
    seed.add_argument('--pose-file')
    seed.add_argument('--pose', type=float, nargs=6)
    args = parser.parse_args()
    if args.gpu is not None:
        os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu
    source = json.loads((args.mapping_run/'run.json').read_text())
    bag = Path(source['bag'])
    if (not source['success'] or source['mode'] != 'mapping' or
            file_fingerprint(bag) != source['playback']['bag_fingerprint']):
        raise ValueError('Expected the original bag of a completed mapping run')
    start, duration = source['start'], source['duration']
    binding = map_fingerprint(args.map)
    config, _ = algorithm_config(mode='localization', map_directory=args.map, bag=bag,
                                 start=start, coverage=args.coverage, pose=args.pose, pose_file=args.pose_file)
    # Match the fixed-map bag replay gate in runtime.__main__.
    config['roll']['coverageGate']['maxGravity'] = math.radians(REPLAY_GRAVITY_DEG)
    args.out.mkdir(parents=True, exist_ok=False)
    path = args.out/'algorithm.yaml'
    path.write_text(yaml.safe_dump(config))
    counts = dict(scans=0, associated=0)
    with (args.out/'localization.jsonl').open('x') as log:
        for row in registered_bag_rows(path, str(bag), start=start, duration=duration):
            row['clock_domain'] = 'recorded_bag_offline'
            log.write(json.dumps(row, allow_nan=False)+'\n')
            counts['scans'] += 1
            counts['associated'] += int(row['has_map_pose'])
            if counts['scans'] % 500 == 0:
                print(counts, flush=True)
    if not counts['associated'] or map_fingerprint(args.map) != binding:
        raise ValueError('No successful localization or parent map changed')
    run = dict(success=True, source='bag', mode='localization', bag=str(bag), map=str(args.map.resolve()),
               start=start, duration=duration, algorithm_parameters=config, counts=counts,
               playback=dict(bag_fingerprint=source['playback']['bag_fingerprint'], map_fingerprint=binding,
                             records='localization.jsonl', start_offset_s=start))
    (args.out/'run.json').write_text(json.dumps(run, allow_nan=False, indent=2)+'\n')
    print(counts)


if __name__ == '__main__':
    main()
