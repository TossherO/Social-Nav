"""Render from saved arrays and command frames. No planner, GPU, ROS or model required."""

from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


COLORS = ('#176ab7', '#8250b1', '#00836d', '#c36623')
NAMES = {'baseline': 'Static DWA', 'prediction': 'Predictive DWA',
         'transit': 'Transit', 'interaction': 'Interaction'}
PALETTE = dict(zip(NAMES, COLORS))
W, H = 720, 476
SCALE = 49


def load_case(path, algorithms):
    scene = read(path / 'scene.json')
    methods = algorithms or scene['algorithms']
    if len(set(methods)) != len(methods) or not set(methods) <= set(scene['algorithms']):
        raise ValueError(f'Invalid comparison for {path}')
    runs = []
    for method in methods:
        report = read(path / f'{method}.json')
        if report['scenario'] != scene['case']['name'] or report['algorithm'] != method:
            raise ValueError('Mismatched scene and method')
        with np.load(path / f'{method}.npz', allow_pickle=False) as arrays:
            data = dict(arrays)
        if not np.isclose(data['time_s'][-1], report['duration_s']):
            raise ValueError('Mismatched trace and summary')
        runs.append((report, data))
    return scene, runs


def bgr(s):
    return tuple(bytes.fromhex(s[1:])[::-1])


def draw_text(im, xy, text, size=.54, color='#20344b', weight=1):
    import cv2
    cv2.putText(im, text, xy, cv2.FONT_HERSHEY_SIMPLEX, size, bgr(color), weight, cv2.LINE_AA)


def point(xy):
    return tuple(np.rint((17., 247.) + np.asarray(xy[:2]) * [SCALE, -SCALE] + [0., 4*SCALE]).astype(int))


def line(im, xy, color, size=2):
    import cv2
    if len(xy) >= 2:
        pts = np.rint((17., 247. + 4*SCALE) + np.asarray(xy)[:, :2] * [SCALE, -SCALE]).astype(np.int32)
        cv2.polylines(im, [pts], False, bgr(color), size, cv2.LINE_AA)


def background(scene, report):
    import cv2
    case = scene['case']
    im = np.full((H, W, 3), 255, dtype=np.uint8)
    cv2.rectangle(im, (17, 51), (703, 443), bgr('#dce3e9'), -1)
    low, high = case['walls']
    cv2.rectangle(im, point((.2, low)), point((case['length']-.2, high)), bgr('#f9fbfd'), -1)
    for x in range(1, 14):
        line(im, [(x, low), (x, high)], '#e8edf2', 1)
    for y in range(int(np.ceil(low)), int(high) + 1):
        line(im, [(.2, y), (case['length']-.2, y)], '#e8edf2', 1)
    for rect in case['blocks']:
        cv2.rectangle(im, point(rect[:2]), point(rect[2:]), bgr('#dce3e9'), -1)
    for xy in (case['start'], case['goal']):
        cv2.circle(im, point(xy), 8, bgr('#37536f'), 2, cv2.LINE_AA)
    cv2.drawMarker(im, point(case['goal']), bgr('#37536f'), cv2.MARKER_CROSS, 26, 2, cv2.LINE_AA)
    name = report['algorithm']
    draw_text(im, (18, 32), NAMES[name], .76, PALETTE[name], 2)
    draw_text(im, (20, 466), '1 m grid     Grey: reference     Gold: DWA     Coral: pedestrians     Dots: no chair',
              .46, '#475970')
    return im


def corridor_plots(im, data, i, duration, color):
    """Use the corridor's wall bands to show how braking and gap evolve."""
    import cv2
    indices = np.r_[np.arange(0, i, 4), i]
    xs = 146 + 534 * data['time_s'][indices] / max(duration, .1)
    for y, label, values, cap, ink in (
        (145, 'Speed (m/s)', data['velocity'][indices, 0], .8, color),
        (400, 'Gap (m)', data['person_gap_m'][indices].min(axis=1), 1.5, '#c44b3e'),
    ):
        draw_text(im, (33, y-22), label, .48)
        draw_text(im, (108, y-46), str(cap), .41)
        draw_text(im, (122, y+4), '0', .41)
        for level in (y, y-50):
            cv2.line(im, (146, level), (680, level), bgr('#abbcca'), 1)
        ys = y - 50 * np.clip(values/cap, 0., 1.)
        xy = np.rint(np.column_stack((xs, ys))).astype(np.int32)
        cv2.polylines(im, [xy], False, bgr(ink), 2, cv2.LINE_AA)
        cv2.circle(im, tuple(xy[-1]), 4, bgr(ink), -1, cv2.LINE_AA)
    draw_text(im, (146, 419), '0 s', .41)
    draw_text(im, (618, 419), f'{duration:.1f} s', .41)


def panel(base, report, data, scene, t, duration):
    import cv2
    im = base.copy()
    times = data['time_s']
    i = min(len(times) - 1, max(0, np.searchsorted(times, t + 1e-7, side='right') - 1))
    end = i == len(times) - 1
    frame = report['frames'][-1 if end else min(int(t*10 + 1e-6), len(report['frames'])-1)]
    f = frame['result']
    color = PALETTE[report['algorithm']]
    if end:
        status = report['outcome']
    elif f['safety_reason']:
        status = 'plan' if f['safety_reason'] == 'planner_unavailable' else 'guard'
    else:
        status = 'moving' if abs(data['velocity'][i, 0]) > .03 else 'waiting'
    gap = max(0., data['person_gap_m'][i].min())
    draw_text(im, (250, 31), f"{times[i]:4.1f} s    {data['velocity'][i,0]:.2f} m/s    gap {gap:.2f} m", .54)
    draw_text(im, (597, 31), status.upper(), .52, '#bf342a' if status == 'contact' else color, 2)
    line(im, f['reference'], '#8092a8')
    line(im, data['pose'][:i+1:4], color, 3)
    line(im, f['proposal'], '#e8ac18', 3)
    if f.get('endpoint') and not end:
        line(im, [*f['endpoint'], f['endpoint'][0]], '#e8ac18', 2)
    for j in range(data['people_xy'].shape[1]):
        for q in data['no_chair_xy'][:i+1:28, j]:
            cv2.circle(im, point(q), 2, bgr('#9aafbb'), -1, cv2.LINE_AA)
        line(im, data['people_xy'][:i+1:4, j], '#e79c92')
    for j, xy in enumerate(data['people_xy'][i]):
        r = round(SCALE * scene['radius_m'])
        cv2.circle(im, point(xy), r, bgr('#db5545'), -1, cv2.LINE_AA)
        x, y = point(xy)
        draw_text(im, (x-5, y+5), str(j+1), .43, '#ffffff', 1)
    pose = data['pose'][i]
    # Rigid transform from the recorded body polygon at the latest control tick.
    a = pose[2] - f['pose'][2]
    c, s = np.cos(a), np.sin(a)
    poly = (np.asarray(f['footprint_world']) - f['pose'][:2]) @ [[c, s], [-s, c]] + pose[:2]
    cv2.fillConvexPoly(im, np.array([point(p) for p in poly], np.int32), bgr(color), cv2.LINE_AA)
    tip = pose[:2] + .6*np.array([np.cos(pose[2]), np.sin(pose[2])])
    cv2.arrowedLine(im, point(pose), point(tip), (255,255,255), 2, cv2.LINE_AA, tipLength=.38)
    if scene['map'] == 'corridor':
        corridor_plots(im, data, i, duration, color)
    if end:
        draw_text(im, (30, 76), f"Min. gap {max(0., report['min_person_gap_m']):.2f} m    Distance {report['path_length_m']:.1f} m", .52)
    return im


def movie(path, scene, runs, speed):
    import av
    import cv2
    cv2.setNumThreads(1)
    cols = min(2, len(runs))
    rows = (len(runs)+cols-1)//cols
    fps = 20
    end = max(r['duration_s'] for r, _ in runs)
    base = [background(scene, r) for r, _ in runs]
    with av.open(str(path), mode='w', options={'movflags': '+faststart'}) as out:
        stream = out.add_stream('libx264', rate=fps)
        stream.width, stream.height = W*cols, H*rows + 48
        stream.pix_fmt = 'yuv420p'
        stream.options = {'preset': 'veryfast', 'crf': '18', 'threads': '2'}
        frame = np.full((stream.height, stream.width, 3), bgr('#132b42'), dtype=np.uint8)
        title = f"{scene['map'].upper()}    /    {scene['case']['title'].replace('_',' ').upper()}     +     Seed {scene['case']['seed']}     +     {speed:g}x"
        draw_text(frame, (18, 32), title, .66, '#ffffff', 1)
        for k in range(int(np.ceil(end*fps/speed)) + fps):
            t = min(end, k*speed/fps)
            for i, (report, data) in enumerate(runs):
                x, y = (i%cols)*W, 48+(i//cols)*H
                frame[y:y+H, x:x+W] = panel(base[i], report, data, scene, t, end)
            for packet in stream.encode(av.VideoFrame.from_ndarray(frame, format='bgr24')):
                out.mux(packet)
        for packet in stream.encode():
            out.mux(packet)


def vector(path, scene, runs):
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    from matplotlib.patches import Rectangle, Polygon

    cols = min(len(runs), 2)
    rows = (len(runs)+cols-1)//cols
    fig, axes = plt.subplots(rows, cols, figsize=(cols*6, rows*3.8), squeeze=False, layout='constrained')
    spec = scene['case']
    for ax in axes.flat[len(runs):]:
        ax.set_visible(False)
    for ax, (r, d) in zip(axes.flat, runs):
        low, high = spec['walls']
        ax.set_facecolor('#dce3e9')
        ax.add_patch(Rectangle((.2, low), spec['length']-.4, high-low, color='white'))
        for x,y,u,v in spec['blocks']:
            ax.add_patch(Rectangle((x, y), u-x, v-y, color='#dce3e9'))
        color = PALETTE[r['algorithm']]
        ax.plot(*d['pose'][:, :2].T, color=color, lw=2.2, label='Chair')
        ax.plot(*spec['goal'][:2], '+', ms=11, color='black')
        for j in range(len(spec['actors'])):
            ax.plot(*d['no_chair_xy'][:, j].T, '--', color='#8999aa', lw=1.4, label=None if j else 'No chair')
            ax.plot(*d['people_xy'][:, j].T, color='#dc584a', lw=1.5, label=None if j else 'Pedestrian')
            ax.add_patch(plt.Circle(d['people_xy'][-1, j], scene['radius_m'], color='#dc584a', alpha=.65))
        ax.add_patch(Polygon(r['frames'][-1]['result']['footprint_world'], color=color, alpha=.72))
        ax.set(xlim=(0, spec['length']), ylim=(0, 8), xlabel='x (m)', ylabel='y (m)', aspect='equal')
        ax.set_title(f"{NAMES[r['algorithm']]}    {r['outcome']} {r['duration_s']:.1f} s    min gap {max(0., r['min_person_gap_m']):.2f} m")
        ax.legend(ncol=3, loc='lower left', fontsize=8)
    fig.savefig(path)
    plt.close(fig)


def render_case(job):
    folder, destination, fmt, methods, speed = job
    scene, runs = load_case(folder, methods)
    path = destination / f'{folder.name}.{fmt}'
    if path.exists():
        raise FileExistsError(path)
    if fmt == 'svg':
        vector(path, scene, runs)
    else:
        movie(path, scene, runs, speed)
    print(path, flush=True)


def html(path, folders, methods, speed):
    if path.exists():
        raise FileExistsError(path)
    cases = []
    for folder in folders:
        scene, runs = load_case(folder, methods)
        compact = []
        for report, data in runs:
            frames = []
            for row in report['frames']:
                f = row['result']
                i = min(len(data['time_s'])-1, np.searchsorted(data['time_s'], row['t'] - 1e-7))
                ref = f['reference']
                conflict = f.get('conflict') or {}
                frames.append(dict(t=round(row['t'], 4), p=f['pose'], v=f['velocity'],
                                   r=ref[::max(1, len(ref)//36)] + ref[-1:],
                                   b=f['footprint_world'], e=f.get('endpoint'), a=f['proposal'],
                                   h=[w['xy'] for w in row['people']],
                                   seen=[w['visible'] for w in row['people']],
                                   f=[w['forecasts'] for w in row['people']],
                                   n=data['no_chair_xy'][i].round(3).tolist(),
                                   g=round(float(data['person_gap_m'][i].min()), 4),
                                   policy=conflict.get('strategy'), reference_state=f.get('reference_state'),
                                   costs={key: round(conflict[key], 3) for key in
                                          ('clearance_risk_cost', 'blind_approach_cost',
                                           'closing_corridor_cost', 'interaction_cost') if key in conflict},
                                   safety=f['safety_reason'], reason=f['reason']))
            compact.append(dict(method=report['algorithm'], frames=frames, outcome=report['outcome'],
                                path=report['path_length_m'], stops=report['stopped_s'],
                                gap=report['min_person_gap_m'], worst=report['worst_person']['t']))
        cases.append(dict(scene=scene, runs=compact))
    template = Path(__file__).with_name('review.html').read_text(encoding='utf-8')
    data = json.dumps(dict(cases=cases, speed=speed), separators=(',', ':'), allow_nan=False)
    path.write_text(template.replace('/*EXPERIMENT*/null', data.replace('<', r'\u003c')), encoding='utf-8')
    print(path)


def render(root, fmt, output, methods, speed, jobs):
    if not np.isfinite(speed) or speed <= 0 or jobs < 1:
        raise ValueError('Speed and job count must be positive')
    if (root / 'scene.json').is_file():
        folders = [root]
    else:
        folders = sorted(p.parent for p in root.glob('*/scene.json'))
        if not folders:
            raise ValueError(f'{root} 下没有场景记录。请指定包含 scene.json 的场景目录或完整批次目录，汇总表无法渲染。')
        if (root / 'manifest.json').is_file():
            params = read(root / 'manifest.json')['parameters']
            pairs = params.get('pairs') or [(m, c) for m in params['maps'] for c in params['scenarios']]
            folders = [root / f'{m}-{c}-{s}' for s in params['seeds'] for m,c in pairs]
            for folder in folders:
                if not (folder / 'scene.json').is_file():
                    raise ValueError(f'批次不完整，缺少 {folder / "scene.json"}。可用 --input 指定单个完整场景。')
    destination = output or root / fmt
    destination.mkdir(parents=True, exist_ok=True)
    if fmt == 'html':
        html(destination / 'index.html', folders, methods, speed)
        return
    tasks = [(folder, destination, fmt, methods, speed) for folder in folders]
    if jobs == 1:
        for task in tasks:
            render_case(task)
    else:
        with ProcessPoolExecutor(jobs) as pool:
            list(pool.map(render_case, tasks))
