"""Read serial write and local LiDAR pose measurements from a live speed test."""

from bisect import bisect_right
from collections import Counter
import json
import math
import os
from pathlib import Path

import numpy as np

from navigation.control.chassis import COMMAND_PERIOD_S
from navigation.planning.motion import twists
from perception.detection_tracking.inference.geometry import validate_transform
from perception.mapping_localization.context import pose_matrix


CLOCK_TOLERANCE_S = .01
POSE_MAX_AGE_S = .15
POSE_MAX_GAP_S = .16
WIRE_MAX_GAP_S = 3 * COMMAND_PERIOD_S
POSE_BASELINE_S = .30
POSE_CONFIRM_S = .10
POSE_REST_SPEED = (.01, .02)
PLATEAU_RELATIVE_TOLERANCE = .05
SECOND_EPSILON = 1e-9

# The control stream uses the live measurement clock. The other three use host monotonic time.
SEGMENT_CLOCKS = {
    'chassis/events.jsonl': 'mono',
    'control.jsonl': 'stamp_s',
    'localization.jsonl': 'source_mono',
    'safety.jsonl': 'decision_complete_mono',
}


def segment_log_offsets(source_run):
    """Mark the start of this take, even if localization is still starting."""
    offsets = {}
    for name in SEGMENT_CLOCKS:
        try:
            offsets[name] = (Path(source_run) / name).stat().st_size
        except FileNotFoundError:
            offsets[name] = 0
    return offsets


def archive_segment(source_run, segment_run, *, offsets, start_mono, end_mono, start_wall, end_wall):
    """Export complete records in this take from an independently running localization session."""
    source_run, segment_run = Path(source_run), Path(segment_run)
    if (not all(_number(value) for value in (start_mono, end_mono, start_wall, end_wall))
            or end_mono < start_mono):
        raise ValueError('测试段录制时间无效')
    segment_run.mkdir(exist_ok=False)
    (segment_run/'chassis').mkdir()
    for name, clock in SEGMENT_CLOCKS.items():
        try:
            reader = (source_run / name).open('rb')
        except FileNotFoundError:
            continue
        low, high = (start_wall, end_wall) if clock == 'stamp_s' else (start_mono, end_mono)
        with reader, (segment_run / name).open('xb') as writer:
            offset = offsets[name]
            end = os.fstat(reader.fileno()).st_size
            if offset > end:
                raise ValueError('共享运行日志在本段内被截短：' + name)
            if offset:
                reader.seek(offset - 1)
                if reader.read(1) != b'\n':
                    reader.readline()
            while reader.tell() < end:
                line = reader.readline(end - reader.tell())
                if not line.endswith(b'\n'):
                    break
                stamp = json.loads(line).get(clock)
                if _number(stamp) and low <= stamp <= high:
                    writer.write(line)
    bounds = dict(start_mono=start_mono, end_mono=end_mono, start_wall=start_wall, end_wall=end_wall)
    (segment_run/'segment_window.json').write_text(json.dumps(bounds, allow_nan=False) + '\n')


def _number(value):
    return type(value) in (int, float) and math.isfinite(value)


def _read(path, *, lines=False):
    try:
        with path.open() as stream:
            if not lines:
                value = json.load(stream)
                return value if isinstance(value, dict) else None
            rows = [json.loads(line) for line in stream if line.strip()]
            return rows if all(isinstance(row, dict) for row in rows) else None
    except (OSError, UnicodeError, ValueError):
        return None


def _bounds(pulse):
    if not pulse:
        return None
    start = pulse.get('start_mono')
    end = pulse.get('end_mono')
    deadline = pulse.get('deadline_mono')
    if not _number(end):
        end = deadline
    elif _number(deadline):
        end = min(end, deadline)
    return (start, end) if _number(start) and _number(end) and start < end else None


def _peak(values, direction):
    if not direction:
        return max(values, key=abs)
    sign = math.copysign(1., direction)
    return max(values, key=lambda value: sign * value)


def _segments(intervals):
    segment = []
    for interval in intervals:
        if segment and interval[0] != segment[-1][1]:
            yield segment
            segment = []
        segment.append(interval)
    if segment:
        yield segment


def _means(intervals):
    """Yield time-weighted means for each extremal complete one-second window."""
    for segment in _segments(intervals):
        times = [segment[0][0]] + [item[1] for item in segment]
        times = np.asarray(times) - times[0]
        if times[-1] < 1:
            continue
        velocity = np.asarray([item[2] for item in segment])
        cumulative = np.vstack((np.zeros(2), np.cumsum(velocity * np.diff(times)[:, None], axis=0)))

        def integral(t):
            index = min(bisect_right(times, t) - 1, len(velocity) - 1)
            return cumulative[index] + velocity[index] * (t - times[index])

        # The mean is linear between starts at sample boundaries or one second
        # before them. These candidates cover both ends of the segment.
        for start in np.concatenate((times[times <= times[-1] - 1], times[times >= 1] - 1)):
            yield integral(start + 1) - integral(start)


def _metrics(samples, intervals, directions, reason=None, *, gaps=None):
    means = list(_means(intervals))
    return dict(
        linear_mps=max((v[0] for v in samples), key=abs) if samples else None,
        angular_rps=max((v[1] for v in samples), key=abs) if samples else None,
        linear_mean_1s_mps=float(_peak([v[0] for v in means], directions[0])) if means else None,
        angular_mean_1s_rps=float(_peak([v[1] for v in means], directions[1])) if means else None,
        samples=len(samples),
        reason=None if samples else reason,
        mean_1s_reason=None if means else reason if not samples else '缺少连续有效的 1 秒记录',
        gaps=gaps or {},
    )


def _wire(root, bounds, token=None, *, postroll=False):
    events = _read(root / 'chassis/events.jsonl', lines=True)
    if events is None:
        return [], [], '串口写入日志尚未完整保存'
    writes = [row for row in events if row.get('kind') == 'wire_target']
    if (root / 'segment_window.json').is_file():
        # The shared telemetry writer is still alive. Require a continuous write
        # sequence bracketing the pulse instead of treating an open log as finalized.
        before = next((i for i in reversed(range(len(writes)))
                       if _number(writes[i].get('mono')) and writes[i]['mono'] <= bounds[0]), None)
        if postroll:
            after = len(writes) - 1 if writes else None
            if after is not None and (not _number(writes[after].get('mono')) or
                    not 0 <= bounds[1] - writes[after]['mono'] <= WIRE_MAX_GAP_S):
                return [], [], '串口日志未连续覆盖停车记录'
        else:
            after = next((i for i, row in enumerate(writes)
                          if _number(row.get('mono')) and row['mono'] >= bounds[1]), None)
        if not token or before is None or after is None or after <= before:
            return [], [], '串口日志未完整覆盖本段发令窗口'
        seq = writes[before:after + 1]
        first = seq[0].get('wire_sequence')
        if (type(first) is not int or any(type(row.get('wire_sequence')) is not int or
                row['wire_sequence'] != first + i or row.get('commissioning_token') != token
                for i, row in enumerate(seq))):
            return [], [], '本段串口写入序号中断或对应其他测试段'
        writes = seq
    else:
        quality = _read(root / 'chassis/telemetry_summary.json')
        if not quality or quality.get('finalized') is not True:
            return [], [], '串口写入日志尚未完整保存'
        seen, dropped = quality.get('seen'), quality.get('dropped')
        if (quality.get('error') or quality.get('written') != len(events)
                or not isinstance(seen, dict) or seen.get('wire_target', 0) != len(writes)
                or not isinstance(dropped, dict) or dropped.get('wire_target', 0)):
            return [], [], '串口写入日志缺失或记录失败'

    rows = []
    for row in writes:
        began, completed = row.get('write_started_mono'), row.get('mono')
        if not _number(began) or not _number(completed) or began > completed:
            return [], [], '串口写入时间无效'
        if began < bounds[0] or completed >= bounds[1]:
            continue
        units = row.get('units')
        if (not isinstance(units, list) or len(units) != 3
                or any(type(value) is not int for value in units) or units[2] not in (1, 3)
                or (units[2] == 3 and any(units[:2]))
                or (rows and completed <= rows[-1][0])):
            return [], [], '串口写入目标或顺序无效'
        rows.append((completed, (units[0] / 1000., units[1] / 1000.)))
    rows = [(time - bounds[0], velocity) for time, velocity in rows]
    intervals = [(start, end, velocity) for (start, velocity), (end, _) in zip(rows, rows[1:])
                 if end - start <= WIRE_MAX_GAP_S]
    return rows, intervals, '测试时段内未记录到成功的串口写入'


def _pose_clock(pulse):
    start_mono, end_mono = pulse.get('start_mono'), pulse.get('end_mono')
    start_wall, end_wall = pulse.get('start_wall'), pulse.get('end_wall')
    if not all(_number(v) for v in (start_mono, end_mono, start_wall, end_wall)):
        return None
    elapsed = end_mono - start_mono
    if elapsed <= 0 or abs((end_wall - start_wall) - elapsed) > CLOCK_TOLERANCE_S:
        return None
    return start_wall - start_mono, end_wall - end_mono


def _pose_observation(row, lidar_from_base, clock_offsets):
    stamp = row.get('stamp_s')
    stamp_ns = row.get('stamp_ns')
    acquired, acquired_clock = row.get('source_mono'), row.get('source_clock_s')
    complete = row.get('producer_complete_mono')
    if (row.get('clock_domain') != 'runtime_live' or type(stamp_ns) is not int or stamp_ns <= 0
            or not all(_number(v) for v in (stamp, acquired, acquired_clock, complete))
            or abs(stamp - stamp_ns / 1e9) > 2e-6
            or any(abs((acquired_clock - acquired) - offset) > CLOCK_TOLERANCE_S
                   for offset in clock_offsets)):
        return None, '源时间或主机时钟缺少一致证据'
    measurement = acquired - (acquired_clock - stamp)
    if not (measurement <= acquired <= complete and complete - measurement <= POSE_MAX_AGE_S):
        return None, '定位记录超过新鲜度期限或时间顺序无效'

    session = row.get('session_id')
    identity = (session, row.get('generation'), row.get('frame_id'),
                row.get('child_frame_id'), row.get('source'))
    if (not isinstance(session, str) or not session or type(identity[1]) is not int or identity[1] < 0
            or identity[2:4] != ('odom', 'rslidar') or identity[4] not in ('roll_fast_lio', 'fast_lio')
            or type(row.get('health')) is not int or row['health'] != 0):
        return None, '定位状态、身份或雷达坐标系无效'
    try:
        transform = pose_matrix(row.get('position'), row.get('quaternion_xyzw')) @ lidar_from_base
    except (TypeError, ValueError):
        return None, '定位位姿无效'
    pose = [*transform[:2, 3], math.atan2(transform[1, 0], transform[0, 0])]
    return (measurement, stamp_ns, identity, pose), None


def _poses(root, bounds, pulse, base_from_lidar):
    gaps = Counter()
    offsets = _pose_clock(pulse)
    if offsets is None:
        return [], [], '测试开始与结束的主机时钟无法对齐', gaps
    try:
        lidar_from_base = np.linalg.inv(validate_transform(base_from_lidar))
    except (TypeError, ValueError):
        return [], [], '车体与雷达的外参无效', gaps
    rows = _read(root / 'localization.jsonl', lines=True)
    if rows is None:
        return [], [], '未读取到有效的定位日志', gaps

    intervals = []
    previous = None
    last_stamp = None
    origin = round(pulse['start_wall'] * 1e9)
    for row in rows:
        stamp = row.get('stamp_s')
        if (_number(stamp) and not
                bounds[0] - POSE_BASELINE_S - CLOCK_TOLERANCE_S <= stamp - offsets[0]
                <= bounds[1] + CLOCK_TOLERANCE_S):
            previous = None
            continue
        current, reason = _pose_observation(row, lidar_from_base, offsets)
        if reason:
            gaps[reason] += 1
            previous = None
            continue
        measured, stamp_ns, identity, pose = current
        if not bounds[0] - POSE_BASELINE_S <= measured <= bounds[1] - CLOCK_TOLERANCE_S:
            previous = None
            continue
        if last_stamp is not None and stamp_ns <= last_stamp:
            gaps['定位时间重复或倒退'] += 1
            previous = None
            continue
        if previous is not None:
            _, prior_stamp, prior_identity, prior_pose = previous
            dt = (stamp_ns - prior_stamp) / 1e9
            if identity == prior_identity and 0 < dt <= POSE_MAX_GAP_S:
                v, _, w = twists([prior_pose, pose], [dt])[0]
                if math.isfinite(v) and math.isfinite(w):
                    start_s, end_s = (prior_stamp - origin) / 1e9, (stamp_ns - origin) / 1e9
                    intervals.append((start_s, end_s, (float(v), float(w))))
                else:
                    gaps['定位速度无效'] += 1
            else:
                gaps['定位记录中断或身份改变'] += 1
        previous = current
        last_stamp = stamp_ns
    reason = gaps.most_common(1)[0][0] if gaps else '测试时段内缺少连续有效的定位记录'
    return [item for item in intervals if item[0] >= CLOCK_TOLERANCE_S], intervals, reason, gaps


def _pose_startup(intervals, first_write, directions, reason):
    if first_write is None or not intervals:
        return None, reason
    baseline_start = first_write - POSE_CONFIRM_S
    for segment in _segments(intervals):
        if segment[0][0] > baseline_start + SECOND_EPSILON or segment[-1][1] <= first_write:
            continue
        candidate = None
        for start, end, velocity in segment:
            if end <= baseline_start:
                continue
            moving = any(abs(speed) > threshold for speed, threshold in zip(velocity, POSE_REST_SPEED))
            if not moving:
                candidate = None
                continue
            if start < first_write - CLOCK_TOLERANCE_S or end <= first_write + CLOCK_TOLERANCE_S:
                return None, '首个串口指令前已运动，或采样区间无法确认运动发生在指令后'
            if not any(target and math.copysign(1., target) * speed > threshold
                       for speed, target, threshold in zip(velocity, directions, POSE_REST_SPEED)):
                return None, '最先检出的运动方向与试验请求不一致'
            if candidate is None:
                candidate = (start, end)
            if end - candidate[0] >= POSE_CONFIRM_S - SECOND_EPSILON:
                return candidate[1], None
        return None, '连续定位记录内未确认持续沿请求方向起步'
    return None, '首个串口指令前缺少连续静止基线，或起步附近的定位记录中断'


def _pose_hold(intervals, target_segments):
    """Use only entire pose intervals that lie within a confirmed wire hold."""
    for segment in target_segments:
        start = segment[0][0] + CLOCK_TOLERANCE_S
        end = segment[-1][1] - CLOCK_TOLERANCE_S
        yield from (item for item in intervals if start <= item[0] and item[1] <= end)


def _stable_plateau(intervals, index, sign, noise):
    """Find the fastest directed, stable one-second window aligned to a sample."""
    best = None
    for segment in _segments(intervals):
        for first, (start, _, _) in enumerate(segment):
            finish = start + 1.
            if finish > segment[-1][1] + SECOND_EPSILON:
                break
            total, low, high = 0., math.inf, -math.inf
            for left, right, velocity in segment[first:]:
                value = sign * velocity[index]
                total += (min(finish, right) - left) * value
                low, high = min(low, value), max(high, value)
                if right >= finish - SECOND_EPSILON:
                    break
            tolerance = max(noise, PLATEAU_RELATIVE_TOLERANCE * total)
            if low > noise and max(total - low, high - total) <= tolerance:
                if best is None or total > best[1]:
                    best = start, total
    return best


def _stop_write(root, bounds, token, directions):
    rows, _, reason = _wire(root, bounds, token, postroll=True)
    if not rows:
        return None, None, reason
    moving = next((i for i in reversed(range(len(rows))) if any(rows[i][1])), None)
    if moving is None or moving + 3 >= len(rows):
        return None, None, '缺少带非零指令前序的持续串口归零记录'
    tail = rows[moving:]
    if not all((value == 0. if target == 0. else value * target > 0.)
               for value, target in zip(tail[0][1], directions)):
        return None, None, '归零前的最后非零串口指令与请求的单轴方向不符'
    if any(b[0] - a[0] > WIRE_MAX_GAP_S for a, b in zip(tail, tail[1:])):
        return None, None, '串口归零前后的写入记录中断'
    zero, last = tail[1][0], tail[-1][0]
    if last - zero < POSE_CONFIRM_S - SECOND_EPSILON:
        return None, None, '串口归零后的记录过短'
    return zero, last, None


def _braking_pose(segment, zero, last_zero, index, target):
    sign = math.copysign(1., target)
    noise = POSE_REST_SPEED[index]
    baseline_end = max((end for _, end, _ in segment if end <= zero - CLOCK_TOLERANCE_S), default=None)
    if baseline_end is None or zero - baseline_end > POSE_MAX_GAP_S + CLOCK_TOLERANCE_S:
        return dict(reason='归零前缺少相邻的有效定位速度')
    baseline_start = baseline_end - POSE_BASELINE_S
    if segment[0][0] > baseline_start + SECOND_EPSILON:
        return dict(reason='归零前缺少连续 0.30 秒的定位速度基线')
    baseline = [(min(end, baseline_end) - max(start, baseline_start), sign * velocity[index])
                for start, end, velocity in segment if start < baseline_end and baseline_start < end]
    speed = sum(duration * value for duration, value in baseline) / POSE_BASELINE_S
    tolerance = max(noise, PLATEAU_RELATIVE_TOLERANCE * speed)
    if any(value <= noise or abs(value - speed) > tolerance for _, value in baseline):
        return dict(reason='归零前车体速度不稳定或方向偏离请求')
    samples = [item for item in segment if baseline_start < item[1] and item[1] <= last_zero - CLOCK_TOLERANCE_S]
    if any(abs(velocity[1 - index]) > POSE_REST_SPEED[1 - index] for _, _, velocity in samples):
        return dict(reason='停车记录中另一运动分量超过静止阈值')
    points = [((start + end) / 2, sign * velocity[index]) for start, end, velocity in samples]
    crossings = []
    for (start, before), (end, after) in zip(points, points[1:]):
        if not crossings and after > speed + tolerance:
            return dict(reason='归零前后速度偏离基线，无法确认减速起始速度')
        if crossings and after > .9 * speed + tolerance:
            return dict(reason='减速中速度重新升至起算区间')
        level = (.9 if not crossings else .1) * speed
        if before >= level > after:
            crossed = start + (end - start) * (before - level) / (before - after)
            if crossed < zero - CLOCK_TOLERANCE_S:
                return dict(reason='定位速度在串口归零前已低于减速起算阈值')
            crossings.append(crossed)
            if len(crossings) == 2:
                break
    if len(crossings) != 2:
        return dict(reason='归零后缺少可分辨的 90% 和 10% 速度交点')
    t90, t10 = crossings
    if not zero - CLOCK_TOLERANCE_S <= t90 < t10 or t10 <= zero + CLOCK_TOLERANCE_S:
        return dict(reason='减速交点与串口归零的先后关系不明确')
    rest = []
    for start, end, velocity in samples:
        if start < t10:
            continue
        if sign * velocity[index] > .1 * speed + tolerance:
            return dict(reason='过 10% 阈值后重新加速，未确认该次减速结束')
        if any(abs(value) > threshold for value, threshold in zip(velocity, POSE_REST_SPEED)):
            rest.clear()
            continue
        rest.append((start, end))
        if len(rest) >= 3 and end - rest[0][0] >= POSE_BASELINE_S - SECOND_EPSILON:
            duration = t10 - t90
            return dict(reason=None, baseline_speed=sign * speed, fall_90_10_s=duration,
                        mean_deceleration=.8 * speed / duration, speed_90_after_pulse_s=t90,
                        speed_10_after_pulse_s=t10, stationary_intervals=len(rest),
                        stationary_confirmed_after_pulse_s=end)
    return dict(reason='减速后缺少至少 0.30 秒的连续低速定位样本')


def _braking(root, bounds, pulse, base_from_lidar, directions):
    records = {
        axis: dict(speed_unit=speed, deceleration_unit=decel, baseline_speed=None, fall_90_10_s=None,
                   mean_deceleration=None, zero_write_after_pulse_s=None, speed_90_after_pulse_s=None,
                   speed_10_after_pulse_s=None, stationary_intervals=None,
                   stationary_confirmed_after_pulse_s=None, reason='本段未请求该分量运动')
        for axis, speed, decel in (('linear', 'm/s', 'm/s²'), ('angular', 'rad/s', 'rad/s²'))
    }
    if not any(directions):
        return records
    if all(directions):
        for record in records.values():
            record['reason'] = '减速实测仅用于单轴试验'
        return records
    index = int(bool(directions[1]))
    record = records['angular' if index else 'linear']
    token = (pulse or {}).get('token')
    if bounds is None or not isinstance(token, str) or not token:
        record['reason'] = '缺少有效且可识别的发令时段'
        return records
    window = _read(root / 'segment_window.json')
    if not window or not all(_number(window.get(key)) for key in ('end_mono', 'end_wall')):
        record['reason'] = '本段未保存归零后的录制窗口'
        return records
    end_mono, end_wall = window['end_mono'], window['end_wall']
    clocks = _pose_clock(pulse)
    if (clocks is None or end_mono <= pulse['end_mono'] or
            any(abs(end_wall - end_mono - offset) > CLOCK_TOLERANCE_S for offset in clocks)):
        record['reason'] = '发令与停车录制窗口的源时间无法对齐'
        return records
    bounds = bounds[0], end_mono
    zero, last_zero, reason = _stop_write(root, bounds, token, directions)
    if zero is None:
        record['reason'] = reason
        return records
    record['zero_write_after_pulse_s'] = zero
    extended = dict(pulse, end_mono=end_mono, end_wall=end_wall)
    _, intervals, reason, _ = _poses(root, bounds, extended, base_from_lidar)
    segment = next((s for s in _segments(intervals) if s[0][0] <= zero <= s[-1][1]), None)
    if segment is None:
        record['reason'] = '归零时刻缺少连续有效的定位速度。' + reason
    else:
        record.update(_braking_pose(segment, zero, last_zero, index, directions[index]))
    return records


def _ramp(intervals, index, sign, first_write, plateau, *, pose):
    plateau_start, speed = plateau
    for segment in _segments(intervals):
        if not segment[0][0] <= first_write <= plateau_start <= segment[-1][1]:
            continue
        points = [((start + end) / 2 if pose else start, sign * velocity[index])
                  for start, end, velocity in segment if start <= plateau_start]
        first_above = next((i for i, (time, value) in enumerate(points)
                            if time >= first_write - CLOCK_TOLERANCE_S and value >= .10 * speed), None)
        if first_above is None or any(value <= 0. for _, value in points[first_above:]):
            break
        crossings = []
        for plate_fraction in (.10, .90):
            level = speed * plate_fraction
            for (prior_t, prior_speed), (time, value) in zip(reversed(points[:-1]), reversed(points[1:])):
                if prior_speed < level <= value:
                    crossing = time
                    if pose:
                        crossing = prior_t + (time - prior_t) * (level - prior_speed) / (value - prior_speed)
                    crossings.append(crossing)
                    break
        if len(crossings) == 2 and first_write - CLOCK_TOLERANCE_S <= crossings[0] < crossings[1]:
            rise = crossings[1] - crossings[0]
            return rise, sign * .8 * speed / rise
        break
    return None, None


def _response(intervals, hold, index, target, first_write, startup_ok, unavailable, *, pose):
    record = dict(rise_10_90_s=None, mean_acceleration=None, plateau_speed=None, rise_reason=None,
                  hold_mean_1s=None, hold_error=None, hold_reached=None, hold_reason=None)
    if not target:
        return dict(record, rise_reason='本段未请求该分量运动', hold_reason='本段未请求该分量运动')
    sign = math.copysign(1., target)
    means = [float(value[index]) for value in _means(hold)]
    if means:
        if pose:
            mean = _peak(means, target)
            # A strong burst cannot make a reversal look like a held target.
            directed = [item for item in hold if sign * item[2][index] > 0.]
            directed_means = [sign * value[index] for value in _means(directed)]
            # Allow only error introduced by binary floating-point integration.
            reached = any(value >= abs(target) or math.isclose(value, abs(target), rel_tol=0., abs_tol=1e-12)
                          for value in directed_means)
            if not directed_means:
                record['hold_reason'] = '缺少沿请求方向持续的完整 1 秒记录'
        else:
            # Every retained wire sample carries the same quantized target.
            mean = hold[0][2][index]
            reached = mean == target
        record.update(hold_mean_1s=mean, hold_error=mean - target, hold_reached=reached)
    else:
        record['hold_reason'] = unavailable

    plateau = _stable_plateau(hold, index, sign, POSE_REST_SPEED[index] if pose else 0.)
    if plateau is None:
        record['rise_reason'] = '目标保持期间缺少稳定的连续 1 秒平台' if means else unavailable
        return record
    record['plateau_speed'] = sign * plateau[1]
    if not startup_ok:
        record['rise_reason'] = '该数据源缺少有效的起步记录'
        return record
    rise, accel = _ramp(intervals, index, sign, first_write, plateau, pose=pose)
    record.update(rise_10_90_s=rise, mean_acceleration=accel)
    if rise is None:
        record['rise_reason'] = '起步至稳定平台之间缺少连续可辨的 10% 和 90% 上升点'
    return record


def _responses(wire, wire_intervals, wire_reason, pose_intervals, pose_reason, directions):
    first_write, first_write_reason = None, wire_reason
    for time, values in wire:
        first_write_reason = '未写入沿请求方向的非零指令'
        if any(values):
            if all(not value or target and value * target > 0. for target, value in zip(directions, values)):
                first_write, first_write_reason = time, None
            else:
                first_write_reason = '首个非零串口指令与请求方向不一致'
            break
    pose_start, pose_start_reason = _pose_startup(
        pose_intervals, first_write, directions, first_write_reason or pose_reason)

    wire_target = tuple(int(speed * 1000.) / 1000. for speed in directions)
    wire_hold = [item for item in wire_intervals if item[2] == wire_target and any(wire_target)]
    target_segments = list(_segments(wire_hold))
    target_hold_s = max((segment[-1][1] - segment[0][0] for segment in target_segments), default=0.)
    pose_hold = list(_pose_hold(pose_intervals, target_segments))
    wire_unavailable = '串口目标保持期缺少连续有效的 1 秒记录' if wire else wire_reason
    pose_unavailable = (
        '串口目标保持期间缺少连续有效的 1 秒定位记录' if pose_intervals else pose_reason
    ) if target_segments else wire_unavailable

    wire_result = dict(startup_delay_s=first_write, startup_delay_reason=first_write_reason)
    pose_result = dict(startup_delay_s=None if pose_start is None else pose_start - first_write,
                       startup_delay_reason=pose_start_reason)
    for index, axis in enumerate(('linear_response', 'angular_response')):
        wire_result[axis] = _response(wire_intervals, wire_hold, index, directions[index], first_write,
                                      first_write is not None, wire_unavailable, pose=False)
        pose_result[axis] = _response(pose_intervals, pose_hold, index, directions[index], first_write,
                                      pose_start is not None, pose_unavailable, pose=True)
    return wire_result, pose_result, target_hold_s if wire else None


def summarize_run(run_dir, *, requested, pulse, base_from_lidar):
    """Summarize successful writes and independent pose-based velocity estimates.

    Wire startup starts at pulse opening. Pose startup starts at the first
    nonzero write and ends at the source stamp of the first interval above the
    motion threshold, after continuous rest and sustained motion are observed.
    Rise uses 10% and 90% of a stable one-second plateau and carries the
    acceleration sign. Target hold means only use confirmed wire hold periods.
    Braking uses the final sustained serial zero and the contiguous pose record
    before and after it. Deceleration is a magnitude, in the stated units.
    """
    directions = requested['linear_mps'], requested['angular_rps']
    bounds = _bounds(pulse)
    if bounds is None:
        unavailable = '未记录到有效的测试时段'
        wire_response, pose_response, _ = _responses([], [], unavailable, [], unavailable, directions)
        return dict(wire=dict(_metrics([], [], directions, unavailable), **wire_response),
                    pose=dict(_metrics([], [], directions, unavailable), **pose_response),
                    braking=_braking(Path(run_dir), bounds, pulse, base_from_lidar, directions),
                    target_hold_s=None, safety_reasons={})
    root = Path(run_dir)
    wire, wire_intervals, wire_reason = _wire(root, bounds, pulse.get('token'))
    pose, pose_history, pose_reason, gaps = _poses(root, bounds, pulse, base_from_lidar)
    wire_response, pose_response, target_hold_s = _responses(
        wire, wire_intervals, wire_reason, pose_history, pose_reason, directions)
    reasons = Counter()
    for row in _read(root / 'safety.jsonl', lines=True) or []:
        tick, reason = row.get('decision_complete_mono'), row.get('reason')
        if (row.get('clock_domain') == 'runtime_live' and row.get('state') != 'allowed'
                and _number(tick) and bounds[0] <= tick < bounds[1] and isinstance(reason, str) and reason):
            reasons[reason] += 1
    return dict(wire=dict(_metrics([velocity for _, velocity in wire], wire_intervals, directions, wire_reason),
                          **wire_response),
                pose=dict(_metrics([velocity for _, _, velocity in pose], pose, directions, pose_reason, gaps=gaps),
                          **pose_response),
                braking=_braking(root, bounds, pulse, base_from_lidar, directions),
                target_hold_s=target_hold_s, safety_reasons=dict(reasons))
