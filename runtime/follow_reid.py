"""Evidence shared by the local follow worker and the control-thread consumer."""
import math

from interfaces.runtime import rgb_age_s
from perception.environment.context import fingerprint

RESULT_MAX_AGE_S = .5
VISUAL_HOLD_S = .75


def can_defer_visual(people, scene, context):
    """Defer one camera lookup only while a single measured identity stays unambiguous."""
    if not context or not context.get('reid_stable'):
        return False
    last = context.get('last')
    record = scene.record
    source = record.get('people') or {}
    if (not last or source.get('status') != 'valid' or
            source['data']['input_fingerprint'] != people['input_fingerprint'] or
            last['clock_domain'] != record['clock_domain'] or
            last['local_identity'] != [record[k] for k in ('session_id','generation','frame_id')] or
            last['rgb_stamp_ns'] != context['reid_camera_stamp_ns'] or
            len(people['tracks']) != 1 or len(people['detections']) > 1):
        return False
    from decision.osnet.reid import ReidPolicy
    from navigation.planning.people import stable_identity

    track = people['tracks'][0]
    stamp = people['stamp_s']
    elapsed = stamp - last['stamp_s']
    limits = ReidPolicy()
    return (0 < elapsed and 0 < stamp - last['rgb_stamp_s'] < RESULT_MAX_AGE_S / 2
            and track['confirmed'] and track['state'] == 'observed' and track.get('last_observed_stamp_s') == stamp
            and context['reid_track'] == [last['identity'], last['lifecycle_generation']]
            and stable_identity(people, track) == tuple(last['identity'])
            and track['lifecycle_generation'] == last['lifecycle_generation']
            and math.dist(track['box'][:2], last['position_xy_m']) <=
                limits.position_slack_m + elapsed * limits.max_person_speed_mps)


def current_candidates(scene, entry, pixels):
    from decision.vlm.t2.target import candidates
    from perception.detection_tracking.inference.rgb_recording import recorded_input

    association = entry['association']
    image = recorded_input(entry['people'], association)
    stamp_ns = image['rgb_stamp_ns']
    if (type(stamp_ns) is not int or not 0 <= entry['stamp_ns']-stamp_ns <= 150_000_000 or
            image['image_size'] != [pixels.shape[1], pixels.shape[0]]):
        raise ValueError('follow_reid_rgb_missing_or_stale')
    value = candidates(scene, pixels, stamp_ns/1_000_000_000, association['detections'], association['result'],
                       detector=dict(identity=association['detector_identity']), rgb_stamp_ns=stamp_ns)
    if value['rgb_pixel_sha256'] != image['raw_rgb_sha256']:
        raise ValueError('follow_reid_association_rgb_mismatch')
    return value


def current_track_positions(source, model):
    if model.status != 'valid':
        return {}
    tracks = {key: track for key, track in zip(model.ids, model.tracks)}
    positions = {}
    for candidate in source['candidates']:
        support = candidate['track']
        if support is None:
            continue
        track = tracks.get(tuple(support['identity']))
        if (track is not None and support['people_fingerprint'] == model.source and
                support['support_stamp_s'] == model.origin == track['last_observed']):
            positions[candidate['id']] = track['xy'].tolist()
    return positions


def measured_camera_state(source, observed, association_tracks, context, positions, sensor_xy):
    """Separate visual uncertainty from a measured person in front of the lost target."""
    target = context.get('reid_track')
    if target is None or source['association_status'] != 'complete':
        return None
    identity, generation = target
    target_key = tuple(identity), generation
    association = association_tracks.get(f'{identity[2]}/g{generation}', {})
    if observed is not None and target_key in observed:
        if association.get('visibility') == 'outside':
            return 'out_of_view'
        return 'detector_dropout'
    if association.get('visibility') == 'outside':
        return 'out_of_view'
    box = association.get('proposal_box')
    stamp = context.get('reid_camera_stamp_ns')
    if box is None and stamp is not None and 0 <= source['rgb_stamp_ns']-stamp < VISUAL_HOLD_S*1e9:
        box = context.get('reid_camera_box')
    target_xy = context.get('reid_last_position')
    if box is None or target_xy is None or sensor_xy is None:
        return 'unseen'
    if foreground_occluder(source['candidates'], positions, target_key, target_xy, sensor_xy, box):
        return 'conflict'
    return 'unseen'


def foreground_occluder(candidates, positions, target_key, target_xy, sensor_xy, box):
    target_range_sq = sum((a-b)**2 for a, b in zip(target_xy, sensor_xy))
    for candidate in candidates:
        xy = positions.get(candidate['id'])
        track = candidate['track']
        if xy is None or track is None or (tuple(track['identity']),track['lifecycle_generation']) == target_key:
            continue
        if _overlaps(box, candidate['box']) and sum((a-b)**2 for a,b in zip(xy,sensor_xy)) < target_range_sq:
            return True
    return False


def _overlaps(a, b):
    area=(max(0.,min(a[2],b[2])-max(a[0],b[0])) *
          max(0.,min(a[3],b[3])-max(a[1],b[1])))
    return area>0. and area>=.25*min((a[2]-a[0])*(a[3]-a[1]),(b[2]-b[0])*(b[3]-b[1]))


def bound(value):
    return value.get('binding') == fingerprint({key: field for key, field in value.items() if key != 'binding'})


def fresh_source(source, scene, history, now):
    record = scene.record
    if (not bound(source) or source['clock_domain'] != record['clock_domain'] or
            source['local_identity'] != [record[k] for k in ('session_id', 'generation', 'frame_id')] or
            not 0 <= now-source['stamp_s'] <= RESULT_MAX_AGE_S or
            not 0 <= now-record['as_of'] <= RESULT_MAX_AGE_S or source['stamp_s'] > record['as_of'] or
            type(source['rgb_stamp_ns']) is not int or
            source['rgb_stamp_s'] != source['rgb_stamp_ns']/1_000_000_000):
        raise ValueError('follow_reid_source_invalid_or_expired')
    row = next((row for row in reversed(history.rows) if row['scene_binding'] == source['scene_binding']), None)
    if (row is None or row['stamp_s'] != source['stamp_s'] or
            not 0 <= rgb_age_s(row['stamp_s'], source['rgb_stamp_s'], row['stamp_ns'], source['rgb_stamp_ns']) <= .15):
        raise ValueError('follow_reid_source_history_unavailable')
