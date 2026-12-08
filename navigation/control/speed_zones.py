"""Map-bound longitudinal speed limits for autonomous driving."""
import numpy as np

from navigation.kinematics import motion_rates
from navigation.planning.inputs import association_status
from navigation.planning.planner import se2, transform_poses


def _clearance(body, region):
    """Separating-axis lower bound in metres, zero for overlapping convex hulls."""
    # Using the convex hull implicitly also covers concave annotations conservatively.
    edges = np.concatenate((np.roll(body, -1, axis=0) - body, np.roll(region, -1, axis=0) - region))
    lengths = np.linalg.norm(edges, axis=1)
    keep = lengths > 1e-10
    axes = np.column_stack((-edges[keep, 1], edges[keep, 0])) / lengths[keep, None]
    a, b = body @ axes.T, region @ axes.T
    return max(0., float(np.max(np.maximum(a.min(0) - b.max(0), b.min(0) - a.max(0)))))


def ramp_limit(asset, scene, geometry, pose, motion, planning, now, hold_s, cruise_mps):
    """Return footprint clearance, the approach ceiling, and whether forward is uphill."""
    regions = getattr(asset, 'ramp_polygons', ())
    if not regions:
        return None
    reason = association_status(scene, asset, planning, now=now)
    if reason:
        raise ValueError('ramp_' + reason)
    prior = scene.record['prior']
    world = np.asarray(scene.record['localization']['world_from_lidar'])
    local = geometry.pose(world)
    mapped = geometry.pose(np.asarray(prior['map_from_local']) @ world)
    map_from_local = se2(mapped) @ np.linalg.inv(se2(local))
    mapped_pose = transform_poses([np.asarray(pose, dtype=float)], map_from_local)[0]
    body = geometry.polygon(mapped_pose)
    distance = min(_clearance(body, poly) for poly in regions)
    uphill = False
    if distance <= 1e-9:
        heading = np.array([np.cos(mapped_pose[2]), np.sin(mapped_pose[2])])
        uphill = any(
            np.dot(heading, patch['gradient']) > 1e-9
            and _clearance(body, np.asarray(patch['polygon_xy'])) <= 1e-9
            for patch in getattr(asset, 'surveyed_slopes', ())
        )
    forward = motion['max_forward_mps']
    reverse = motion['max_reverse_mps'] if motion['allow_reverse'] else 0.
    vmax = max(forward, reverse)
    if vmax <= cruise_mps:
        return distance, vmax, uphill
    _, forward_brake, _, reverse_brake, _, _ = motion_rates(motion)
    brake = min(b for limit, b in ((forward, forward_brake), (reverse, reverse_brake)) if limit > cruise_mps)
    # The nearest corner can approach the region faster than the base origin
    # while turning. Reserve travel during command/feedback latency, then
    # solve d >= (v²-c²)/(2b) + rotational_speed*(v-c)/b for v.
    corner_speed = geometry.radius * motion['max_angular_rps']
    remaining = max(0., distance - (vmax + corner_speed) * hold_s)
    if remaining == 0.:
        return distance, cruise_mps, uphill
    limit = np.sqrt((cruise_mps + corner_speed)**2 + 2. * brake * remaining) - corner_speed
    return distance, min(vmax, float(limit)), uphill
