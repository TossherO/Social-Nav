"""Local collision evidence that survives a person's loss of observation."""

from dataclasses import dataclass

import numpy as np

from navigation.kinematics import sample_trajectory
from perception.environment.flat_map import LOCAL_FREE
from perception.environment.person_objects import circle_indices
from .footprint import wrap
from .people import footprint_distances


@dataclass(frozen=True)
class PersonSupport:
    identity: tuple
    xy: np.ndarray
    radius: float
    stamp_s: float
    source: str

    def __post_init__(self):
        self.xy.flags.writeable = False


class NearPeopleView:
    """Immutable near-field circles from the most recent positive observations."""

    def __init__(self, records, settings):
        self.records = tuple(records)
        self.sample_s = settings['sample_s']
        # Current tracks still contribute CV in PeopleModel. When their
        # source drops, the measured circle survives as geometric evidence.
        self.centres = np.array([record.xy for record in self.records],float).reshape(-1,2)
        self.radii = np.array([record.radius for record in self.records],float)
        self.centres.flags.writeable = self.radii.flags.writeable = False

    def summary(self):
        stamps=[record.stamp_s for record in self.records]
        return dict(retained_people=len(stamps),
                    oldest_support_s=min(stamps,default=None),newest_support_s=max(stamps,default=None))

    def ranking_model(self, model):
        """Expose geometric hypotheses for DWA soft ranking without refreshing a track."""
        if not self.records:
            return model
        from copy import copy

        number = len(self.radii)
        ranking = copy(model)
        ranking.group_cache = ranking._risk_polygons = None
        ranking.xy = np.r_[model.xy if model.tracks else np.empty((0, 2)), self.centres]
        ranking.known = np.r_[model.known if model.tracks else np.empty(0, bool), np.zeros(number, bool)]
        ranking.velocity = np.r_[model.velocity if model.tracks else np.empty((0, 2)), np.zeros((number, 2))]
        ranking.radii = np.r_[model.radii if model.tracks else [], self.radii]
        support_stamp = min(record.stamp_s for record in self.records)
        ranking.tracks = model.tracks + [dict(covariance=None,last_observed=support_stamp,velocity=None,geometry_only=True)
                                        for _ in self.radii]
        ranking.ids = model.ids + [('near_people_geometry', -1, str(i)) for i in range(number)]
        return ranking

    def check(self, points, geometry, margin):
        """Sweep retained geometry, allowing only physical, separating escape from its margin."""
        if not self.records:
            return dict(valid=True, reason=None)
        points = np.asarray(points, float)
        points = points[np.r_[np.diff(points[:, 0]) > 0., True]]
        near = np.linalg.norm(self.centres - points[0, 1:3], axis=1) <= (
            np.linalg.norm(np.diff(points[:, 1:3], axis=0), axis=1).sum()
            + geometry.radius + self.radii + margin)
        if not near.any():
            return dict(valid=True, reason=None)
        centres, radii = self.centres[near], self.radii[near]
        if len(points)==1:
            gap=float(np.min(footprint_distances(points[:,1:],centres,geometry)-radii)-margin)
            return dict(valid=gap>0.,reason=None if gap>0. else 'retained_people_collision',
                        minimum_clearance_m=gap)
        times = np.unique(np.r_[points[:, 0], np.arange(points[0, 0], points[-1, 0], self.sample_s)])
        poses, _ = sample_trajectory(points, times)
        middle, _ = sample_trajectory(points, (times[:-1] + times[1:]) / 2.)
        distance = np.linalg.norm(np.diff(poses[:, :2], axis=0), axis=1)
        angle = abs(wrap(np.diff(poses[:, 2])))
        enclosure = (distance + geometry.radius * angle) / 2. + distance * angle / 8.
        clearance = footprint_distances(middle, centres, geometry) - radii - enclosure[:, None]
        endpoints = footprint_distances(poses, centres, geometry) - radii
        conflicts = (clearance <= margin).any(axis=0)
        if conflicts.any() and (clearance[:, conflicts] > 0.).all():
            # No point of the body may enter the retained physical region.
            # If already inside its planning margin, the rollout must increase
            # the clearance until it has left that margin.
            inside = endpoints[:-1] <= margin
            moving_away = (endpoints[0] <= margin) & (endpoints[-1] > endpoints[0] + 1e-6)
            moving_away &= np.all(~inside | (np.diff(endpoints, axis=0) >= -1e-8), axis=0)
            moving_away &= np.all(inside | (clearance > margin), axis=0)
            conflicts &= ~moving_away
        return dict(valid=not conflicts.any(), reason='retained_people_collision' if conflicts.any() else None,
                    minimum_clearance_m=float(clearance.min() - margin),**self.summary())


class NearPeopleMemory:
    """Track locally relevant occupied regions independently of navigation intent."""

    def __init__(self, geometry, motion, settings):
        self.geometry = geometry
        self.settings = settings
        self.speed = max(motion['max_forward_mps'], motion['max_reverse_mps'])
        self.clear()

    def clear(self):
        self._identity = None
        self._time = self._scene_stamp = -np.inf
        self._people_stamp = -np.inf
        self._binding = None
        self._records = {}
        self._overflow = {}

    @property
    def has_history(self):
        return bool(self._records or self._overflow)

    def _remember_overflow(self, record):
        """Compact excess evidence from the same scan without extending its lifetime."""
        stamp = record.stamp_s
        previous = self._overflow.get(stamp)
        radius = record.radius
        centre = record.xy
        if previous is not None:
            delta = centre - previous.xy
            separation = float(np.linalg.norm(delta))
            if separation + radius <= previous.radius:
                centre, radius = previous.xy, previous.radius
            elif separation + previous.radius > radius:
                radius = (separation + radius + previous.radius) / 2.
                centre = previous.xy + delta * ((radius - previous.radius) / separation)
        self._overflow[stamp] = PersonSupport((),centre,radius,stamp,'evidence_budget')

    @staticmethod
    def _cleared(scene, record):
        proof = scene.geometry.metadata.get('navigation_fusion') or {}
        if proof.get('method') not in ('flat_static_map', 'flat_local_scan'):
            return False
        source = scene.geometry.layers.get('navigation_source')
        stamps = scene.geometry.layers.get('navigation_source_stamp')
        if source is None or stamps is None:
            return False
        meta=scene.geometry.metadata
        origin=np.asarray(meta['origin_xy'])
        maximum=origin+meta['resolution']*np.asarray(meta['shape'][::-1])
        raw = scene.geometry.layers['occupancy']
        centre,radius=record.xy,record.radius
        if np.any(centre-radius<origin) or np.any(centre+radius>=maximum):
            return False
        cells=circle_indices(scene.geometry,centre,radius)
        if not len(cells) or np.any(raw.flat[cells]==100) or np.any(source.flat[cells]!=LOCAL_FREE):
            return False
        seen=stamps.flat[cells]
        return bool(np.all(np.isfinite(seen) & (seen>record.stamp_s) & (seen<=scene.record['as_of'])))

    def observe(self, scene, model, *, now):
        """Consume a verified observation without moving its measurement time."""
        r = scene.record
        identity = tuple(r[key] for key in ('clock_domain', 'session_id', 'generation', 'frame_id'))
        if identity != self._identity or now < self._time - 1e-9:
            self.clear()
            self._identity, self._scene_stamp = identity, -np.inf
        self._time = now
        settings = self.settings
        lifetime = settings['max_track_age_s']
        # Expire even when the same scene is checked repeatedly.
        for key, record in list(self._records.items()):
            if now >= record.stamp_s + lifetime:
                del self._records[key]
        for stamp in list(self._overflow):
            if now >= stamp + lifetime:
                del self._overflow[stamp]
        objects = {tuple(obj['identity']): obj for obj in model.observed_objects}
        pose = self.geometry.pose(np.asarray(r['localization']['world_from_lidar']))
        reach = self.geometry.radius + self.speed * (settings['max_track_age_s'] + settings['hard_horizon_s'])
        fresh_tracks = [track for track in model.tracks if track['last_observed'] == model.origin
                        and track.get('state') in (None, 'observed')]
        active = {track['identity'] for track in fresh_tracks if model.origin == r['as_of']} | set(objects)
        if r['as_of'] < self._scene_stamp:
            active.clear()
        elif self._binding != r['input_fingerprint']:
            self._scene_stamp = r['as_of']
            self._binding = r['input_fingerprint']
            # Remember actual measurement times even in a delayed tracker packet.
            supports = {}
            if model.origin>self._people_stamp and fresh_tracks:
                self._people_stamp=model.origin
                for track in fresh_tracks:
                    key, stamp = track['identity'], track['last_observed']
                    supports[key] = PersonSupport(key,track['xy'].copy(),track['radius'],stamp,'measured_track')
            for key, obj in objects.items():
                radius = max(obj['radius_m'], settings['body_radius_m'])
                supports[key] = PersonSupport(key, np.array(obj['xy']), radius, scene.geometry.metadata['stamp_s'],
                                              'current_scan_circle')
            for record in supports.values():
                if now >= record.stamp_s + lifetime:
                    continue
                previous = self._records.get(record.identity)
                if (previous is None or record.stamp_s > previous.stamp_s
                        or record.stamp_s == previous.stamp_s and record.source == 'current_scan_circle'):
                    if np.linalg.norm(record.xy - pose[:2]) <= reach + record.radius:
                        if previous is None and len(self._records) >= settings['max_tracks']:
                            self._remember_overflow(record)
                        else:
                            self._records[record.identity] = record
                    elif previous is not None:
                        if np.linalg.norm(record.xy - pose[:2]) <= 2. * reach + record.radius:
                            self._records[record.identity] = record
                        else:
                            del self._records[record.identity]
            for key, record in list(self._records.items()):
                distant=np.linalg.norm(record.xy-pose[:2])>2.*reach+record.radius
                if distant or key not in active and self._cleared(scene,record):
                    del self._records[key]
            for stamp, record in list(self._overflow.items()):
                if self._cleared(scene,record):
                    del self._overflow[stamp]
        if any(np.linalg.norm(record.xy-pose[:2]) <= reach+record.radius for record in self._overflow.values()):
            raise ValueError('near_people_evidence_budget_exceeded')
        retained = [record for key, record in self._records.items() if key not in active
                    and np.linalg.norm(record.xy-pose[:2]) <= reach + 3. * record.radius]
        equivalent = {track['identity']: track for track in model.tracks
                      if track['velocity'] is None or not np.any(track['velocity'])}
        retained = [record for record in retained if not (record.identity in equivalent
                    and equivalent[record.identity]['radius'] >= record.radius
                    and np.allclose(equivalent[record.identity]['xy'],record.xy,rtol=0.,atol=1e-9))]
        return NearPeopleView(retained, settings)
