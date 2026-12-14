"""Map annotations and footprint clearance for registered round tables."""
import math

import numpy as np


def validate_round_table(table):
    if not isinstance(table, dict) or set(table) != {'id', 'map_id', 'center_xy_m', 'radius_m'}:
        raise ValueError('Invalid round table geometry')
    center = table['center_xy_m']
    if (not all(isinstance(table[k], str) and table[k] for k in ('id', 'map_id')) or
            not isinstance(center, list) or len(center) != 2 or
            not all(type(n) in (int, float) and math.isfinite(n) for n in [*center, table['radius_m']]) or
            table['radius_m'] <= 0):
        raise ValueError('Round table requires a finite center and positive radius in metres')


def round_clearance(table, polygon):
    """Return the minimum distance from the vehicle footprint to the tabletop perimeter."""
    vertices = np.asarray(polygon) - np.asarray(table['center_xy_m'])
    edges = np.roll(vertices, -1, axis=0) - vertices
    cross = edges[:, 0]*vertices[:, 1] - edges[:, 1]*vertices[:, 0]
    if (cross >= 0).all() or (cross <= 0).all():
        return -table['radius_m']
    fraction = np.clip(-(vertices*edges).sum(axis=1)/(edges*edges).sum(axis=1), 0, 1)
    nearest = vertices + fraction[:, None]*edges
    return float(np.linalg.norm(nearest, axis=1).min() - table['radius_m'])
