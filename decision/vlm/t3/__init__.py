"""Direct T3 pose selection and offline review of saved scenes."""


POSE_REJECTION_REASONS = frozenset((
    'goal_occupied', 'goal_footprint_occupied', 'goal_footprint_outside',
    'returned_path_occupied', 'no_curvature_route', 'disconnected_search_region',
    'seating_local_footprint_occupied', 'seating_local_footprint_outside',
    'seating_local_path_occupied', 'seating_local_path_outside',
    'seating_view_current_path_occupied', 'seating_pose_too_close_to_table',
    'seating_view_too_similar_to_current',
))


def table_keepout_circle(table):
    """Map-frame circle carried by reference requests for the registered table."""
    return dict(center_xy_m=list(table['center_xy_m']), radius_m=table['radius_m'])
