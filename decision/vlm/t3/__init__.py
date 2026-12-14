"""Direct T3 pose selection and offline review of saved scenes."""


def table_keepout_circle(table):
    """Map-frame circle carried by reference requests for the registered table."""
    return dict(center_xy_m=list(table['center_xy_m']), radius_m=table['radius_m'])
