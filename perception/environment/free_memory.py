"""Read confirmed-free evidence saved by the earlier local mapper."""
import numpy as np


LAYER = 'confirmed_free_stamp'


def remembered_free(scene, *, asset=None, now=None):
    """Return causal remembered fields for planning and decision consumers."""
    snapshot = scene.geometry
    record = snapshot.metadata.get('confirmed_free_memory')
    if record is None:
        return None
    stamp = scene.record['as_of']
    association = scene.record['prior']
    if not association.get('valid'):
        return None
    key = record['identity']
    measured = association.get('measurement_stamp_s')
    if (key[:8]!=[scene.record['session_id'],scene.record['generation'],scene.record['frame_id'],
                  association['map_id'],association['map_frame'],association.get('association_session'),
                  association.get('association_generation'),association.get('map_revision')] or
            record['as_of']!=stamp or measured is None or
            not 0<=(stamp if now is None else now)-measured<=snapshot.metadata['navigation_fusion']['max_association_age_s']):
        return None
    if asset is not None and key[8:]!=[asset.manifest['snapshot_id'],asset.manifest['layers_sha256']]:
        return None
    values = snapshot.layers[LAYER]
    if (values.dtype!=np.float64 or values.shape!=snapshot.layers['occupancy'].shape or
            np.isnan(values).any() or np.any(values>stamp)):
        raise ValueError('Invalid confirmed-free evidence')
    return values
