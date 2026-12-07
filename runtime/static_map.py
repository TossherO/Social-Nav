"""Load the static asset and optional fixed annotations for a runtime session."""
from pathlib import Path
import numpy as np
import yaml
from perception.environment.storage import ROOT, StaticEnvironmentMap


def load_static_map(directory, catalog_path=None, *, ramp_regions=None):
    from decision.agent.passage_site import NORTH_DOOR_MAP_SNAPSHOT_ID, PASSAGE_IDS, passage_keepout_segments

    # A deployed scene can register fixed annotations beside its raster.
    # Read this binding even for direct runtime invocations using --static-map.
    directory = Path(directory).resolve()
    preset = directory.parent/'scene.yaml'
    if preset.is_file():
        scene = yaml.safe_load(preset.read_text())
        if isinstance(scene, dict) and scene.get('static_map') and (ROOT/scene['static_map']).resolve() == directory:
            if scene.get('catalog'):
                deployed_catalog = ROOT/scene['catalog']
                if catalog_path is not None and Path(catalog_path).resolve() != deployed_catalog.resolve():
                    raise ValueError('Semantic catalog differs from the deployed map scene')
                catalog_path = deployed_catalog
            if 'ramp_regions' in scene:
                if not scene.get('catalog'):
                    raise ValueError('Ramp regions require a bound semantic catalog')
                if ramp_regions is not None and ramp_regions != scene['ramp_regions']:
                    raise ValueError('Ramp regions differ from the deployed map scene')
                ramp_regions = scene['ramp_regions']
                if ramp_regions is None:
                    raise ValueError('Deployed ramp regions must contain semantic region IDs')
    if ramp_regions is not None:
        if (not isinstance(ramp_regions, list) or not ramp_regions or
                not all(isinstance(region, str) and region for region in ramp_regions) or
                len(set(ramp_regions)) != len(ramp_regions)):
            raise ValueError('ramp_regions requires distinct semantic region IDs')
        if catalog_path is None:
            raise ValueError('Ramp regions require a bound semantic catalog')
    if catalog_path is None:
        asset = StaticEnvironmentMap(directory)
        if asset.manifest['snapshot_id'] == NORTH_DOOR_MAP_SNAPSHOT_ID:
            raise ValueError('The stitched map requires its semantic catalog for assisted passages')
        return asset

    from decision.agent.adapters.shadow import load_catalog_map
    from decision.agent.tools.places import Catalog

    catalog = Catalog.load(catalog_path)
    catalog.require_complete()
    asset = load_catalog_map(catalog, directory=directory)
    asset.passage_keepout_segments = passage_keepout_segments(catalog)
    if (asset.manifest['snapshot_id'] == NORTH_DOOR_MAP_SNAPSHOT_ID and
            len(asset.passage_keepout_segments) != len(PASSAGE_IDS)):
        raise ValueError('The stitched map requires the north door and ground bump assisted passage annotations')
    if not asset.passage_keepout_segments and ramp_regions is None:
        return asset
    origin = np.asarray(asset.snapshot.metadata['origin_xy'])
    upper = origin + np.array(asset.snapshot.layers['occupancy'].shape[::-1])*asset.snapshot.metadata['resolution']
    for segment in asset.passage_keepout_segments:
        endpoints = np.asarray(segment)
        if (endpoints < origin).any() or (endpoints >= upper).any():
            raise ValueError('Assisted passage lies outside its bound static map')
    polygons = []
    for region in ramp_regions or ():
        if region not in catalog.regions:
            raise ValueError('Missing registered ramp region in semantic catalog: '+region)
        polygon = np.array(catalog.regions[region]['polygon'], dtype=float)
        if (polygon < origin).any() or (polygon >= upper).any():
            raise ValueError('Registered ramp lies outside its bound static map: '+region)
        polygon.flags.writeable = False
        polygons.append(polygon)
    asset.ramp_polygons = tuple(polygons)
    return asset
