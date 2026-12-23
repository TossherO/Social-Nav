"""Load the static asset and optional fixed annotations for a runtime session."""
from pathlib import Path
import numpy as np
import yaml
from perception.environment.storage import ROOT, StaticEnvironmentMap


def load_static_map(directory, catalog_path=None, *, ramp_regions=None, parking_regions=None,
                    no_long_obstacle_regions=None, ground_adjustment_regions=None):
    from decision.agent.passage_site import NORTH_DOOR_MAP_SNAPSHOT_ID, PASSAGE_IDS, RIDGE_ID, passage_sites

    # A deployed scene can register fixed annotations beside its raster.
    # Read this binding even for direct runtime invocations using --static-map.
    directory = Path(directory).resolve()
    registered = dict(ramp_regions=ramp_regions, parking_regions=parking_regions, ground_adjustment_regions=ground_adjustment_regions,
                      no_long_obstacle_regions=no_long_obstacle_regions)
    preset = directory.parent/'scene.yaml'
    if preset.is_file():
        scene = yaml.safe_load(preset.read_text())
        if isinstance(scene, dict) and scene.get('static_map') and (ROOT/scene['static_map']).resolve() == directory:
            if scene.get('catalog'):
                deployed_catalog = ROOT/scene['catalog']
                if catalog_path is not None and Path(catalog_path).resolve() != deployed_catalog.resolve():
                    raise ValueError('Semantic catalog differs from the deployed map scene')
                catalog_path = deployed_catalog
            for key in registered:
                if key not in scene:
                    continue
                if not scene.get('catalog'):
                    raise ValueError(key+' requires a bound semantic catalog')
                if registered[key] is not None and registered[key] != scene[key]:
                    raise ValueError('Values for '+key+' differ from the deployed map scene')
                if scene[key] is None:
                    raise ValueError(key+' must contain semantic region IDs')
                registered[key] = scene[key]
    for key, regions in registered.items():
        if regions is None:
            continue
        if (not isinstance(regions, list) or not regions or
                not all(isinstance(region, str) and region for region in regions) or
                len(set(regions)) != len(regions)):
            raise ValueError(key+' requires distinct semantic region IDs')
        if catalog_path is None:
            raise ValueError(key+' requires a bound semantic catalog')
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
    sites = passage_sites(catalog)
    asset.passage_keepout_segments = tuple(site.segment for site in sites.values())
    asset.follow_passage_site = sites.get(RIDGE_ID)
    if (asset.manifest['snapshot_id'] == NORTH_DOOR_MAP_SNAPSHOT_ID and
            len(asset.passage_keepout_segments) != len(PASSAGE_IDS)):
        raise ValueError('The stitched map requires the north door and ground bump assisted passage annotations')
    if not asset.passage_keepout_segments and not any(registered.values()):
        return asset
    origin = np.asarray(asset.snapshot.metadata['origin_xy'])
    upper = origin + np.array(asset.snapshot.layers['occupancy'].shape[::-1])*asset.snapshot.metadata['resolution']
    for segment in asset.passage_keepout_segments:
        endpoints = np.asarray(segment)
        if (endpoints < origin).any() or (endpoints >= upper).any():
            raise ValueError('Assisted passage lies outside its bound static map')
    polygons = {}
    for key, regions in registered.items():
        selected = []
        for region in regions or ():
            if region not in catalog.regions:
                region_type = key.rsplit('_', 1)[0].replace('_', ' ')
                raise ValueError(f'Missing registered {region_type} region: {region}')
            if key == 'parking_regions' and (region in (registered['ramp_regions'] or ()) or region in PASSAGE_IDS):
                raise ValueError('Invalid registered parking region: '+region)
            polygon = np.array(catalog.regions[region]['polygon'], dtype=float)
            if (polygon < origin).any() or (polygon >= upper).any():
                raise ValueError('Registered region lies outside its bound static map: '+region)
            polygon.flags.writeable = False
            selected.append(polygon if key == 'ramp_regions' else tuple(map(tuple, polygon.tolist())))
        polygons[key] = tuple(selected)
    asset.ramp_polygons = polygons['ramp_regions']
    asset.ground_adjustment_polygons = polygons['ground_adjustment_regions']
    # Raster labels are one-based, in catalog registration order.
    surfaces = registered['ground_adjustment_regions'] or ()
    if asset.manifest['snapshot_id'] == NORTH_DOOR_MAP_SNAPSHOT_ID and 'platform' in surfaces:
        asset.platform_label = surfaces.index('platform') + 1
    asset.parking_polygons = polygons['parking_regions']
    asset.no_long_obstacle_polygons = polygons['no_long_obstacle_regions']
    return asset
