"""Save manually edited static occupancy as a new source-bound map package."""
import copy
import hashlib
import json
from math import hypot
from numbers import Integral, Real
from pathlib import Path
from typing import NamedTuple

import numpy as np

from .context import REGISTERED_GROUND_ESTIMATES, fingerprint
from .layers import GridSnapshot, finish_evidence
from .storage import StaticEnvironmentMap, asset_reference, content_hash
from .export import _save_package


def source_binding(directory):
    directory = Path(directory)
    return {name: content_hash(directory/name) for name in ('manifest.yaml', 'layers.npz')}


_MAX_PATH_DISTANCE_M = .8
_MAX_REFERENCE_DISTANCE_M = .65
_MAX_NEAREST_DISTANCE_M = .55
_MAX_GROUND_SLOPE = .4
_HEIGHT_TOLERANCE_M = .025
_MAX_FIT_RMSE_M = .04
_MIN_GROUND_REFERENCES = 5
_FOUR_NEIGHBORS = ((-1, 0), (0, -1), (0, 1), (1, 0))
_GRID_FIELDS = ('origin_xy', 'resolution', 'shape')


class _GroundFit(NamedTuple):
    score: float
    height: float
    nearest_distance: float
    farthest_distance: float
    rmse: float
    slope: float
    neighbors: int
    adjacent: int
    direction: np.ndarray
    support_height: float
    interpolated: bool = False


def _ground_patches(reference, heights, max_height_step):
    """Group adjacent supported cells without crossing an abrupt height step."""
    pending = set(map(tuple, np.argwhere(reference)))
    for seed in sorted(pending):
        if seed not in pending:
            continue
        pending.remove(seed)
        patch = [seed]
        for y, x in patch:
            for dy, dx in _FOUR_NEIGHBORS:
                neighbor = (y + dy, x + dx)
                if neighbor in pending and abs(heights[neighbor] - heights[y, x]) <= max_height_step:
                    pending.remove(neighbor)
                    patch.append(neighbor)
        if len(patch) >= _MIN_GROUND_REFERENCES:
            yield np.asarray(patch)


def _fit_ground_patch(offsets, heights, resolution):
    distances = np.linalg.norm(offsets, axis=1)
    if distances.min() > _MAX_NEAREST_DISTANCE_M + 1e-9:
        return None
    design = np.column_stack((offsets, np.ones(len(distances))))
    weights = 1. / (distances**2 + resolution**2)
    robust_weights = weights
    for _ in range(3):
        scale = np.sqrt(robust_weights)
        coefficients, _, rank, _ = np.linalg.lstsq(design * scale[:, None], heights * scale, rcond=None)
        if rank < 3:
            return None
        residual = heights - design @ coefficients
        robust_weights = weights * np.minimum(1., _HEIGHT_TOLERANCE_M / np.maximum(abs(residual), 1e-12))
    slope = np.linalg.norm(coefficients[:2])
    rmse = np.sqrt(np.average(residual**2, weights=weights))
    if slope > _MAX_GROUND_SLOPE or rmse > _MAX_FIT_RMSE_M:
        return None
    # Restrict comparison to the closest support so a large distant patch cannot win on size alone.
    closest = np.argsort(distances, kind='stable')[:8]
    score = weights[closest].sum()
    direction = np.average(offsets[closest], axis=0, weights=weights[closest])
    return _GroundFit(score, coefficients[2], distances.min(), distances.max(), rmse, slope, len(distances),
                      np.count_nonzero(distances <= 1.001 * resolution), direction,
                      coefficients[2] + direction @ coefficients[:2])


def _interpolate_ground_patches(first, second):
    first_weight = first.score / (first.score + second.score)
    second_weight = 1. - first_weight
    height = first_weight * first.height + second_weight * second.height
    # Include the two surface predictions' disagreement in the estimated height error.
    rmse = np.sqrt(first_weight * (first.rmse**2 + (first.height - height)**2)
                   + second_weight * (second.rmse**2 + (second.height - height)**2))
    return first._replace(height=height, nearest_distance=min(first.nearest_distance, second.nearest_distance),
                          farthest_distance=max(first.farthest_distance, second.farthest_distance),
                          rmse=rmse, slope=max(first.slope, second.slope), neighbors=first.neighbors + second.neighbors,
                          interpolated=True)


def _estimate_ground_cell(free, reference, ground, center, resolution):
    from scipy.ndimage import binary_dilation

    steps = int(np.floor(_MAX_PATH_DISTANCE_M / resolution + 1e-9))
    radius = min(steps, int(np.ceil(_MAX_REFERENCE_DISTANCE_M / resolution)))
    start = np.maximum(center - radius, 0)
    end = np.minimum(center + radius + 1, free.shape)
    window = tuple(slice(lo, hi) for lo, hi in zip(start, end))
    relative = center - start
    reachable = np.zeros_like(free[window])
    reachable[tuple(relative)] = True
    if steps:
        reachable = binary_dilation(reachable, iterations=steps, mask=free[window])
    offsets = (np.indices(reachable.shape).transpose(1, 2, 0) - relative) * resolution
    local_reference = reference[window] & reachable & (np.linalg.norm(offsets, axis=2) <= _MAX_REFERENCE_DISTANCE_M + 1e-9)
    heights = ground[window].astype(float)
    candidates = []
    for patch in _ground_patches(local_reference, heights, _HEIGHT_TOLERANCE_M + resolution * _MAX_GROUND_SLOPE):
        index = tuple(patch.T)
        fit = _fit_ground_patch(offsets[index], heights[index], resolution)
        if fit is not None:
            candidates.append(fit)
    if not candidates:
        return None
    candidates.sort(key=lambda fit: fit.score, reverse=True)
    best = candidates[0]
    alternative = next((fit for fit in candidates[1:] if abs(fit.height - best.height) > _MAX_FIT_RMSE_M), None)
    if alternative is None:
        return best
    # In a wider gap, combine credible surfaces that bracket the cell when direct support is sparse.
    span = np.linalg.norm(best.direction - alternative.direction)
    max_height_change = _MAX_GROUND_SLOPE * span + best.rmse + alternative.rmse
    height_change = max(abs(best.height - alternative.height), abs(best.support_height - alternative.support_height))
    third_surface = any(fit is not alternative and fit.score >= best.score / 1.25
                        and abs(fit.height - best.height) > _MAX_FIT_RMSE_M
                        and abs(fit.height - alternative.height) > _MAX_FIT_RMSE_M
                        for fit in candidates[1:])
    if (best.adjacent + alternative.adjacent <= 1 and best.direction @ alternative.direction < 0
            and alternative.score >= best.score / 2.25 and height_change <= max_height_change
            and not third_surface):
        return _interpolate_ground_patches(best, alternative)
    if alternative.score >= best.score / 1.25:
        return None
    return best


def fit_manual_ground(layers, resolution, *, refit=False):
    """Estimate unsupported manual-free heights from nearby coherent measured ground."""
    cells = layers['occupancy']
    ground = layers['ground_z']
    supported = layers['ground_support']
    manual_edit = layers['manual_edit']
    free = cells == 0
    estimated = layers.get('ground_estimated', np.zeros(cells.shape, bool)).copy()
    measured = supported & np.isfinite(ground) & ~estimated
    target = free & manual_edit & ~measured
    if not refit:
        target &= ~estimated
    targets = np.argwhere(target)
    if not len(targets):
        return None
    if not np.isfinite(resolution) or resolution <= 0:
        raise ValueError('地图分辨率无效')
    reference = free & measured & ~manual_edit
    if 'ground_scan_unreliable' in layers:
        reference &= ~layers['ground_scan_unreliable']
    if not refit and np.count_nonzero(reference) < _MIN_GROUND_REFERENCES:
        raise ValueError('有效地面参考点不足，无法拟合人工空闲区域')

    invalid_support = int(supported[target].sum())
    refit_count = int(estimated[target].sum())
    distance = layers.get('ground_estimate_distance_m', np.full(cells.shape, np.nan, np.float32)).copy()
    rmse = layers.get('ground_estimate_rmse_m', np.full(cells.shape, np.nan, np.float32)).copy()
    supported[target] = False
    estimated[target] = False
    ground[target] = distance[target] = rmse[target] = np.nan
    fits = []
    for center in targets:
        fit = _estimate_ground_cell(free, reference, ground, center, resolution)
        if fit is not None:
            cell = tuple(center)
            ground[cell], distance[cell], rmse[cell] = fit.height, fit.nearest_distance, fit.rmse
            estimated[cell] = True
            fits.append(fit)
    layers.update(ground_estimated=estimated, ground_estimate_distance_m=distance, ground_estimate_rmse_m=rmse)

    report = dict(method='connected_weighted_local_plane', estimated_cells=len(fits),
                  unestimated_cells=len(targets) - len(fits), refit_cells=refit_count,
                  interpolated_cells=sum(fit.interpolated for fit in fits),
                  reference='previously_supported_nonmanual_free_cells', ground_support_changed=bool(invalid_support),
                  estimates_are_observations=False)
    if fits:
        report.update(neighbor_count=max(fit.neighbors for fit in fits),
                      max_nearest_distance_m=float(max(fit.nearest_distance for fit in fits)),
                      max_neighbor_distance_m=float(max(fit.farthest_distance for fit in fits)),
                      max_fit_rmse_m=float(max(fit.rmse for fit in fits)),
                      max_slope=float(max(fit.slope for fit in fits)))
    if invalid_support:
        report['invalid_support_cleared'] = invalid_support
    return report


def _registered_ground_record(evidence, metadata, eligible):
    """Bind reviewed point-cloud estimates to exact grid cells and verify their source file."""
    binding = {key: metadata.get(key) for key in ('snapshot_id', 'map_id', 'frame_id')}
    if (not isinstance(evidence, dict) or
            any(not value or evidence.get(key) != value for key, value in binding.items())):
        raise ValueError('点云估值与当前地图快照、地图标识或坐标系不匹配')
    source = evidence.get('source')
    if (not isinstance(source, dict) or
            any(not isinstance(source.get(key), str) or not source[key].strip()
                for key in ('path', 'sha256', 'method'))):
        raise ValueError('点云估值须提供已配准点云文件、SHA-256 和提取方法')
    path = Path(source['path']).expanduser().absolute()
    if not path.is_file() or content_hash(path) != source['sha256']:
        raise ValueError('已配准点云文件不存在或 SHA-256 不匹配')
    provenance = dict(file=asset_reference(path), sha256=source['sha256'], method=source['method'])
    if 'details' in source:
        if not isinstance(source['details'], dict):
            raise ValueError('点云估值来源说明须为 JSON 对象')
        provenance['details'] = json.loads(json.dumps(source['details'], ensure_ascii=False, allow_nan=False))

    entries = evidence.get('cells')
    if not isinstance(entries, (tuple, list)) or not entries:
        raise ValueError('点云估值须包含至少一个地图格')
    origin = np.asarray(metadata['origin_xy'])
    resolution = metadata['resolution']
    grid = {key: metadata[key] for key in _GRID_FIELDS}
    height, width = metadata['shape']
    cells = {}
    for entry in entries:
        if not isinstance(entry, dict):
            raise ValueError('点云估值格格式无效')
        xy = np.asarray(entry.get('xy'), dtype=float)
        if xy.shape != (2,) or not np.isfinite(xy).all():
            raise ValueError('点云估值格须提供以米为单位的有限 XY 坐标')
        col, row = np.floor((xy - origin) / resolution)
        if not (0 <= row < height and 0 <= col < width):
            raise ValueError('点云估值格超出地图范围')
        center = origin + (np.array([col, row]) + .5) * resolution
        if not np.allclose(xy, center, rtol=0, atol=resolution * 1e-6):
            raise ValueError('点云估值位置须为地图格中心')
        cell = int(row), int(col)
        if not eligible[cell] or cell in cells:
            raise ValueError('点云估值格须是无实测地面且互不重复的人工空闲格')
        count = entry.get('point_count')
        quality = {key: entry.get(key) for key in ('ground_z', 'nearest_distance_m', 'rmse_m')}
        quality['between_pass_rms_m'] = entry.get('between_pass_rms_m', 0.)
        if (isinstance(count, bool) or not isinstance(count, Integral) or count < _MIN_GROUND_REFERENCES or
                any(isinstance(value, bool) or not isinstance(value, Real)
                    for value in quality.values()) or
                not abs(quality['ground_z']) <= np.finfo(np.float32).max or
                not 0 <= quality['nearest_distance_m'] <= _MAX_NEAREST_DISTANCE_M or
                not 0 <= quality['rmse_m'] <= _MAX_FIT_RMSE_M or
                not 0 <= quality['between_pass_rms_m'] <= np.finfo(np.float32).max):
            raise ValueError('点云估值的高度、点数、最近点距离、拟合误差或采集趟间偏差无效')
        cells[cell] = dict(cell_yx=list(cell), xy=center.tolist(), point_count=int(count), applied=False,
                           **{key: float(value) for key, value in quality.items()})
    return dict(**binding, grid=grid, source=provenance, cells=[cells[cell] for cell in sorted(cells)])


def _apply_registered_ground(layers, record, estimation):
    applied = 0
    for entry in record['cells']:
        cell = tuple(entry['cell_yx'])
        entry['applied'] = not bool(layers['ground_estimated'][cell] or layers['ground_support'][cell])
        if entry['applied']:
            layers['ground_z'][cell] = entry['ground_z']
            layers['ground_estimate_distance_m'][cell] = entry['nearest_distance_m']
            layers['ground_estimate_rmse_m'][cell] = hypot(entry['rmse_m'], entry.get('between_pass_rms_m', 0.))
            layers['ground_estimated'][cell] = True
            applied += 1
    estimation['registered_point_cloud_cells'] = applied
    estimation['estimated_cells'] += applied
    estimation['unestimated_cells'] -= applied


def save_manual_map(source, output, occupancy, *, expected_binding, selection_provenance=None, fit_ground=False,
                    ground_evidence=None):
    """Save an occupancy edit, optionally importing reviewed registered point-cloud estimates.

    A supplied ground_evidence record replaces the previously attached record and
    requires fit_ground. Each estimate records the point count, within-pass
    fit RMSE in Z, and XY distance to the nearest accepted ground sample. The
    optional RMS of pass-specific heights relative to the estimate contributes
    in quadrature to the recorded height error.
    Refitting reuses retained sparse estimates when no new record is supplied.
    """
    if ground_evidence is not None and not fit_ground:
        raise ValueError('导入点云地面估值须同时启用人工格地面高度重算')
    source, output = Path(source).resolve(), Path(output).absolute()
    if output.exists() or output.is_symlink():
        raise FileExistsError('输出目录已存在，不能覆盖')
    if source == output.resolve() or source in output.resolve().parents:
        raise ValueError('输出不能位于源地图内部')
    if source_binding(source) != expected_binding:
        raise ValueError('源静态地图已改变，请重新打开编辑器')
    asset = StaticEnvironmentMap(source)
    original = asset.snapshot
    cells = np.asarray(occupancy)
    if cells.shape != tuple(original.metadata['shape']) or not np.isin(cells, (-1, 0, 100)).all():
        raise ValueError('静态地图状态或尺寸无效')
    changed = cells != original.layers['occupancy']
    existing_manual=original.layers.get('manual_edit',np.zeros(cells.shape,bool))
    old_estimates = original.layers.get('ground_estimated', np.zeros(cells.shape, bool))
    measured = original.layers['ground_support'] & np.isfinite(original.layers['ground_z']) & ~old_estimates
    needs_ground = (cells == 0) & ~measured
    refit_cells = existing_manual & needs_ground
    if not changed.any() and not (fit_ground and refit_cells.any()):
        raise ValueError('没有需要保存的地图状态修改')
    layers = {key: value.copy() for key, value in original.layers.items()}
    layers['occupancy'] = cells.astype(np.int8, copy=True)
    for name, value in (('observed', False), ('last_observed', np.nan), ('coverage', 0.),
                        ('obstacle_min_z', np.nan), ('obstacle_max_z', np.nan),
                        ('endpoint_count', 0), ('conditional_obstacle', False)):
        if name in layers:
            layers[name][changed] = value
    manual = layers.get('manual_edit', np.zeros(cells.shape, bool)).astype(bool, copy=True)
    manual[changed] = True
    assumed = layers.get('assumed_free', np.zeros(cells.shape, bool)).astype(bool, copy=True)
    assumed[changed] = cells[changed] == 0
    layers.update(manual_edit=manual, assumed_free=assumed)
    previous_evidence = original.metadata.get(REGISTERED_GROUND_ESTIMATES)
    evidence = None
    if ground_evidence is not None:
        evidence = _registered_ground_record(ground_evidence, original.metadata, manual & needs_ground)
    elif previous_evidence is not None:
        metadata = original.metadata
        if (previous_evidence['grid'] != {key: metadata[key] for key in _GRID_FIELDS} or
                any(previous_evidence[key] != metadata[key] for key in ('map_id', 'frame_id')) or
                fingerprint(previous_evidence) != metadata.get('manual_edit', {}).get('registered_ground_estimates_sha256')):
            raise ValueError('已保存的点云估值与地图绑定不匹配')
        eligible = manual & needs_ground
        evidence = copy.deepcopy(previous_evidence)
        evidence['cells'] = [entry for entry in evidence['cells'] if eligible[tuple(entry['cell_yx'])]]
        if not evidence['cells']:
            evidence = None
    if 'ground_estimated' in layers:
        invalid=layers['ground_estimated'] & (cells!=0)
        layers['ground_z'][invalid]=np.nan
        layers['ground_estimated'][invalid]=False
        for name in ('ground_estimate_distance_m','ground_estimate_rmse_m'):
            if name in layers:layers[name][invalid]=np.nan
    estimation = fit_manual_ground(layers, float(original.metadata['resolution']), refit=True) if fit_ground else None
    if estimation is not None and evidence is not None:
        _apply_registered_ground(layers, evidence, estimation)
    if not changed.any() and estimation is not None:
        previous = original.metadata.get('manual_edit', {}).get('ground_estimation', {})
        fit_layers = ('ground_z', 'ground_support', 'ground_estimated',
                      'ground_estimate_distance_m', 'ground_estimate_rmse_m')
        if evidence == previous_evidence and previous.get('method') == estimation['method'] and all(
                key in original.layers and
                np.allclose(original.layers[key][refit_cells], layers[key][refit_cells],
                            rtol=0, atol=0, equal_nan=True)
                for key in fit_layers):
            raise ValueError('人工格地面高度已按当前方法拟合，没有需要另存的变更')
    if 'survey_index' in layers:
        layers['survey_index'][changed] = -2
    derived = finish_evidence(layers['occupancy'], layers['observed'], layers['last_observed'],
        layers['coverage'], layers['obstacle_min_z'], layers['obstacle_max_z'],
        layers['ground_z'], layers['ground_support'], original.metadata['resolution'])
    if original.metadata.get('projection_strategy') in ('docker_assume_free', 'ground_relative_assume_free'):
        # The projection has no ray-observed free-space evidence.
        derived['unknown_distance'][:] = 0
        derived['frontier'][:] = False
    layers.update(derived)
    record = dict(source_snapshot_id=original.metadata['snapshot_id'], source_files=expected_binding,
                  source=asset_reference(source), edited_cells=int(changed.sum()),
                  manual_free_cells=int((changed & (cells == 0)).sum()),
                  manual_occupied_cells=int((changed & (cells == 100)).sum()),
                  manual_unknown_cells=int((changed & (cells == -1)).sum()),
                  cell_selection='map_cell_center', manual_free_is_observation=False)
    if selection_provenance is not None:
        record['selection_provenance'] = copy.deepcopy(selection_provenance)
    if estimation is not None:record['ground_estimation']=estimation
    if evidence is not None:
        record['registered_ground_estimates_sha256'] = fingerprint(evidence)
    digest = hashlib.sha256(json.dumps(record, sort_keys=True).encode()+cells.astype(np.int8).tobytes()+
                            layers['ground_z'].tobytes()).hexdigest()
    metadata = dict(original.metadata, snapshot_id='manual_static:'+digest, manual_edit=record,
                    manual_free_cells_total=int((manual & (cells == 0)).sum()))
    if evidence is None:
        metadata.pop(REGISTERED_GROUND_ESTIMATES, None)
    else:
        metadata[REGISTERED_GROUND_ESTIMATES] = evidence
    if 'survey_index' in layers:
        metadata['survey_index_meaning'] = 'zero_based_manifest_sources_minus_one_final_map_endpoints_minus_two_manual_edit'
    if 'conditional_obstacle' in layers:
        metadata['conditional_obstacle_cells'] = int(layers['conditional_obstacle'].sum())
    snapshot = GridSnapshot(metadata, layers)
    source_info = copy.deepcopy(asset.manifest['source'])
    source_info['manual_edit'] = record
    limitations = list(asset.manifest.get('limitations', []))
    if 'manual_free_not_sensor_observation' not in limitations:
        limitations.append('manual_free_not_sensor_observation')
    if 'ground_estimated' in layers:
        metadata['ground_estimated_cells']=int(layers['ground_estimated'].sum())
    if 'ground_estimated' in layers and layers['ground_estimated'].any():
        if 'estimated_ground_not_sensor_observation' not in limitations:
            limitations.append('estimated_ground_not_sensor_observation')
    if source_binding(source) != expected_binding:
        raise ValueError('源静态地图在编辑过程中发生变化')
    return _save_package(snapshot, output, source_info, asset.manifest['configuration'],
                         metadata['frame_id'], asset.manifest.get('bound_final_keyframes', 0), True, limitations)
