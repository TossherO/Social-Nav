"""Offline CPU voxel evidence through the native C ABI."""
import ctypes as C
from pathlib import Path

import numpy as np


# Match the native PointEvidence values. Unconfirmed hits age like person hits,
# while remaining part of the collision geometry.
MOVABLE_PERSON_HIT = 1
UNCONFIRMED_HIT = 2


class VoxelBudgetExceeded(RuntimeError):
    """The native occupancy backend discarded its voxel evidence."""


class OccupancyTree:
    def __init__(self, resolution, library=None, *, backend='cpu'):
        if backend != 'cpu':
            raise ValueError('Offline occupancy uses the CPU backend')
        root = Path(__file__).resolve().parents[2]
        name = 'libsocial_nav_occupancy.so'
        standalone = root/'outputs/perception/build/static_occupancy'/name
        ros_workspace = root/'outputs/perception/ros1_ws/devel/lib'/name
        path = Path(library) if library else (standalone if standalone.is_file() else ros_workspace)
        if not path.is_file():
            raise RuntimeError('Build the offline CPU occupancy library first: '+str(path))
        self.lib = lib = C.CDLL(str(path))
        fp, dp = C.POINTER(C.c_float), C.POINTER(C.c_double)
        lib.sn_occupancy_new.argtypes, lib.sn_occupancy_new.restype = [C.c_double], C.c_void_p
        lib.sn_occupancy_free.argtypes = [C.c_void_p]
        lib.sn_occupancy_error.restype = C.c_char_p
        lib.sn_occupancy_update.argtypes = [C.c_void_p, fp, C.c_int, dp, fp, dp, C.c_double,
                                           C.c_double, C.c_double, C.c_int, C.c_int]
        if hasattr(lib, 'sn_occupancy_update_masked'):
            lib.sn_occupancy_update_masked.argtypes = lib.sn_occupancy_update.argtypes + [C.POINTER(C.c_uint8), C.c_double, C.c_int]
        lib.sn_occupancy_size.argtypes = [C.c_void_p]
        lib.sn_occupancy_read.argtypes = [C.c_void_p, fp, C.c_int, C.c_double]
        self.ptr = lib.sn_occupancy_new(resolution)
        if not self.ptr:
            raise RuntimeError(lib.sn_occupancy_error().decode())

    def close(self):
        if self.ptr:
            self.lib.sn_occupancy_free(self.ptr)
            self.ptr = None

    def update(self, points, origin, bounds, stamp, config, rays=True, ray_origins=None, *, read=True,
               transient_mask=None, transient_ttl=None, omit_transient=False):
        points = np.ascontiguousarray(points, dtype=np.float32)
        origin = np.ascontiguousarray(origin, dtype=np.float64)
        box = np.ascontiguousarray(bounds, dtype=np.float64)
        if (points.ndim != 2 or points.shape[1] != 3 or origin.shape != (3,) or box.shape != (6,)
                or not np.isfinite(points).all() or not np.isfinite(origin).all()
                or not np.isfinite(box).all() or not np.isfinite(stamp)):
            raise ValueError('Invalid occupancy observation')
        stride = max(1, int(np.ceil(len(points)/config['max_rays']))) if rays else 0
        origins = None
        if ray_origins is not None:
            origins = np.ascontiguousarray(ray_origins,dtype=np.float32)
            if origins.shape != points.shape or not np.isfinite(origins).all():
                raise ValueError('Ray origins must match the point observations')
        arguments = [self.ptr, points.ctypes.data_as(C.POINTER(C.c_float)), len(points),
            origin.ctypes.data_as(C.POINTER(C.c_double)),
            origins.ctypes.data_as(C.POINTER(C.c_float)) if origins is not None else None,
            box.ctypes.data_as(C.POINTER(C.c_double)), stamp,
            config['voxel_ttl_s'], config['max_range_m'], stride,
            config['max_voxels'] if 'max_voxels' in config else config['static']['max_voxels']]
        lifetime = config.get('obstacle_ttl_s', config['voxel_ttl_s'])
        invalidate = config.get('hit_invalidates_free',False)
        if type(invalidate) is not bool:
            raise ValueError('hit_invalidates_free must be boolean')
        if hasattr(self.lib,'sn_occupancy_hit_invalidates_free'):
            method=self.lib.sn_occupancy_hit_invalidates_free
            method.argtypes=[C.c_void_p,C.c_int]
            method(self.ptr,int(invalidate))
        elif invalidate:
            raise RuntimeError('Rebuild the environment library for hit invalidation')
        if hasattr(self.lib, 'sn_occupancy_obstacle_lifetime'):
            method = self.lib.sn_occupancy_obstacle_lifetime
            method.argtypes = [C.c_void_p, C.c_double]
            if method(self.ptr, lifetime) < 0:
                raise RuntimeError(self.lib.sn_occupancy_error().decode())
        elif lifetime != config['voxel_ttl_s']:
            raise RuntimeError('Rebuild the environment library for separate obstacle expiration')
        if transient_mask is None:
            n = self.lib.sn_occupancy_update(*arguments)
        else:
            mask = np.ascontiguousarray(transient_mask, dtype=np.uint8)
            if (mask.shape != (len(points),) or (mask > UNCONFIRMED_HIT).any() or
                    transient_ttl is None or not np.isfinite(transient_ttl) or transient_ttl < 0):
                raise ValueError('Invalid transient point mask/lifetime')
            if not hasattr(self.lib, 'sn_occupancy_update_masked'):
                raise RuntimeError('Rebuild the environment occupancy library for transient point masks')
            if (not hasattr(self.lib, 'sn_occupancy_uncertain_person_hits')
                    and (mask == UNCONFIRMED_HIT).any()):
                raise RuntimeError('Rebuild the environment occupancy library for short-lived collision hits')
            n = self.lib.sn_occupancy_update_masked(*arguments, mask.ctypes.data_as(C.POINTER(C.c_uint8)),
                                                   transient_ttl, int(omit_transient))
        if n < 0:
            reason = self.lib.sn_occupancy_error().decode()
            if reason == 'Occupancy voxel budget exceeded; map was reset to unknown':
                raise VoxelBudgetExceeded(reason)
            raise RuntimeError(reason)
        return self.snapshot(stamp) if read else n

    def snapshot(self, stamp):
        n = self.lib.sn_occupancy_size(self.ptr)
        if n < 0 or not np.isfinite(stamp):
            raise ValueError('Invalid occupancy snapshot time/size')
        values = np.empty((n,5), dtype=np.float32)
        count = self.lib.sn_occupancy_read(self.ptr, values.ctypes.data_as(C.POINTER(C.c_float)), n, stamp)
        if count < 0:
            raise RuntimeError(self.lib.sn_occupancy_error().decode())
        return values[:count]

    def enable_static_review(self, interval, margin):
        """Opt-in CPU evidence counts for offline export, never online expiration."""
        if not hasattr(self.lib, 'sn_occupancy_enable_static_review'):
            raise RuntimeError('Rebuild the CPU environment library for offline static review')
        method = self.lib.sn_occupancy_enable_static_review
        method.argtypes = [C.c_void_p, C.c_double, C.c_double]
        if method(self.ptr, interval, margin) < 0:
            raise RuntimeError(self.lib.sn_occupancy_error().decode())

    def enable_static_retention(self):
        """Skip redundant expiry scans only for fixed-bounds full-survey fusion."""
        if not hasattr(self.lib, 'sn_occupancy_enable_static_retention'):
            return False  # Older native libraries retain the exact original behavior.
        method = self.lib.sn_occupancy_enable_static_retention
        method.argtypes = [C.c_void_p]
        if method(self.ptr) < 0:
            raise RuntimeError(self.lib.sn_occupancy_error().decode())
        return True

    def static_votes(self, points):
        points = np.ascontiguousarray(points, dtype=np.float32)
        if points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all():
            raise ValueError('Static review requires finite Nx3 points')
        if not hasattr(self.lib, 'sn_occupancy_static_votes'):
            raise RuntimeError('Rebuild the CPU environment library for offline static review')
        votes = np.empty((len(points), 2), np.int32)
        method = self.lib.sn_occupancy_static_votes
        method.argtypes = [C.c_void_p, C.POINTER(C.c_float), C.c_int, C.POINTER(C.c_int32)]
        n = method(self.ptr, points.ctypes.data_as(C.POINTER(C.c_float)), len(points),
                   votes.ctypes.data_as(C.POINTER(C.c_int32)))
        if n < 0:
            raise RuntimeError(self.lib.sn_occupancy_error().decode())
        return votes
