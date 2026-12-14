"""Paths used by offline tests, independent of the module being tested."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
VEHICLE_CONFIG = ROOT / 'configs/wheelchair_vehicle.yaml'
_PLANNING_BUILD = ROOT / 'outputs/runtime/build/planning'
POSE_SEARCH_LIBRARY = _PLANNING_BUILD / 'libsocial_nav_pose_search.so'
CUDA_COLLISION_LIBRARY = _PLANNING_BUILD / 'libsocial_nav_collision_cuda.so'
