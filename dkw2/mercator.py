"""Spherical Web Mercator (EPSG:3857) helpers.

DKW2 charts calibrated for web use store their georeference in spherical
Mercator metres on a sphere of radius R = 6378137 m — exactly EPSG:3857.
The whole world spans ``2 * pi * R`` metres in both axes.
"""

from __future__ import annotations

import math

#: Sphere radius used by EPSG:3857, in metres.
RADIUS = 6378137.0

#: Width/height of the world in Mercator metres.
WORLD_SIZE = 2.0 * math.pi * RADIUS


def lon_to_x(lon: float) -> float:
    """Longitude (degrees) -> Mercator x (metres)."""
    return math.radians(lon) * RADIUS


def lat_to_y(lat: float) -> float:
    """Latitude (degrees) -> Mercator y (metres)."""
    lat = max(-85.05112878, min(85.05112878, lat))
    return RADIUS * math.log(math.tan(math.pi / 4 + math.radians(lat) / 2))


def x_to_lon(x: float) -> float:
    """Mercator x (metres) -> longitude (degrees)."""
    return math.degrees(x / RADIUS)


def y_to_lat(y: float) -> float:
    """Mercator y (metres) -> latitude (degrees)."""
    return math.degrees(2 * math.atan(math.exp(y / RADIUS)) - math.pi / 2)


def tile_size_m(z: int) -> float:
    """Edge length of one slippy-map tile at zoom ``z``, in Mercator metres."""
    return WORLD_SIZE / (1 << z)


def mpp_at_zoom(z: int, tile_px: int = 256) -> float:
    """Metres per pixel at zoom ``z`` for ``tile_px``-sized tiles."""
    return tile_size_m(z) / tile_px


def zoom_for_mpp(mpp: float, tile_px: int = 256) -> float:
    """Continuous zoom level whose pixels are ``mpp`` metres wide."""
    return math.log2(WORLD_SIZE / (tile_px * mpp))
