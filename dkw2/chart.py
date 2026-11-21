"""Georeferenced view of a DKW2 chart: :class:`Chart`.

Wraps :class:`dkw2.container.Container` with the chart's calibration
(two pixel <-> Mercator-metre points), the mip-pyramid layout, and decoded
tile access via :mod:`dkw2.codec`.

The calibration is a plain affine mapping from pixels to spherical Mercator
metres (EPSG:3857).  The two axes usually have the same scale; if a chart
has slightly different x/y scales both are preserved.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

from . import mercator
from .codec import DecodedTile, decode_tile
from .container import Container, Dkw2FormatError, TileEntry


@dataclass(frozen=True)
class MipLevel:
    """Geometry of one mip level (level 0 is the full-resolution base grid)."""

    level: int          # 0 = base level, 1..mip_levels-1 = downscaled levels
    first_tile: int     # index of the level's first tile in table B (level > 0)
    tiles_x: int        # tiles per row
    tiles_y: int        # tiles per column
    width: int          # level size in pixels
    height: int


class Chart:
    """An open DKW2 chart with calibration, bounds and tile access.

    Usage::

        with Chart("chart.dkw2") as chart:
            print(chart.bounds_lonlat())
            tile = chart.tile(0, 0, 0)        # level 0, tile (0, 0)
            rgba = tile.as_array()            # (256, 256, 4) uint8
    """

    def __init__(self, path: str) -> None:
        self.container = Container(path)
        h = self.container.header
        self.path = path
        self.version_dword = h.version_dword
        self.width = h.width
        self.height = h.height
        self.mip_levels = h.mip_levels
        self.info = self.container.info
        self.border = self.container.border
        self._level0_entries: Optional[list[TileEntry]] = None
        self._mip_entries: Optional[list[TileEntry]] = None
        self.levels = self._build_level_layout()
        self._derive_georeference()

    # -- lifecycle ---------------------------------------------------------
    def close(self) -> None:
        self.container.close()

    def __enter__(self) -> "Chart":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    # -- pyramid layout ----------------------------------------------------
    def _build_level_layout(self) -> list[MipLevel]:
        """Compute the tile grid of every level.

        Level 0 covers the full image; level k halves both axes
        (``max(1, size >> k)``).  Levels 1..mip_levels-1 are stored
        consecutively in tile table B.
        """
        levels = [
            MipLevel(
                level=0,
                first_tile=0,
                tiles_x=math.ceil(self.width / 256),
                tiles_y=math.ceil(self.height / 256),
                width=self.width,
                height=self.height,
            )
        ]
        n = 0
        for k in range(1, self.mip_levels):
            w_k = max(1, self.width >> k)
            h_k = max(1, self.height >> k)
            nx = math.ceil(w_k / 256)
            ny = math.ceil(h_k / 256)
            levels.append(MipLevel(k, n, nx, ny, w_k, h_k))
            n += nx * ny
        if n != self.container.header.table_b_count:
            raise Dkw2FormatError(
                f"mip layout mismatch: computed {n} mip tiles, "
                f"table B holds {self.container.header.table_b_count}"
            )
        return levels

    # -- georeference ------------------------------------------------------
    def _derive_georeference(self) -> None:
        cal = self.info.calibration
        if len(cal) < 2:
            raise Dkw2FormatError("chart info tag has no usable calibration")
        a, b = cal[0], cal[1]
        if b.px == a.px or b.py == a.py:
            raise Dkw2FormatError("degenerate calibration points")
        self.mpp_x = (b.merc_x - a.merc_x) / (b.px - a.px)   # metres per pixel, x
        self.mpp_y = -(b.merc_y - a.merc_y) / (b.py - a.py)  # metres per pixel, y (north up)
        if self.mpp_x <= 0 or self.mpp_y <= 0:
            raise Dkw2FormatError("degenerate calibration (non-positive scale)")
        self.mpp = self.mpp_x  # nominal scale, used for zoom computations
        # Mercator coordinates of the top-left pixel (px=0, py=0).
        self.merc_x0 = a.merc_x - a.px * self.mpp_x
        self.merc_y0 = a.merc_y + a.py * self.mpp_y
        self.bounds_3857 = (
            self.merc_x0,
            self.merc_y0 - self.height * self.mpp_y,
            self.merc_x0 + self.width * self.mpp_x,
            self.merc_y0,
        )

    def bounds_lonlat(self) -> tuple[float, float, float, float]:
        """Chart bounds as ``(lon_min, lat_min, lon_max, lat_max)`` in degrees."""
        x0, y0, x1, y1 = self.bounds_3857
        return (
            mercator.x_to_lon(x0),
            mercator.y_to_lat(y0),
            mercator.x_to_lon(x1),
            mercator.y_to_lat(y1),
        )

    def native_zoom(self) -> float:
        """Continuous slippy-map zoom level matching the chart's resolution."""
        return mercator.zoom_for_mpp(self.mpp)

    # -- tile access -------------------------------------------------------
    def _level0_entries_cached(self) -> list[TileEntry]:
        if self._level0_entries is None:
            self._level0_entries = self.container.level0_entries()
        return self._level0_entries

    def _mip_entries_cached(self) -> list[TileEntry]:
        if self._mip_entries is None:
            self._mip_entries = self.container.mip_entries()
        return self._mip_entries

    def entry(self, level: int, tx: int, ty: int) -> TileEntry:
        """Tile-table entry for tile ``(tx, ty)`` of pyramid ``level``."""
        lv = self.levels[level]
        if not (0 <= tx < lv.tiles_x and 0 <= ty < lv.tiles_y):
            raise IndexError(
                f"tile ({tx}, {ty}) outside level {level} grid {lv.tiles_x}x{lv.tiles_y}"
            )
        if level == 0:
            return self._level0_entries_cached()[ty * lv.tiles_x + tx]
        return self._mip_entries_cached()[lv.first_tile + ty * lv.tiles_x + tx]

    def tile(self, level: int, tx: int, ty: int) -> DecodedTile:
        """Decode tile ``(tx, ty)`` of pyramid ``level`` (0 = full resolution).

        All tile payloads are decoded with the block codec; the codec nibble
        of the tile-table flags is available via :meth:`entry` for tools that
        need to distinguish tile variants.
        """
        entry = self.entry(level, tx, ty)
        payload = self.container.read_tile_payload(entry)
        return decode_tile(payload, want_alpha=entry.has_alpha_flag or None)

    def rgba(self, level: int, tx: int, ty: int) -> bytes:
        """Raw RGBA bytes of tile ``(tx, ty)`` of pyramid ``level``."""
        return self.tile(level, tx, ty).rgba

    def __repr__(self) -> str:
        return (
            f"Chart({self.path!r}: {self.width}x{self.height}px, mpp={self.mpp:.3f}, "
            f"native z={self.native_zoom():.2f})"
        )
