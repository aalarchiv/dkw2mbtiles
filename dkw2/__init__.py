"""dkw2 — a small, dependency-light library for DKW2 raster charts.

DKW2 (``.dkw2``) is a tiled raster nautical chart format: a grid of 256x256
pixel tiles at full resolution plus a mip pyramid, georeferenced with two
pixel <-> spherical-Mercator calibration points.

Modules:

- :mod:`dkw2.binary`    — little-endian reading helpers.
- :mod:`dkw2.container` — the ``.dkw2`` container: header, metadata tags,
  tile tables.  The module docstring documents the file layout.
- :mod:`dkw2.codec`     — decoder for the 256x256 block-codec tiles.
  The module docstring documents the tile payload layout.
- :mod:`dkw2.chart`     — :class:`Chart`: a georeferenced chart object with
  bounds and decoded tile access.
- :mod:`dkw2.mercator`  — spherical Web Mercator (EPSG:3857) helpers.
- :mod:`dkw2.mbtiles`   — DKW2 -> MBTiles conversion (renderer + writer).

Typical use::

    from dkw2 import Chart

    with Chart("chart.dkw2") as chart:
        print(chart.bounds_lonlat(), chart.native_zoom())
        tile = chart.tile(0, 0, 0)          # full-resolution tile (0, 0)
        rgba = tile.as_array()              # (256, 256, 4) uint8 numpy array

Convert a chart to MBTiles from the command line with
``converter/dkw2mbtiles.py`` (see ``converter/README.md``), or in code::

    from dkw2.mbtiles import convert
    convert("chart.dkw2", "chart.mbtiles", workers=4)
"""

from .binary import Reader
from .chart import Chart, MipLevel
from .codec import BitReader, DecodedTile, decode_tile
from .container import (
    MAGIC,
    ChartInfo,
    Container,
    Dkw2FormatError,
    Header,
    TileEntry,
    unmask_tag,
)
from .mercator import RADIUS, WORLD_SIZE

__version__ = "1.0.0"

__all__ = [
    "BitReader",
    "Chart",
    "ChartInfo",
    "Container",
    "DecodedTile",
    "Dkw2FormatError",
    "Header",
    "MAGIC",
    "MipLevel",
    "RADIUS",
    "Reader",
    "TileEntry",
    "WORLD_SIZE",
    "decode_tile",
    "unmask_tag",
    "__version__",
]
