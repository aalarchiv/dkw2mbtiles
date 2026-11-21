# DKW2 → MBTiles converter

A small, self-contained Python tool that converts **WinGPS' DKW2 raster charts**
(`.dkw2`) into **MBTiles** files that any standard MBTiles viewer (desktop
GIS, web slippy maps, tile servers) can open directly.

The directory also contains `dkw2/`, a clean, documented Python package for
the DKW2 file format itself — use it as the base for your own DKW2 tools
(parsers, reprojectors, tile servers, …).

## What it does

- Reads a `.dkw2` chart whose calibration is spherical Mercator with
  R = 6378137 m — i.e. EPSG:3857 / Web Mercator — so conversion is pure
  rescaling, no reprojection. (Charts with slightly different x/y scales are
  handled too; the affine mapping is preserved.)
- Decodes the chart's own mip pyramid of 256×256 block-codec tiles and
  renders every output tile from the finest mip level that still exceeds the
  target resolution — the full chart bitmap is never held in memory.
- Writes an MBTiles 1.x file: SQLite with a `metadata` name/value table and
  PNG tiles in **TMS** row order (`scheme=tms` is written to the metadata).
- Output pixels are resampled with NEAREST, so they stay verbatim source
  colours and opaque tiles are written as **lossless palette PNGs** built
  from the tile's own colours (≤ 256 colours; 256-colour quantization only as
  a rare fallback). `--jpeg` switches to JPEG q85. This is typically 3–4×
  smaller than 32-bit RGBA PNGs.
- Carries over the chart metadata: standard MBTiles keys (`name`,
  `description`, `attribution`, `type`, `format`, `scheme`, `bounds`,
  `center`, `version`, `minzoom`, `maxzoom`) plus custom `dkw2_*` keys with
  everything else from the chart's info tag (set/module/chart ids, edition,
  producer, source, copyright owner/holder, datum, format version, pixel
  size, mip levels, m/px, native zoom, calibration points, border polygon,
  source file name/size).

## Layout

```
converter/
├── README.md               this file
├── dkw2mbtiles.py          command-line converter
├── dkw2/                   importable DKW2 library package
│   ├── __init__.py         public API (Chart, decode_tile, …)
│   ├── binary.py           little-endian reading helpers
│   ├── container.py        .dkw2 container: header, metadata tags, tile tables
│   ├── codec.py            256×256 block-codec tile decoder
│   ├── chart.py            Chart: georeferenced chart object, tile access
│   ├── mercator.py         spherical Web Mercator (EPSG:3857) helpers
│   ├── mbtiles.py          tile renderer + MBTiles writer + convert()
│   └── inspect.py          `python3 -m dkw2.inspect chart.dkw2` info tool
└── tests/
    └── test_dkw2.py        self-contained tests (no sample file needed)
```

The module docstrings of `container.py` and `codec.py` are the format
reference: header offsets, tag layouts, tile-table entries, and the tile
payload bitstream are documented there.

## Prerequisites

- Python 3.9 or newer
- `numpy` and `Pillow` — install with:

  ```bash
  pip install numpy pillow
  ```

No network access, database, or system libraries are needed at runtime; the
output is a single portable `.mbtiles` file.

## Usage

```bash
python3 converter/dkw2mbtiles.py <chart.dkw2> <out.mbtiles> [options]
```

| Option | Meaning | Default |
|---|---|---|
| `--minzoom N` | lowest zoom level to write | `0` |
| `--maxzoom N` | highest zoom level to write | derived from the chart's native resolution |
| `--maxzoom-mode floor\|ceil` | how the default maxzoom is derived: `floor` = finest zoom not finer than the source (no oversampling, smallest file); `ceil` = oversample one level to keep full native detail at the top zoom | `floor` |
| `--quantize` | force 256-colour quantization of opaque PNG tiles | off (lossless palette PNG) |
| `--jpeg` | write JPEG tiles (quality 85) instead of PNG | off |
| `--workers N` | worker processes for tile rendering | `1` |
| `-v` | debug logging | off |

Examples:

```bash
# basic conversion
python3 converter/dkw2mbtiles.py chart.dkw2 chart.mbtiles

# parallel rendering, explicit zoom range
python3 converter/dkw2mbtiles.py chart.dkw2 chart.mbtiles --minzoom 4 --maxzoom 12 --workers 8

# keep full native detail at the top zoom, JPEG tiles
python3 converter/dkw2mbtiles.py chart.dkw2 chart.mbtiles --maxzoom-mode ceil --jpeg
```

`minzoom`/`maxzoom` in the written metadata are always set to the zoom levels
that actually contain tiles, because viewers clamp rendering to the metadata
`maxzoom` and would show blank tiles above the real top level.

Inspect a chart file without converting:

```bash
python3 -m dkw2.inspect chart.dkw2            # from inside converter/
python3 converter/dkw2/inspect.py chart.dkw2 --tiles 10 --png /tmp/tiles
```

## Using the library in your own tools

Add `converter/` to `sys.path` (or run from inside `converter/`) and import
the `dkw2` package:

```python
import sys
sys.path.insert(0, "converter")

from dkw2 import Chart

with Chart("chart.dkw2") as chart:
    print(chart.bounds_lonlat())   # (lon_min, lat_min, lon_max, lat_max)
    print(chart.native_zoom())     # continuous slippy-map zoom of the source
    tile = chart.tile(0, 0, 0)     # full-resolution tile (0, 0)
    rgba = tile.as_array()         # (256, 256, 4) uint8 numpy array, true RGBA
    mip = chart.tile(3, 1, 2)      # mip level 3, tile (1, 2)

# lower level: raw container + codec
from dkw2 import Container, decode_tile
with Container("chart.dkw2") as c:
    print(c.header, c.info.chart_name, c.border)
    entry = c.level0_entries()[0]
    tile = decode_tile(c.read_tile_payload(entry))

# or just do the whole conversion from code
from dkw2.mbtiles import convert
stats = convert("chart.dkw2", "chart.mbtiles", workers=4)
print(stats.tiles, stats.minzoom, stats.maxzoom)
```

## Tests

```bash
python3 converter/tests/test_dkw2.py      # or: pytest converter/tests/
```

The tests build synthetic tiles and a synthetic `.dkw2` file, so no sample
chart is required.

## Scope

- Input: `.dkw2` files with the block-codec tile payload (the standard tile
  type) and an optional alpha mask; calibration in spherical Mercator
  metres (EPSG:3857) for the MBTiles conversion.
- Output: MBTiles 1.x, PNG (default) or JPEG tiles, TMS row order.
