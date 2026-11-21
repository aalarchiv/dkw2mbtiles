#!/usr/bin/env python3
"""dkw2mbtiles — convert a DKW2 raster chart to an MBTiles file.

Reads a ``.dkw2`` chart whose calibration is spherical Mercator with
R = 6378137 m (EPSG:3857 / Web Mercator) and writes an MBTiles file (SQLite,
PNG or JPEG tiles, TMS row order) that any standard MBTiles viewer can open.

Usage:
    python3 dkw2mbtiles.py <chart.dkw2> <out.mbtiles> [options]

Options:
    --minzoom N             lowest zoom level to write (default 0)
    --maxzoom N             highest zoom level to write (default: derived
                            from the chart's native resolution)
    --maxzoom-mode M        how the default maxzoom is derived:
                            floor (default) = finest zoom not finer than the
                            source (no oversampling, smallest file);
                            ceil = oversample one level to keep full native
                            detail at the top zoom
    --quantize              force 256-colour quantization of PNG tiles
                            (default: lossless palette PNG from the tile's
                            own colours)
    --jpeg                  write JPEG tiles (quality 85) instead of PNG
    --workers N             worker processes for tile rendering (default 1)

Examples:
    python3 dkw2mbtiles.py chart.dkw2 chart.mbtiles
    python3 dkw2mbtiles.py chart.dkw2 chart.mbtiles --maxzoom 12 --workers 8
    python3 dkw2mbtiles.py chart.dkw2 chart.mbtiles --maxzoom-mode ceil --jpeg

See README.md in this directory for details, and the dkw2 package for using
the format parser as a library in your own tools.
"""

from __future__ import annotations

import argparse
import logging
import os
import sys

# Allow running both as `python3 converter/dkw2mbtiles.py` from anywhere and
# as `python3 dkw2mbtiles.py` from inside converter/.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from dkw2 import Dkw2FormatError  # noqa: E402
from dkw2.mbtiles import convert  # noqa: E402

log = logging.getLogger("dkw2mbtiles")


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="dkw2mbtiles",
        description="Convert a DKW2 raster chart (Web Mercator calibration) "
        "to an MBTiles file.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    ap.add_argument("chart", help="input .dkw2 chart file")
    ap.add_argument("out", help="output .mbtiles file (overwritten if present)")
    ap.add_argument("--minzoom", type=int, default=None,
                    help="lowest zoom level to write (default 0)")
    ap.add_argument("--maxzoom", type=int, default=None,
                    help="highest zoom level to write (default: derived from "
                    "the chart's native resolution, see --maxzoom-mode)")
    ap.add_argument("--maxzoom-mode", choices=["floor", "ceil"], default="floor",
                    help="derivation of the default maxzoom: 'floor' stops at the "
                    "finest zoom not finer than the source (no oversampling); "
                    "'ceil' oversamples one level to keep full native detail")
    ap.add_argument("--quantize", action="store_true",
                    help="force 256-colour quantization of opaque PNG tiles "
                    "instead of a lossless palette built from the tile's colours")
    ap.add_argument("--jpeg", action="store_true",
                    help="write JPEG tiles (quality 85) instead of PNG")
    ap.add_argument("--workers", type=int, default=1,
                    help="worker processes for tile rendering")
    ap.add_argument("-v", "--verbose", action="store_true", help="debug logging")
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(message)s",
        stream=sys.stderr,
    )
    if args.workers < 1:
        log.error("--workers must be >= 1")
        return 2
    try:
        stats = convert(
            args.chart,
            args.out,
            minzoom=args.minzoom,
            maxzoom=args.maxzoom,
            maxzoom_mode=args.maxzoom_mode,
            quantize=args.quantize,
            jpeg=args.jpeg,
            workers=args.workers,
            log=lambda msg: log.info(msg),
        )
    except (Dkw2FormatError, OSError) as exc:
        log.error("%s", exc)
        return 1
    log.info(
        "wrote %s: %d tiles, zooms %d..%d, %.1f MB",
        stats.out_path,
        stats.tiles,
        stats.minzoom,
        stats.maxzoom,
        stats.out_bytes / 1e6,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
