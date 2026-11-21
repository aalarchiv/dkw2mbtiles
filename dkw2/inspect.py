#!/usr/bin/env python3
"""Inspect a DKW2 chart file: print header, metadata, and optionally decode tiles.

Usage:
    python3 -m dkw2.inspect <chart.dkw2> [--tiles N] [--png OUTDIR]

    --tiles N   also decode the first N level-0 tiles (plus tile id N-1's
                neighbours are not touched; pass explicit ids after --)
    --png DIR   write decoded tiles as PNG images into DIR

Examples:
    python3 -m dkw2.inspect chart.dkw2
    python3 -m dkw2.inspect chart.dkw2 --tiles 5 --png out/tiles
"""

from __future__ import annotations

import argparse
import json
import os
import sys

from .chart import Chart
from .container import FORMAT_VERSIONS


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="python3 -m dkw2.inspect",
        description="Print the header, metadata and tile statistics of a .dkw2 chart.",
    )
    ap.add_argument("file", help="input .dkw2 file")
    ap.add_argument("--tiles", type=int, default=0, metavar="N",
                    help="decode and report the first N level-0 tiles")
    ap.add_argument("--png", metavar="DIR", default=None,
                    help="write decoded tiles as PNG files into DIR")
    args = ap.parse_args(argv)

    with Chart(args.file) as chart:
        h = chart.container.header
        print(f"file:            {args.file} ({os.path.getsize(args.file)} bytes)")
        print(f"magic/version:   {h.version_dword:#010x} (format v{h.format_version})")
        known = ", ".join(f"{k:#010x}->v{v}" for k, v in sorted(FORMAT_VERSIONS.items()))
        print(f"known versions:  {known}")
        print(f"size:            {chart.width} x {chart.height} px, "
              f"{chart.mip_levels} mip levels")
        print(f"resolution:      {chart.mpp_x:.6f} x {chart.mpp_y:.6f} m/px, "
              f"native zoom {chart.native_zoom():.4f}")
        print(f"bounds (lon/lat): {tuple(round(v, 6) for v in chart.bounds_lonlat())}")
        print(f"bounds (3857):    {tuple(round(v, 3) for v in chart.bounds_3857)}")
        print("levels:          " + ", ".join(
            f"L{l.level}={l.tiles_x}x{l.tiles_y}" for l in chart.levels[:6]
        ) + (" ..." if len(chart.levels) > 6 else ""))

        info = chart.info
        print("info tag:")
        for key in ("set_id", "set_name", "module_name", "module_code",
                    "chart_name", "chart_code", "edition_year", "edition_date",
                    "producer", "source", "copyright_owner", "copyright_holder",
                    "datum"):
            print(f"  {key:16s} {getattr(info, key)!r}")
        print(f"  calibration     {json.dumps([p.as_dict() for p in info.calibration])}")
        if chart.border:
            print(f"  border          {len(chart.border)} points, "
                  f"first {chart.border[:4]}")
        else:
            print("  border          (none)")

        if args.tiles:
            if args.png:
                os.makedirs(args.png, exist_ok=True)
            from PIL import Image

            total = chart.levels[0].tiles_x * chart.levels[0].tiles_y
            ok = 0
            for i in range(min(args.tiles, total)):
                tx, ty = i % chart.levels[0].tiles_x, i // chart.levels[0].tiles_x
                entry = chart.entry(0, tx, ty)
                payload = chart.container.read_tile_payload(entry)
                tile = chart.tile(0, tx, ty)
                status = "OK" if tile.consumed == entry.length else (
                    f"PARTIAL ({tile.consumed} of {entry.length})"
                )
                print(f"  tile {i:6d} ({tx},{ty}) len {entry.length:6d} "
                      f"flags {entry.flags:#x} {status} alpha={tile.has_alpha}")
                ok += tile.consumed == entry.length
                if args.png:
                    Image.frombytes("RGBA", (256, 256), tile.rgba).save(
                        os.path.join(args.png, f"tile-{i}.png")
                    )
            print(f"decoded {ok}/{min(args.tiles, total)} level-0 tiles fully")
    return 0


if __name__ == "__main__":
    sys.exit(main())
