"""Render DKW2 chart tiles and write them as an MBTiles file.

MBTiles is a SQLite database with a ``metadata`` name/value table and a
``tiles`` table keyed by ``(zoom_level, tile_column, tile_row)`` holding PNG
or JPEG blobs.  Rows are stored in **TMS** order (row 0 = south), which is
what GDAL writes; ``scheme=tms`` is recorded in the metadata so XYZ-based
viewers flip rows correctly.

Rendering strategy: the chart's own mip pyramid is used as the source.
Each output tile samples the finest mip level whose resolution is at least
as fine as the target zoom, so the full chart bitmap is never held in
memory.  Output pixels are resampled with NEAREST so they stay verbatim
source colours, which lets opaque tiles be re-encoded as lossless palette
PNGs (the usual case for paletted charts).
"""

from __future__ import annotations

import io
import json
import math
import os
import sqlite3
from dataclasses import dataclass
from typing import Callable, Iterable, Optional

import numpy as np

from . import mercator
from .chart import Chart

LogFn = Callable[[str], None]


def _noop(_msg: str) -> None:
    pass


# ---------------------------------------------------------------------------
# Tile rendering
# ---------------------------------------------------------------------------

class TileRenderer:
    """Renders single output tiles (PNG or JPEG bytes) from a :class:`Chart`.

    Args:
        chart: an open :class:`Chart`.
        quantize: force 256-colour quantization of opaque tiles instead of
            building the exact palette from the tile's own colours.
        jpeg: emit JPEG (quality 85, white background) instead of PNG.
        cache_size: maximum number of decoded source tiles kept in memory.
    """

    def __init__(
        self,
        chart: Chart,
        quantize: bool = False,
        jpeg: bool = False,
        cache_size: int = 512,
    ) -> None:
        self.chart = chart
        self.quantize = quantize
        self.jpeg = jpeg
        self.cache_size = cache_size
        self._cache: dict[tuple[int, int, int], bytes] = {}

    # -- source tiles --------------------------------------------------------
    def _source_tile(self, level: int, tx: int, ty: int) -> bytes:
        """Decoded RGBA bytes of one source tile, with a small LRU-ish cache."""
        key = (level, tx, ty)
        cached = self._cache.get(key)
        if cached is None:
            if len(self._cache) >= self.cache_size:
                self._cache.clear()
            cached = self.chart.rgba(level, tx, ty)
            self._cache[key] = cached
        return cached

    def _pick_source_level(self, target_mpp: float) -> int:
        """Finest mip level whose pixels are not coarser than ``target_mpp``."""
        chart = self.chart
        level = 0
        while (
            level + 1 < chart.mip_levels
            and chart.mpp * (2 ** (level + 1)) <= target_mpp * 1.02
        ):
            level += 1
        return level

    # -- output tiles --------------------------------------------------------
    def render(self, z: int, x: int, y_xyz: int) -> Optional[bytes]:
        """Render output tile ``(z, x, y)`` in XYZ row order.

        Returns PNG/JPEG bytes, or ``None`` when the tile lies fully outside
        the chart.
        """
        from PIL import Image

        chart = self.chart
        n = 1 << z
        tile_m = mercator.tile_size_m(z)
        # Tile bounds in Mercator metres.
        mx0 = x * tile_m - mercator.WORLD_SIZE / 2
        mx1 = (x + 1) * tile_m - mercator.WORLD_SIZE / 2
        my1 = mercator.WORLD_SIZE / 2 - y_xyz * tile_m
        my0 = mercator.WORLD_SIZE / 2 - (y_xyz + 1) * tile_m
        # The same bounds in chart pixel coordinates.
        cx0 = (mx0 - chart.merc_x0) / chart.mpp_x
        cx1 = (mx1 - chart.merc_x0) / chart.mpp_x
        cy0 = (chart.merc_y0 - my1) / chart.mpp_y
        cy1 = (chart.merc_y0 - my0) / chart.mpp_y
        if cx1 <= 0 or cy1 <= 0 or cx0 >= chart.width or cy0 >= chart.height:
            return None

        target_mpp = tile_m / 256
        level = self._pick_source_level(target_mpp)
        scale = 1 << level
        lv = chart.levels[level]
        # Source pixel window covered by the output tile, in level coordinates.
        sx0, sx1 = cx0 / scale, cx1 / scale
        sy0, sy1 = cy0 / scale, cy1 / scale
        tx0 = max(0, int(math.floor(sx0 / 256)))
        tx1 = min(lv.tiles_x - 1, int(math.floor(sx1 - 1e-9) // 256)) if sx1 > sx0 else tx0
        ty0 = max(0, int(math.floor(sy0 / 256)))
        ty1 = min(lv.tiles_y - 1, int(math.floor(sy1 - 1e-9) // 256)) if sy1 > sy0 else ty0
        if tx1 < tx0:
            tx1 = tx0
        if ty1 < ty0:
            ty1 = ty0

        region = Image.new(
            "RGBA", ((tx1 - tx0 + 1) * 256, (ty1 - ty0 + 1) * 256)
        )
        for ty in range(ty0, ty1 + 1):
            for tx in range(tx0, tx1 + 1):
                region.paste(
                    Image.frombytes("RGBA", (256, 256), self._source_tile(level, tx, ty)),
                    ((tx - tx0) * 256, (ty - ty0) * 256),
                )
        left = sx0 - tx0 * 256
        top = sy0 - ty0 * 256
        crop = region.crop(
            (
                int(round(left)),
                int(round(top)),
                int(round(left + max(1e-9, sx1 - sx0))),
                int(round(top + max(1e-9, sy1 - sy0))),
            )
        )
        # NEAREST keeps output pixels verbatim source colours, so the tile can
        # be re-encoded as an exact palette PNG without colour loss.
        img = crop if crop.size == (256, 256) else crop.resize((256, 256), Image.NEAREST)
        return self._encode(img)

    def _encode(self, img) -> bytes:
        """Encode one RGBA tile as PNG (palette when possible) or JPEG."""
        from PIL import Image

        buf = io.BytesIO()
        if self.jpeg:
            rgb = Image.new("RGB", img.size, (255, 255, 255))
            rgb.paste(img, mask=img.split()[3])
            rgb.save(buf, "JPEG", quality=85)
            return buf.getvalue()

        arr = np.asarray(img)
        if (arr[..., 3] == 255).all():
            rgb = arr[..., :3]
            colours, inverse = np.unique(
                rgb.reshape(-1, 3), axis=0, return_inverse=True
            )
            if len(colours) <= 256 and not self.quantize:
                # Lossless palette PNG built from the tile's own colours.
                pal_img = Image.fromarray(
                    inverse.reshape(img.height, img.width).astype(np.uint8), "P"
                )
                palette = np.zeros(768, np.uint8)
                palette[: colours.size] = colours.flatten()
                pal_img.putpalette(palette.tobytes())
                pal_img.save(buf, "PNG", optimize=True)
            else:
                Image.fromarray(rgb).quantize(
                    colors=256, method=Image.Quantize.FASTOCTREE
                ).save(buf, "PNG", optimize=True)
        else:
            img.save(buf, "PNG", optimize=True)
        return buf.getvalue()


# ---------------------------------------------------------------------------
# Multiprocessing plumbing (module level so workers can be initialised)
# ---------------------------------------------------------------------------

_WORKER: Optional[TileRenderer] = None


def _init_worker(chart_path: str, quantize: bool, jpeg: bool) -> None:
    """Pool initializer: build a per-process renderer from the chart path."""
    global _WORKER
    _WORKER = TileRenderer(Chart(chart_path), quantize=quantize, jpeg=jpeg)


def _render_row(job: tuple[int, int]) -> list[tuple[int, int, int, bytes]]:
    """Render one output row ``(z, y_xyz)``; returns TMS-addressed tile rows."""
    assert _WORKER is not None
    z, y = job
    n = 1 << z
    out = []
    for x in range(n):
        data = _WORKER.render(z, x, y)
        if data is not None:
            out.append((z, x, n - 1 - y, data))  # TMS row order
    return out


# ---------------------------------------------------------------------------
# MBTiles writer
# ---------------------------------------------------------------------------

class MbtilesWriter:
    """Creates an MBTiles (SQLite) file and fills metadata + tiles."""

    def __init__(self, path: str) -> None:
        if os.path.exists(path):
            os.remove(path)
        self.path = path
        self.con = sqlite3.connect(path)
        self.con.execute("PRAGMA journal_mode=OFF")
        self.con.execute("PRAGMA synchronous=OFF")
        self.con.execute("CREATE TABLE metadata (name text, value text)")
        self.con.execute(
            "CREATE TABLE tiles (zoom_level integer, tile_column integer, "
            "tile_row integer, tile_data blob, PRIMARY KEY "
            "(zoom_level, tile_column, tile_row))"
        )

    def write_metadata(self, entries: Iterable[tuple[str, str]]) -> None:
        self.con.executemany("INSERT INTO metadata VALUES (?,?)", entries)

    def add_tiles(self, rows: Iterable[tuple[int, int, int, bytes]]) -> int:
        """Insert ``(zoom, column, tms_row, blob)`` rows; returns row count."""
        rows = list(rows)
        self.con.executemany("INSERT OR REPLACE INTO tiles VALUES (?,?,?,?)", rows)
        self.con.commit()
        return len(rows)

    def finalize(self) -> tuple[int, int]:
        """Rewrite minzoom/maxzoom from the levels that actually have tiles.

        Viewers clamp rendering to the metadata maxzoom, so it must name a
        level that really contains tiles.  Returns ``(minzoom, maxzoom)``.
        """
        zooms = [
            r[0]
            for r in self.con.execute(
                "SELECT DISTINCT zoom_level FROM tiles ORDER BY zoom_level"
            )
        ]
        if zooms:
            self.con.execute(
                "INSERT OR REPLACE INTO metadata VALUES (?,?)", ("minzoom", str(zooms[0]))
            )
            self.con.execute(
                "INSERT OR REPLACE INTO metadata VALUES (?,?)", ("maxzoom", str(zooms[-1]))
            )
        self.con.execute("ANALYZE")
        self.con.commit()
        self.con.close()
        return (zooms[0], zooms[-1]) if zooms else (0, 0)

    def __enter__(self) -> "MbtilesWriter":
        return self

    def __exit__(self, *exc: object) -> None:
        if self.con:
            self.con.close()


# ---------------------------------------------------------------------------
# Metadata
# ---------------------------------------------------------------------------

def build_metadata(
    chart: Chart,
    bounds_lonlat: tuple[float, float, float, float],
    native_zoom: float,
    maxzoom: int,
    minzoom: int,
    tile_format: str,
) -> list[tuple[str, str]]:
    """Build the MBTiles metadata rows for a converted chart.

    Standard MBTiles keys are filled for viewers; everything else from the
    DKW2 info tag is preserved as custom ``dkw2_*`` keys (the metadata table
    is a free-form name/value table, so nothing from the source is lost).
    """
    info = chart.info
    lon0, lat0, lon1, lat1 = bounds_lonlat
    center_zoom = min(maxzoom, max(minzoom, round(native_zoom)))
    holder = info.copyright_holder
    attribution = f"© {info.copyright_owner}"
    if holder and holder != info.copyright_owner:
        attribution += f" / {holder}"

    meta: list[tuple[str, str]] = [
        ("name", info.set_name or info.chart_name or "DKW2 chart"),
        (
            "description",
            f"{info.chart_name} — {info.source} (edition {info.edition_date}); "
            "converted from DKW2",
        ),
        ("attribution", attribution),
        ("type", "baselayer"),
        ("format", tile_format),
        ("scheme", "tms"),
        ("bounds", ",".join(f"{v:.6f}" for v in bounds_lonlat)),
        ("center", f"{(lon0 + lon1) / 2:.6f},{(lat0 + lat1) / 2:.6f},{center_zoom}"),
        ("version", str(info.edition_year or info.edition_date or "1")),
    ]

    custom: dict[str, object] = {
        "dkw2_set_id": info.set_id,
        "dkw2_set_name": info.set_name,
        "dkw2_module_name": info.module_name,
        "dkw2_module_code": info.module_code,
        "dkw2_chart_name": info.chart_name,
        "dkw2_chart_code": info.chart_code,
        "dkw2_edition_year": info.edition_year or None,
        "dkw2_edition_date": info.edition_date,
        "dkw2_producer": info.producer,
        "dkw2_source": info.source,
        "dkw2_copyright_owner": info.copyright_owner,
        "dkw2_copyright_holder": info.copyright_holder,
        "dkw2_datum": info.datum,
        "dkw2_misc_ints": info.misc_ints or None,
        "dkw2_format_version": f"{chart.version_dword:#010x}",
        "dkw2_width": chart.width,
        "dkw2_height": chart.height,
        "dkw2_mip_levels": chart.mip_levels,
        "dkw2_mpp": round(chart.mpp, 6),
        "dkw2_native_zoom": round(native_zoom, 6),
        "dkw2_calibration": [p.as_dict() for p in info.calibration] or None,
        "dkw2_border_px": (chart.border[:4096] if chart.border else None),
        "dkw2_border_truncated": (len(chart.border) > 4096) if chart.border else None,
        "dkw2_source_file": os.path.basename(chart.path),
        "dkw2_source_size": os.path.getsize(chart.path),
    }
    for key, value in custom.items():
        if value is None or value == "":
            continue
        if isinstance(value, (list, dict)):
            value = json.dumps(value)
        meta.append((key, str(value)))
    return meta


# ---------------------------------------------------------------------------
# Conversion driver
# ---------------------------------------------------------------------------

@dataclass
class ConvertStats:
    """Summary of a finished conversion."""

    tiles: int
    minzoom: int
    maxzoom: int
    out_path: str
    out_bytes: int


def convert(
    chart_path: str,
    out_path: str,
    *,
    minzoom: Optional[int] = None,
    maxzoom: Optional[int] = None,
    maxzoom_mode: str = "floor",
    quantize: bool = False,
    jpeg: bool = False,
    workers: int = 1,
    log: LogFn = _noop,
) -> ConvertStats:
    """Convert the DKW2 chart ``chart_path`` into the MBTiles file ``out_path``.

    Args:
        minzoom: lowest zoom level to write (default 0).
        maxzoom: highest zoom level to write.  When omitted it is derived
            from the chart's native resolution using ``maxzoom_mode``.
        maxzoom_mode: ``"floor"`` (default) stops at the finest zoom whose
            tiles are not finer than the source (no oversampling, smallest
            file); ``"ceil"`` oversamples one level to keep full native
            detail at the top zoom.
        quantize: force 256-colour quantization of opaque PNG tiles.
        jpeg: write JPEG tiles instead of PNG.
        workers: number of worker processes for tile rendering (1 = serial).
        log: callable receiving progress messages.
    """
    chart = Chart(chart_path)
    bounds = chart.bounds_lonlat()
    native = chart.native_zoom()

    maxzoom_derived = maxzoom is None
    if maxzoom_derived:
        # floor(): finest zoom whose tiles are not finer than the source —
        # no oversampling, smallest output.  ceil(): oversample one level to
        # keep full native detail at the top zoom, larger file.
        fn = math.ceil if maxzoom_mode == "ceil" else math.floor
        maxzoom = int(fn(native))
    if minzoom is None:
        minzoom = 0
    if maxzoom < minzoom:
        maxzoom = minzoom

    log(
        f"{chart_path}: {chart.width}x{chart.height}px  mpp={chart.mpp:.3f} "
        f"native z={native:.2f} bounds={tuple(round(v, 4) for v in bounds)}"
    )
    src = f"--maxzoom-mode {maxzoom_mode}" if maxzoom_derived else "--maxzoom"
    log(
        f"zooms {minzoom}..{maxzoom} (maxzoom from {src}), "
        f"set={chart.info.set_name!r} chart={chart.info.chart_name!r} "
        f"© {chart.info.copyright_owner}"
    )

    tile_format = "jpeg" if jpeg else "png"
    with MbtilesWriter(out_path) as writer:
        writer.write_metadata(
            build_metadata(chart, bounds, native, maxzoom, minzoom, tile_format)
        )
        renderer = TileRenderer(chart, quantize=quantize, jpeg=jpeg)
        total = 0
        pool = None
        try:
            if workers > 1:
                from multiprocessing import Pool

                pool = Pool(
                    workers, initializer=_init_worker, initargs=(chart_path, quantize, jpeg)
                )
            for z in range(minzoom, maxzoom + 1):
                n = 1 << z
                rows: list[tuple[int, int, int, bytes]] = []
                if pool is not None and n >= 8:
                    jobs = [(z, y) for y in range(n)]
                    for out_rows in pool.imap(_render_row, jobs, chunksize=4):
                        rows.extend(out_rows)
                else:
                    for y in range(n):  # y-major: source-tile cache locality
                        for x in range(n):
                            data = renderer.render(z, x, y)
                            if data is not None:
                                rows.append((z, x, n - 1 - y, data))  # TMS row
                written = writer.add_tiles(rows)
                total += written
                log(f"z{z}: {written} tiles")
        finally:
            if pool is not None:
                pool.close()
                pool.join()
        real_minzoom, real_maxzoom = writer.finalize()

    chart.close()
    log(
        f"done: {total} tiles -> {out_path} "
        f"({os.path.getsize(out_path) / 1e6:.1f} MB)"
    )
    return ConvertStats(
        tiles=total,
        minzoom=real_minzoom,
        maxzoom=real_maxzoom,
        out_path=out_path,
        out_bytes=os.path.getsize(out_path),
    )
