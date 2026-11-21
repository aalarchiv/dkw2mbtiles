#!/usr/bin/env python3
"""Self-contained tests for the dkw2 package — no sample chart required.

Builds synthetic block-codec tiles and a minimal synthetic .dkw2 file in
memory/temp files, so the whole pipeline (codec -> container -> chart ->
MBTiles) is exercised.  Run with either::

    python3 converter/tests/test_dkw2.py     # unittest runner
    pytest converter/tests/test_dkw2.py       # pytest
"""

from __future__ import annotations

import io
import math
import os
import sqlite3
import struct
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402

from dkw2 import Chart, Dkw2FormatError, Header, unmask_tag  # noqa: E402
from dkw2 import mercator  # noqa: E402
from dkw2.codec import decode_tile  # noqa: E402
from dkw2.container import parse_border_tag, parse_info_tag  # noqa: E402
from dkw2.mbtiles import TileRenderer, convert  # noqa: E402


# ---------------------------------------------------------------------------
# Synthetic bitstream writer (LSB-first), mirrors dkw2.codec.BitReader
# ---------------------------------------------------------------------------

class BitWriter:
    def __init__(self) -> None:
        self.bits: list[int] = []

    def write(self, value: int, n: int) -> None:
        for j in range(n):
            self.bits.append((value >> j) & 1)

    def to_bytes(self) -> bytes:
        bits = self.bits + [0] * (-len(self.bits) % 8)
        out = bytearray(len(bits) // 8)
        for i, b in enumerate(bits):
            out[i >> 3] |= b << (i & 7)
        return bytes(out)


def make_uniform_tile(rgb: tuple[int, int, int]) -> bytes:
    """color_count=1 palette, 256 uniform sub-blocks -> one solid colour."""
    bw = BitWriter()
    for _ in range(256):
        bw.write(0x00, 8)  # TAG_UNIFORM
        bw.write(0, 1)     # palette index 0 (L = 1 bit)
    bgr = bytes((rgb[2], rgb[1], rgb[0]))
    return struct.pack("<H", 1) + bgr + bw.to_bytes()


def make_explicit_tile(palette_rgb: list[tuple[int, int, int]]) -> bytes:
    """color_count=len(palette), every sub-block TAG_EXPLICIT (0xFF)."""
    cc = len(palette_rgb)
    l_bits = max(1, cc.bit_length())
    bw = BitWriter()
    for sub in range(256):
        bw.write(0xFF, 8)
        for i in range(256):
            bw.write((sub + i) % cc, l_bits)
    pal = b"".join(bytes((r[2], r[1], r[0])) for r in palette_rgb)
    return struct.pack("<H", cc) + pal + bw.to_bytes()


def make_rle_tile(rgb: tuple[int, int, int]) -> bytes:
    """color_count=1, every sub-block TAG_RLE_PALETTE (0xFE), one run of 256."""
    bw = BitWriter()
    for _ in range(256):
        bw.write(0xFE, 8)  # TAG_RLE_PALETTE
        bw.write(1, 1)     # flag: single colour for the run
        bw.write(255, 8)   # run length - 1 = 256 pixels
        bw.write(0, 1)     # palette index 0 (L2 = L = 1 bit)
    bgr = bytes((rgb[2], rgb[1], rgb[0]))
    return struct.pack("<H", 1) + bgr + bw.to_bytes()


def make_no_palette_tile(rgb: tuple[int, int, int]) -> bytes:
    """color_count=0 byte-aligned variant: inline BGR triples, tag 0x00."""
    bgr = bytes((rgb[2], rgb[1], rgb[0]))
    body = b"".join(b"\x00" + bgr for _ in range(256))  # 4 bytes per sub-block
    return struct.pack("<H", 0) + body


class TestCodec(unittest.TestCase):
    def test_uniform_tile(self):
        tile = decode_tile(make_uniform_tile((30, 20, 10)))
        arr = tile.as_array()
        self.assertFalse(tile.has_alpha)
        self.assertEqual(tile.consumed, len(make_uniform_tile((30, 20, 10))))
        self.assertTrue((arr == np.array([30, 20, 10, 255], np.uint8)).all())

    def test_explicit_tile_bgr_swap(self):
        pal = [(255, 0, 0), (0, 255, 0), (0, 0, 255), (9, 8, 7)]
        payload = make_explicit_tile(pal)
        tile = decode_tile(payload)
        arr = tile.as_array()
        # sub-block 0, pixel 0 -> palette index 0 -> pure red
        self.assertEqual(tuple(arr[0, 0]), (255, 0, 0, 255))
        # sub-block 0, pixel 1 -> index 1 -> green
        self.assertEqual(tuple(arr[0, 1]), (0, 255, 0, 255))
        # sub-block 1 starts at pixel row 0, col 16; its pixel 0 -> index 1
        self.assertEqual(tuple(arr[0, 16]), (0, 255, 0, 255))
        # index 3 anywhere -> (9, 8, 7)
        self.assertEqual(tuple(arr[0, 3]), (9, 8, 7, 255))
        self.assertEqual(tile.consumed, len(payload))

    def test_rle_palette_tile(self):
        tile = decode_tile(make_rle_tile((1, 2, 3)))
        self.assertTrue((tile.as_array() == np.array([1, 2, 3, 255], np.uint8)).all())

    def test_no_palette_byte_aligned(self):
        payload = make_no_palette_tile((200, 100, 50))
        tile = decode_tile(payload)
        self.assertEqual(tile.consumed, len(payload))
        self.assertTrue((tile.as_array() == np.array([200, 100, 50, 255], np.uint8)).all())

    def test_alpha_mask_opaque(self):
        # runs: 32767 + 32767 + 2 opaque pixels = 65536 (15-bit length field)
        runs = struct.pack("<HHH", 0xFFFF, 0xFFFF, 0x8002)
        payload = make_uniform_tile((7, 8, 9)) + runs
        tile = decode_tile(payload, want_alpha=True)
        self.assertTrue(tile.has_alpha)
        self.assertEqual(tile.consumed, len(payload))
        self.assertTrue((tile.as_array()[:, :, 3] == 255).all())

    def test_alpha_mask_partial_transparency(self):
        # 100 transparent, then 32767 + 32767 + 2 opaque
        runs = struct.pack("<HHHH", 100, 0xFFFF, 0xFFFF, 0x8002)
        payload = make_uniform_tile((7, 8, 9)) + runs
        tile = decode_tile(payload, want_alpha=True)
        self.assertTrue(tile.has_alpha)
        alpha = tile.as_array()[:, :, 3].reshape(-1)
        self.assertTrue((alpha[:100] == 0).all())
        self.assertTrue((alpha[100:] == 255).all())

    def test_incomplete_mask_is_ignored(self):
        # runs that never cover 65536 px -> no alpha applied
        payload = make_uniform_tile((7, 8, 9)) + struct.pack("<H", 0x8000)
        tile = decode_tile(payload, want_alpha=True)
        self.assertFalse(tile.has_alpha)
        self.assertTrue((tile.as_array()[:, :, 3] == 255).all())

    def test_bit_overrun_raises(self):
        with self.assertRaises(EOFError):
            decode_tile(struct.pack("<H", 4) + b"\x00" * 12 + b"\xff")  # truncated stream


# ---------------------------------------------------------------------------
# Synthetic .dkw2 container
# ---------------------------------------------------------------------------

def lpstr(s: str) -> bytes:
    raw = s.encode("latin-1")
    return struct.pack("<I", len(raw)) + raw


def make_info_blob() -> bytes:
    """Build a tag-3 blob (unmasked) with a 10 m/px calibration at the origin."""
    blob = bytearray(0x200)
    p = 0x18
    for s in ("SET1", "Test Set", "MOD", "M", "Test Chart", "tc"):
        chunk = lpstr(s)
        blob[p : p + len(chunk)] = chunk
        p += len(chunk)
    struct.pack_into("<H", blob, p, 2024)
    p += 2
    chunk = lpstr("01-02-2024")
    blob[p : p + len(chunk)] = chunk
    p += len(chunk) + 4          # marker
    chunk = lpstr("Test Producer")
    blob[p : p + len(chunk)] = chunk
    p += len(chunk) + 8          # marker
    for s in ("Test Source", "Owner", "Holder"):
        chunk = lpstr(s)
        blob[p : p + len(chunk)] = chunk
        p += len(chunk)
    struct.pack_into("<4i", blob, p, 1, 2, 3, 4)

    # calibration at 0x101: px0,py0,px1,py1 then mx0,my0,mx1,my1
    # place the chart so it exactly fills zoom-2 tile (1, 1): 256 px per tile
    tile_m = mercator.tile_size_m(2)
    x0 = 1 * tile_m - mercator.WORLD_SIZE / 2   # exact z2 tile boundary
    y0 = mercator.WORLD_SIZE / 2 - 1 * tile_m
    mpp = tile_m / 256
    cal = (0.0, 0.0, 256.0, 256.0,
           x0, y0, x0 + 256 * mpp, y0 - 256 * mpp)
    struct.pack_into("<8d", blob, 0x101, *cal)
    blob[-15 + 6 : -15 + 9] = b"WGE"  # datum in the tail
    return bytes(blob), x0, y0, mpp


def make_dkw2(path: str) -> dict:
    """Write a minimal 256x256, single-tile .dkw2 file; returns geometry info."""
    info_blob, x0, y0, mpp = make_info_blob()
    tile_payload = make_uniform_tile((30, 20, 10))

    header = bytearray(0xB4)
    header[0:8] = b"Stc DKW2"
    struct.pack_into("<I", header, 0x08, 0x02000000)      # version dword
    table_a_off = 0xB4
    table_b_off = table_a_off + 16
    tag2_off = table_b_off + 0                            # table B is empty
    tag3_off = tag2_off + 4
    tile_off = tag3_off + len(info_blob)
    struct.pack_into("<Q", header, 0x1C, table_a_off)     # table A offset
    struct.pack_into("<Q", header, 0x24, 16)              # table A size
    struct.pack_into("<Q", header, 0x2C, 1)               # table A count
    struct.pack_into("<Q", header, 0x44, table_b_off)     # table B offset
    struct.pack_into("<Q", header, 0x64, 0)               # table B size
    struct.pack_into("<Q", header, 0x6C, 0)               # table B count
    struct.pack_into("<Q", header, 0x84, tag2_off)        # tag 2 offset
    struct.pack_into("<I", header, 0x8C, 4)               # tag 2 length (empty border)
    struct.pack_into("<Q", header, 0x94, tag3_off)        # tag 3 offset
    struct.pack_into("<I", header, 0x9C, len(info_blob))  # tag 3 length
    struct.pack_into("<I", header, 0xA4, 256)             # width
    struct.pack_into("<I", header, 0xA8, 256)             # height
    struct.pack_into("<I", header, 0xAC, 1)               # mip levels (base only)

    table_a = struct.pack("<QII", tile_off, len(tile_payload), 6)  # block codec
    tag2 = struct.pack("<i", 0)                            # empty border polygon
    tag3 = unmask_tag(info_blob)                           # mask is its own inverse

    with open(path, "wb") as f:
        f.write(header)
        f.write(table_a)
        f.write(tag2)
        f.write(tag3)
        f.write(tile_payload)
    return {"x0": x0, "y0": y0, "mpp": mpp, "payload": tile_payload}


class TestContainer(unittest.TestCase):
    def test_unmask_is_involution(self):
        blob = bytes(range(256)) * 3
        self.assertEqual(unmask_tag(unmask_tag(blob)), blob)

    def test_header_rejects_bad_magic(self):
        with self.assertRaises(Dkw2FormatError):
            Header.parse(b"NOPE" + b"\x00" * 0xB4)

    def test_border_and_info_parsers(self):
        self.assertIsNone(parse_border_tag(struct.pack("<i", 0)))
        pts = parse_border_tag(struct.pack("<i", 2) + struct.pack("<iiii", 1, 2, 3, 4))
        self.assertEqual(pts, [(1, 2), (3, 4)])
        info_blob, *_ = make_info_blob()
        info = parse_info_tag(info_blob)
        self.assertEqual(info.set_id, "SET1")
        self.assertEqual(info.chart_name, "Test Chart")
        self.assertEqual(info.edition_year, 2024)
        self.assertEqual(info.datum, "WGE")
        self.assertEqual(len(info.calibration), 2)
        self.assertEqual(info.calibration[0].px, 0.0)
        self.assertEqual(info.misc_ints, [1, 2, 3, 4])


class TestChartAndConvert(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.chart_path = os.path.join(self.tmp.name, "test.dkw2")
        self.geo = make_dkw2(self.chart_path)

    def tearDown(self):
        self.tmp.cleanup()

    def test_chart_geometry_and_tile(self):
        with Chart(self.chart_path) as chart:
            self.assertEqual((chart.width, chart.height), (256, 256))
            self.assertAlmostEqual(chart.mpp, self.geo["mpp"])
            x0, y0, x1, y1 = chart.bounds_3857
            self.assertAlmostEqual(x0, self.geo["x0"])
            self.assertAlmostEqual(y1, self.geo["y0"])
            self.assertAlmostEqual(x1 - x0, 256 * self.geo["mpp"])
            self.assertEqual(chart.info.set_name, "Test Set")
            self.assertEqual(chart.info.datum, "WGE")
            tile = chart.tile(0, 0, 0)
            self.assertTrue(
                (tile.as_array() == np.array([30, 20, 10, 255], np.uint8)).all()
            )
            with self.assertRaises(IndexError):
                chart.tile(0, 5, 0)

    def test_renderer_and_convert(self):
        z = 2
        tile_m = mercator.tile_size_m(z)
        tx = int((self.geo["x0"] + mercator.WORLD_SIZE / 2) // tile_m)
        ty = int((mercator.WORLD_SIZE / 2 - self.geo["y0"]) // tile_m)
        with Chart(self.chart_path) as chart:
            renderer = TileRenderer(chart)
            self.assertEqual(renderer._pick_source_level(mercator.mpp_at_zoom(z)), 0)
            png = renderer.render(z, tx, ty)
            self.assertIsNotNone(png)
            self.assertEqual(png[:8], b"\x89PNG\r\n\x1a\n")
            # a tile not covering the chart renders as nothing
            self.assertIsNone(renderer.render(z, (tx + 2) % (1 << z), ty))

        out = os.path.join(self.tmp.name, "test.mbtiles")
        stats = convert(self.chart_path, out, minzoom=z, maxzoom=z, log=lambda m: None)
        self.assertEqual(stats.tiles, 1)
        self.assertEqual((stats.minzoom, stats.maxzoom), (z, z))
        con = sqlite3.connect(out)
        try:
            meta = dict(con.execute("SELECT name, value FROM metadata"))
            self.assertEqual(meta["name"], "Test Set")
            self.assertEqual(meta["format"], "png")
            self.assertEqual(meta["scheme"], "tms")
            self.assertEqual(meta["dkw2_width"], "256")
            self.assertEqual(meta["dkw2_datum"], "WGE")
            self.assertEqual(meta["minzoom"], str(z))
            self.assertEqual(meta["maxzoom"], str(z))
            rows = con.execute(
                "SELECT zoom_level, tile_column, tile_row, tile_data FROM tiles"
            ).fetchall()
            self.assertEqual(len(rows), 1)
            zl, x, y_tms, blob = rows[0]
            self.assertEqual((zl, x), (z, tx))
            self.assertEqual(y_tms, (1 << z) - 1 - ty)  # TMS row flip
            self.assertEqual(blob[:8], b"\x89PNG\r\n\x1a\n")
            # the chart colour must appear in the rendered tile
            from PIL import Image

            img = np.asarray(Image.open(io.BytesIO(blob)).convert("RGBA"))
            self.assertTrue((img == np.array([30, 20, 10, 255], np.uint8)).all(axis=-1).any())
        finally:
            con.close()


if __name__ == "__main__":
    unittest.main(verbosity=2)
