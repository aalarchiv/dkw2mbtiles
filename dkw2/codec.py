"""Decoder for the DKW2 block codec (256x256 pixel tiles).

A DKW2 chart is a grid of 256x256 pixel tiles.  Tiles whose tile-table entry
has ``flags & 0xF == 6`` use the *block codec* described below; this module
decodes them to RGBA.  Colour values in the file are stored in **BGR** byte
order (blue first); :func:`decode_tile` returns proper **RGBA**.

Payload layout of one block-codec tile
---------------------------------------
::

    u16      color_count            (raw byte count of the tile palette)
    BGR      color_count x 3 bytes  tile-local palette
    bitstream, LSB-first bit order (bit j lives in byte j//8, bit j%8):
        256 sub-blocks of 16x16 pixels, row-major; each sub-block:
            tag = read_bits(8)
            tag == 0x00        uniform:  fill with palette[read_bits(L)]
            0x01 <= tag <= 0xFD  n = tag distinct colours:
                                 colours = [palette[read_bits(L)] for _ in range(n)]
                                 L2 = bits_for(n - 1)   (at least 1 bit)
                                 then RLE until 256 pixels are filled:
                                     flag = read_bits(1); run = read_bits(8) + 1
                                     flag == 1: `run` pixels of colours[read_bits(L2)]
                                     flag == 0: `run` pixels, each its own read_bits(L2)
            tag == 0xFE        same RLE, but colour codes index the tile
                               palette directly (L2 == L, no local palette)
            tag == 0xFF        256 explicit pixels of palette[read_bits(L)]
        where L = bits_for(color_count), at least 1 bit.

    color_count == 0 variant: there is no tile palette.  Tags and inline
    colours are byte-aligned; each sub-block's RLE is padded to the next
    4-byte word boundary before the next tag.  0xFE/0xFF sub-blocks use
    direct 24-bit BGR colour values instead of palette indices.

Optional alpha mask
-------------------
If the tile-table entry has ``flags & 0x400`` set (and the payload has bytes
left after the pixel stream), a byte-aligned run-length mask follows:
``u16`` values are read until 65536 pixels are covered; ``v < 0x8000`` is a
run of ``v`` transparent pixels, ``v >= 0x8000`` a run of ``v & 0x7FFF``
opaque pixels (the high bit is the opaque flag, so one run covers at most
32767 pixels).  The mask is applied only when the runs cover all 65536
pixels; otherwise the tile is treated as fully opaque.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass

import numpy as np

TILE_SIZE = 256
SUBBLOCK_SIZE = 16
SUBBLOCKS_PER_TILE = (TILE_SIZE // SUBBLOCK_SIZE) ** 2  # 256

# Sub-block tags.
TAG_UNIFORM = 0x00        # whole 16x16 sub-block in one palette colour
TAG_RLE_LOCAL_MAX = 0xFD  # tags 0x01..0xFD: RLE over a small local palette
TAG_RLE_PALETTE = 0xFE    # RLE with direct tile-palette colour codes
TAG_EXPLICIT = 0xFF       # 256 explicit palette colours / 24-bit colours

# Tile-table flag bits.
FLAG_CODEC_MASK = 0xF
CODEC_BLOCK = 6
FLAG_ALPHA_MASK = 0x400


def bits_for(n: int) -> int:
    """Number of bits needed to store values 0..n, minimum 1."""
    return max(1, n.bit_length()) if n > 0 else 1


class BitReader:
    """LSB-first bit reader: bit *j* is byte ``j // 8``, bit ``j % 8``."""

    __slots__ = ("buf", "pos")

    def __init__(self, buf: bytes, start: int = 0) -> None:
        self.buf = buf
        self.pos = start * 8  # bit position

    def read(self, n: int) -> int:
        """Read ``n`` bits (LSB first) and advance."""
        p = self.pos
        self.pos = p + n
        end_byte = (p + n - 1) >> 3
        if end_byte >= len(self.buf):
            raise EOFError(
                f"bit overrun: need byte {end_byte}, buffer has {len(self.buf)}"
            )
        chunk = int.from_bytes(self.buf[p >> 3 : end_byte + 1], "little")
        return (chunk >> (p & 7)) & ((1 << n) - 1)


@dataclass(frozen=True)
class DecodedTile:
    """Result of decoding one tile.

    Attributes:
        rgba: 256*256*4 bytes, row-major RGBA (alpha 255 unless a mask was
            present and marked pixels transparent).
        consumed: number of payload bytes used by the pixel stream
            (including the alpha mask when present).
        has_alpha: whether an alpha mask was found and applied.
    """

    rgba: bytes
    consumed: int
    has_alpha: bool

    def as_array(self) -> np.ndarray:
        """Return the tile as a ``(256, 256, 4)`` uint8 RGBA array."""
        return np.frombuffer(self.rgba, np.uint8).reshape(TILE_SIZE, TILE_SIZE, 4)


def _bgr_triple(buf: bytes, off: int) -> np.ndarray:
    """Read a 3-byte BGR colour at ``off`` as an RGB uint8 triple."""
    return np.frombuffer(buf, np.uint8, 3, off)[::-1]


def _bgr24(value: int) -> tuple[int, int, int]:
    """Convert a 24-bit BGR value (blue in the low byte) to an (R, G, B) tuple."""
    return (value >> 16) & 0xFF, (value >> 8) & 0xFF, value & 0xFF


def decode_tile(data: bytes, want_alpha: bool | None = None) -> DecodedTile:
    """Decode one block-codec tile payload.

    Args:
        data: the raw tile payload (as stored in the file).
        want_alpha: whether to look for an alpha mask after the pixel
            stream.  ``None`` (default) auto-detects: a mask is expected
            when payload bytes remain after the pixel stream.

    Returns:
        A :class:`DecodedTile` with RGBA pixels.
    """
    color_count = struct.unpack_from("<H", data, 0)[0]
    pos = 2
    palette = np.zeros((max(color_count, 1), 4), np.uint8)
    if color_count:
        raw = np.frombuffer(data, np.uint8, color_count * 3, 2).reshape(color_count, 3)
        palette[:color_count, :3] = raw[:, ::-1]  # file stores BGR; we emit RGB
        palette[:, 3] = 255
        pos += color_count * 3
    l_bits = bits_for(color_count) if color_count else 0

    out = np.empty((TILE_SIZE, TILE_SIZE, 4), np.uint8)
    byte_aligned = color_count == 0  # no-palette variant: tags are byte-aligned
    reader = BitReader(data, pos)
    rle_start = pos
    inline_rgb = np.zeros((1, 4), np.uint8)  # scratch row for byte-aligned inline colours

    def align_rle(reader: BitReader, rle_start: int) -> int:
        """Byte offset of the next tag: RLE is padded to a 4-byte boundary."""
        return rle_start + 4 * max(1, -(-(reader.pos - rle_start * 8) // 32))

    for sub in range(SUBBLOCKS_PER_TILE):
        row16, col16 = sub >> 4, sub & 15
        block = out[
            row16 * SUBBLOCK_SIZE : (row16 + 1) * SUBBLOCK_SIZE,
            col16 * SUBBLOCK_SIZE : (col16 + 1) * SUBBLOCK_SIZE,
        ]
        if byte_aligned:
            if pos >= len(data):
                raise EOFError("tile truncated (missing sub-block tag)")
            tag = data[pos]
            pos += 1
        else:
            tag = reader.read(8)

        if tag == TAG_UNIFORM:
            if color_count:
                block[:] = palette[reader.read(l_bits)]
            else:
                inline_rgb[0, :3] = _bgr_triple(data, pos)
                inline_rgb[0, 3] = 255
                pos += 3
                block[:] = inline_rgb[0]
        else:
            if tag <= TAG_RLE_LOCAL_MAX:
                n = tag
                if color_count:
                    local = palette[[reader.read(l_bits) for _ in range(n)]]
                else:
                    # byte-aligned variant: inline BGR triples, then realign
                    local = np.zeros((n, 4), np.uint8)
                    local[:, :3] = (
                        np.frombuffer(data, np.uint8, n * 3, pos).reshape(n, 3)[:, ::-1]
                    )
                    local[:, 3] = 255
                    pos += n * 3
                    rle_start = pos
                    reader = BitReader(data, pos)
                l2 = bits_for(n - 1)
                source = local
            else:  # TAG_RLE_PALETTE / TAG_EXPLICIT
                if byte_aligned:
                    rle_start = pos
                    reader = BitReader(data, pos)
                if color_count:
                    source = palette
                    l2 = l_bits
                else:
                    source = None  # direct 24-bit BGR colours
                    l2 = 24

            # ---- gather pixel indices (or colours), then fill vectorised ----
            indices: list[int] = []
            values: list[tuple[int, int, int, int]] = []
            if tag == TAG_EXPLICIT:
                if source is not None:
                    indices = [reader.read(l2) for _ in range(SUBBLOCK_SIZE**2)]
                else:
                    values = [
                        (*_bgr24(reader.read(24)), 255) for _ in range(SUBBLOCK_SIZE**2)
                    ]
            else:
                i = 0
                while i < SUBBLOCK_SIZE**2:
                    flag = reader.read(1)
                    run = reader.read(8) + 1
                    keep = run if i + run <= SUBBLOCK_SIZE**2 else SUBBLOCK_SIZE**2 - i
                    if source is not None:
                        if flag:
                            code = reader.read(l2)
                            if keep > 0:
                                indices.extend([code] * keep)
                        else:
                            for k in range(run):
                                code = reader.read(l2)
                                if k < keep:
                                    indices.append(code)
                    else:
                        if flag:
                            v = reader.read(24)
                            if keep > 0:
                                values.extend([(*_bgr24(v), 255)] * keep)
                        else:
                            for k in range(run):
                                v = reader.read(24)
                                if k < keep:
                                    values.append((*_bgr24(v), 255))
                    i += run

            if source is not None:
                block[:] = source[np.asarray(indices[: SUBBLOCK_SIZE**2], np.int32)].reshape(
                    SUBBLOCK_SIZE, SUBBLOCK_SIZE, 4
                )
            else:
                block[:] = np.asarray(values[: SUBBLOCK_SIZE**2], np.uint8).reshape(
                    SUBBLOCK_SIZE, SUBBLOCK_SIZE, 4
                )

        if byte_aligned and tag != TAG_UNIFORM:
            pos = align_rle(reader, rle_start)

    consumed = pos if byte_aligned else (reader.pos + 7) // 8

    has_alpha = False
    if want_alpha is None:
        want_alpha = len(data) > consumed
    if want_alpha:
        q = consumed
        covered = 0
        runs: list[tuple[int, int]] = []
        while covered < TILE_SIZE * TILE_SIZE and q + 2 <= len(data):
            v = struct.unpack_from("<H", data, q)[0]
            q += 2
            length = (v & 0x7FFF) if v >= 0x8000 else v
            runs.append((v, length))
            covered += length
        if covered >= TILE_SIZE * TILE_SIZE:
            has_alpha = True
            consumed = q
            alpha = np.empty(TILE_SIZE * TILE_SIZE, np.uint8)
            idx = 0
            for v, length in runs:
                alpha[idx : idx + length] = 255 if v >= 0x8000 else 0
                idx += length
            out[:, :, 3] = alpha.reshape(TILE_SIZE, TILE_SIZE)

    return DecodedTile(out.tobytes(), consumed, has_alpha)
