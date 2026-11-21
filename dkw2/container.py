"""DKW2 raster chart container (``.dkw2`` files).

This module parses the container structure of a ``.dkw2`` file: the fixed
header, the trailing metadata tags, and the two tile tables.  It knows
nothing about pixels — see :mod:`dkw2.codec` for the tile codec and
:mod:`dkw2.chart` for a georeferenced view of the chart.

File layout (all integers little-endian)
----------------------------------------
::

    0x0000  char[8]   magic "Stc DKW2"
    0x0008  u32       version dword (see FORMAT_VERSIONS)
    0x000c  u64       trailer block size
    0x0014  u64       end of the level-0 tile data area
    0x001c  u64       tile table A offset
    0x0024  u64       tile table A size in bytes (= count * 16)
    0x002c  u64       tile table A entry count (level-0 tiles)
    0x0034  u64       start of the mip tile data area
    0x003c  u64       end of the mip tile data area
    0x0044  u64       tile table B offset
    0x004c  u64       extra entries (0)
    0x0054  u64       0
    0x005c  u64       tile table B offset (repeat of 0x0044)
    0x0064  u64       tile table B size in bytes (= count * 16)
    0x006c  u64       tile table B entry count (mip-level tiles)
    0x0074  u64 + 0x007c u32   tag 1 offset/length (marker tag, unused here)
    0x0084  u64 + 0x008c u32   tag 2 offset/length (border polygon)
    0x0094  u64 + 0x009c u32   tag 3 offset/length (chart info + calibration)
    0x00a4  u32       image width in pixels
    0x00a8  u32       image height in pixels
    0x00ac  u32       mip level count (level 0 plus mip levels)

The three trailing tags are XOR-masked with the position-dependent keystream
byte ``(0xA6 + i) & 0xFF`` — see :func:`unmask_tag`.

Tile tables hold ``count`` entries of 16 bytes each::

    u64 offset    u32 length    u32 flags

``flags & 0xF == 6`` selects the block codec (see :mod:`dkw2.codec`);
``flags & 0x400`` marks tiles that carry an alpha mask.

Tag 2 (border polygon)::

    i32 count, then count x (i32 x, i32 y) pixel coordinates

Tag 3 (chart info + calibration), after unmasking::

    0x018  lpstr set_id, set_name, module_name, module_code,
           chart_name, chart_code          (lpstr = u32 length + bytes)
           u16  edition_year
           lpstr edition_date
           4 bytes marker
           lpstr producer
           8 bytes marker
           lpstr source
           lpstr copyright_owner
           lpstr copyright_holder
           i32 misc[4]
    0x101  2 calibration points, each stored as 2 x f64 pixel coordinates
           followed by 2 x (f64 merc_x, f64 merc_y) spherical-Mercator metres
    tail   last 15 bytes; bytes 6..9 of that tail are the 3-letter datum
"""

from __future__ import annotations

import os
import struct
from dataclasses import dataclass, field
from typing import BinaryIO, Optional

from .binary import Reader, f64, i32, u16, u32, u64

MAGIC = b"Stc DKW2"
HEADER_SIZE = 0xB4

#: Known header version dwords mapped to their format version number.
FORMAT_VERSIONS = {
    0x00000000: 1,
    0x01000000: 2,
    0x01000001: 3,
    0x01000002: 4,
    0x02000000: 5,
    0x02010000: 6,
    0x02010001: 7,
}

TILE_ENTRY_SIZE = 16

TAG_MASK_SEED = 0xA6  # tag keystream byte: (TAG_MASK_SEED + i) & 0xFF


class Dkw2FormatError(ValueError):
    """Raised when a file does not follow the DKW2 container format."""


def unmask_tag(blob: bytes) -> bytes:
    """Remove the tag XOR mask: byte *i* is XORed with ``(0xA6 + i) & 0xFF``."""
    return bytes(b ^ ((TAG_MASK_SEED + i) & 0xFF) for i, b in enumerate(blob))


@dataclass(frozen=True)
class Header:
    """Parsed 0xB4-byte file header (offsets documented in the module docstring)."""

    version_dword: int
    trailer_size: int
    level0_data_end: int
    table_a_offset: int
    table_a_size: int
    table_a_count: int
    mip_data_start: int
    mip_data_end: int
    table_b_offset: int
    table_b_offset_repeat: int
    table_b_size: int
    table_b_count: int
    tag1_offset: int
    tag1_length: int
    tag2_offset: int
    tag2_length: int
    tag3_offset: int
    tag3_length: int
    width: int
    height: int
    mip_levels: int

    @property
    def format_version(self) -> int:
        """Format version number (see :data:`FORMAT_VERSIONS`), 0 if unknown."""
        return FORMAT_VERSIONS.get(self.version_dword, 0)

    @classmethod
    def parse(cls, block: bytes) -> "Header":
        """Parse the header from the first :data:`HEADER_SIZE` bytes of a file."""
        if len(block) < HEADER_SIZE:
            raise Dkw2FormatError(
                f"file too small for a DKW2 header: {len(block)} < {HEADER_SIZE:#x} bytes"
            )
        if block[:8] != MAGIC:
            raise Dkw2FormatError(f"bad magic {block[:8]!r}, expected {MAGIC!r}")
        return cls(
            version_dword=u32(block, 0x08),
            trailer_size=u64(block, 0x0C),
            level0_data_end=u64(block, 0x14),
            table_a_offset=u64(block, 0x1C),
            table_a_size=u64(block, 0x24),
            table_a_count=u64(block, 0x2C),
            mip_data_start=u64(block, 0x34),
            mip_data_end=u64(block, 0x3C),
            table_b_offset=u64(block, 0x44),
            table_b_offset_repeat=u64(block, 0x5C),
            table_b_size=u64(block, 0x64),
            table_b_count=u64(block, 0x6C),
            tag1_offset=u64(block, 0x74),
            tag1_length=u32(block, 0x7C),
            tag2_offset=u64(block, 0x84),
            tag2_length=u32(block, 0x8C),
            tag3_offset=u64(block, 0x94),
            tag3_length=u32(block, 0x9C),
            width=u32(block, 0xA4),
            height=u32(block, 0xA8),
            mip_levels=u32(block, 0xAC),
        )


@dataclass(frozen=True)
class TileEntry:
    """One 16-byte tile-table entry: where a tile's payload lives."""

    offset: int
    length: int
    flags: int

    @property
    def codec(self) -> int:
        return self.flags & 0xF

    @property
    def has_alpha_flag(self) -> bool:
        return bool(self.flags & 0x400)


@dataclass(frozen=True)
class CalibrationPoint:
    """One calibration point: pixel coordinate paired with Mercator metres."""

    px: float
    py: float
    merc_x: float
    merc_y: float

    def as_dict(self) -> dict[str, float]:
        return {"px": self.px, "py": self.py, "merc_x": self.merc_x, "merc_y": self.merc_y}


@dataclass
class ChartInfo:
    """Contents of tag 3 (chart info + calibration), unmasked."""

    set_id: str = ""
    set_name: str = ""
    module_name: str = ""
    module_code: str = ""
    chart_name: str = ""
    chart_code: str = ""
    edition_year: int = 0
    edition_date: str = ""
    producer: str = ""
    source: str = ""
    copyright_owner: str = ""
    copyright_holder: str = ""
    misc_ints: list[int] = field(default_factory=list)
    calibration: list[CalibrationPoint] = field(default_factory=list)
    datum: str = ""


def parse_border_tag(blob: bytes) -> Optional[list[tuple[int, int]]]:
    """Parse tag 2: ``i32`` point count + count x (i32 x, i32 y) pixels."""
    if len(blob) < 4:
        return None
    n = i32(blob, 0)
    if n <= 0 or 4 + 8 * n > len(blob):
        return None
    return [(i32(blob, 4 + 8 * i), i32(blob, 8 + 8 * i)) for i in range(n)]


def parse_info_tag(blob: bytes) -> ChartInfo:
    """Parse tag 3 (already unmasked) into a :class:`ChartInfo`."""
    info = ChartInfo()
    r = Reader(blob)
    r.seek(0x18)
    for attr in ("set_id", "set_name", "module_name", "module_code",
                 "chart_name", "chart_code"):
        setattr(info, attr, r.lpstr())
    info.edition_year = r.u16()
    info.edition_date = r.lpstr()
    r.skip(4)            # marker bytes
    info.producer = r.lpstr()
    r.skip(8)            # marker bytes
    info.source = r.lpstr()
    info.copyright_owner = r.lpstr()
    info.copyright_holder = r.lpstr()
    info.misc_ints = [r.i32() for _ in range(4)]

    # Calibration at 0x101: two pixel points, then two Mercator metre points.
    # File order: px0, py0, px1, py1, merc_x0, merc_y0, merc_x1, merc_y1.
    r.seek(0x101)
    v = [r.f64() for _ in range(8)]
    info.calibration = [
        CalibrationPoint(px=v[0], py=v[1], merc_x=v[4], merc_y=v[5]),
        CalibrationPoint(px=v[2], py=v[3], merc_x=v[6], merc_y=v[7]),
    ]

    # The datum is a 3-letter code in the last 15 bytes (offset 6..9 of the tail).
    if len(blob) >= 15:
        info.datum = blob[-15 + 6 : -15 + 9].decode("latin-1")
    return info


def read_tile_table(f: BinaryIO, offset: int, count: int) -> list[TileEntry]:
    """Read ``count`` 16-byte tile-table entries starting at ``offset``."""
    f.seek(offset)
    raw = f.read(count * TILE_ENTRY_SIZE)
    if len(raw) < count * TILE_ENTRY_SIZE:
        raise Dkw2FormatError(
            f"tile table at {offset:#x} truncated: got {len(raw)} bytes, "
            f"expected {count * TILE_ENTRY_SIZE}"
        )
    entries = []
    for i in range(count):
        o = i * TILE_ENTRY_SIZE
        entries.append(TileEntry(u64(raw, o), u32(raw, o + 8), u32(raw, o + 12)))
    return entries


class Container:
    """Random-access reader for one open ``.dkw2`` file.

    Parses the header and the metadata tags on construction; tile tables are
    read on demand via :meth:`level0_entries` / :meth:`mip_entries`.
    """

    def __init__(self, path: str) -> None:
        self.path = path
        self.file: BinaryIO = open(path, "rb")
        try:
            self.header = Header.parse(self.read_at(0, HEADER_SIZE))
            if self.header.width == 0 or self.header.height == 0:
                raise Dkw2FormatError("chart has zero size")
            self.border: Optional[list[tuple[int, int]]] = None
            self.info = ChartInfo()
            if self.header.tag2_length:
                blob = unmask_tag(self.read_at(self.header.tag2_offset, self.header.tag2_length))
                self.border = parse_border_tag(blob)
            if self.header.tag3_length:
                blob = unmask_tag(self.read_at(self.header.tag3_offset, self.header.tag3_length))
                self.info = parse_info_tag(blob)
        except Exception:
            self.file.close()
            raise

    # -- lifecycle ---------------------------------------------------------
    def close(self) -> None:
        self.file.close()

    def __enter__(self) -> "Container":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    # -- raw access --------------------------------------------------------
    def read_at(self, offset: int, length: int) -> bytes:
        """Read ``length`` bytes at absolute file ``offset``."""
        self.file.seek(offset)
        data = self.file.read(length)
        if len(data) < length:
            raise Dkw2FormatError(
                f"read at {offset:#x} truncated: got {len(data)} of {length} bytes"
            )
        return data

    def read_tile_payload(self, entry: TileEntry) -> bytes:
        """Read the raw payload bytes of one tile-table entry."""
        return self.read_at(entry.offset, entry.length)

    # -- tile tables -------------------------------------------------------
    def level0_entries(self) -> list[TileEntry]:
        """Tile table A: the level-0 (full resolution) tiles, row-major."""
        return read_tile_table(self.file, self.header.table_a_offset, self.header.table_a_count)

    def mip_entries(self) -> list[TileEntry]:
        """Tile table B: all mip-level tiles, level by level, row-major."""
        return read_tile_table(self.file, self.header.table_b_offset, self.header.table_b_count)

    def __repr__(self) -> str:
        h = self.header
        return (
            f"Container({os.path.basename(self.path)!r}: {h.width}x{h.height}px, "
            f"{h.mip_levels} mip levels, format v{h.format_version})"
        )
