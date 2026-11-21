"""Little-endian binary reading helpers.

All integers in the DKW2 file format are stored little-endian.  This module
provides a small, dependency-free :class:`Reader` used throughout the
package, plus module-level unpack functions for random-access parsing of
fixed-offset structures such as the file header.
"""

from __future__ import annotations

import struct
from typing import Union

BytesLike = Union[bytes, bytearray, memoryview]


def u16(buf: BytesLike, off: int) -> int:
    """Read an unsigned 16-bit little-endian integer at ``off``."""
    return struct.unpack_from("<H", buf, off)[0]


def u32(buf: BytesLike, off: int) -> int:
    """Read an unsigned 32-bit little-endian integer at ``off``."""
    return struct.unpack_from("<I", buf, off)[0]


def u64(buf: BytesLike, off: int) -> int:
    """Read an unsigned 64-bit little-endian integer at ``off``."""
    return struct.unpack_from("<Q", buf, off)[0]


def i32(buf: BytesLike, off: int) -> int:
    """Read a signed 32-bit little-endian integer at ``off``."""
    return struct.unpack_from("<i", buf, off)[0]


def f64(buf: BytesLike, off: int) -> float:
    """Read a 64-bit IEEE-754 little-endian double at ``off``."""
    return struct.unpack_from("<d", buf, off)[0]


class Reader:
    """Sequential little-endian reader over a bytes-like buffer.

    Usage::

        r = Reader(blob, pos=0x18)
        name = r.lpstr()
        year = r.u16()
    """

    __slots__ = ("data", "pos")

    def __init__(self, data: BytesLike, pos: int = 0) -> None:
        self.data = data
        self.pos = pos

    def __len__(self) -> int:
        return len(self.data)

    @property
    def remaining(self) -> int:
        """Number of unread bytes."""
        return len(self.data) - self.pos

    def seek(self, pos: int) -> None:
        if pos < 0 or pos > len(self.data):
            raise EOFError(f"seek to {pos:#x} outside buffer of {len(self.data):#x} bytes")
        self.pos = pos

    def skip(self, n: int) -> None:
        self.seek(self.pos + n)

    def read(self, n: int) -> bytes:
        """Read ``n`` raw bytes and advance."""
        end = self.pos + n
        if end > len(self.data):
            raise EOFError(
                f"need {n} bytes at {self.pos:#x}, buffer holds {len(self.data):#x}"
            )
        chunk = bytes(self.data[self.pos:end])
        self.pos = end
        return chunk

    def u8(self) -> int:
        return self.read(1)[0]

    def u16(self) -> int:
        return struct.unpack("<H", self.read(2))[0]

    def u32(self) -> int:
        return struct.unpack("<I", self.read(4))[0]

    def u64(self) -> int:
        return struct.unpack("<Q", self.read(8))[0]

    def i32(self) -> int:
        return struct.unpack("<i", self.read(4))[0]

    def f64(self) -> float:
        return struct.unpack("<d", self.read(8))[0]

    def lpstr(self, encoding: str = "latin-1") -> str:
        """Read a length-prefixed string: ``u32`` byte count + raw bytes."""
        n = self.u32()
        return self.read(n).decode(encoding)
