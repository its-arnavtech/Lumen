"""Minimal half-float OpenEXR scanline I/O.

The preferred backend is the optional ``OpenEXR`` Python package. This module also
contains a small, dependency-free reader/writer for uncompressed scanline EXR files.
The fallback is intentionally strict: it supports the subset written by
``write_exr`` and rejects compressed or deep/multi-part files with a clear error.
"""

from __future__ import annotations

import io
import struct
from pathlib import Path
from typing import BinaryIO

import numpy as np

MAGIC = 20000630
VERSION = 2
COMPRESSION_NONE = 0

_PIXEL_DTYPES = {
    0: np.dtype("<u4"),  # UINT
    1: np.dtype("<f2"),  # HALF
    2: np.dtype("<f4"),  # FLOAT
}
_PIXEL_SIZES = {0: 4, 1: 2, 2: 4}


class EXRError(ValueError):
    """Raised when an EXR file is unsupported or malformed."""


def _cstring(value: bytes) -> bytes:
    return value + b"\0"


def _read_cstring(stream: BinaryIO) -> bytes:
    out = bytearray()
    while True:
        c = stream.read(1)
        if not c:
            raise EXRError("unexpected end of file while reading string")
        if c == b"\0":
            return bytes(out)
        out.extend(c)


def _pack_attribute(name: str, kind: str, payload: bytes) -> bytes:
    return (
        _cstring(name.encode())
        + _cstring(kind.encode())
        + struct.pack("<I", len(payload))
        + payload
    )


def _channel_names(count: int) -> list[str]:
    if count == 1:
        return ["Y"]
    names = ["R", "G", "B", "A"]
    if count > len(names):
        raise EXRError("fallback EXR writer supports at most four channels")
    return names[:count]


def write_exr(path: str | Path, image: np.ndarray) -> None:
    """Write a half-float, uncompressed scanline OpenEXR image.

    ``image`` must have shape ``(height, width)`` or ``(height, width, channels)``.
    Values are converted to IEEE half precision. With no compression, reading the
    file back through :func:`read_exr` preserves the half-precision bits exactly.
    """

    arr = np.asarray(image)
    if arr.ndim == 2:
        arr = arr[:, :, None]
    if arr.ndim != 3:
        raise EXRError(f"expected HxW or HxWxC image, got shape {arr.shape}")
    height, width, channels = arr.shape
    if height <= 0 or width <= 0:
        raise EXRError("image dimensions must be positive")
    arr16 = np.ascontiguousarray(arr.astype(np.float16, copy=False))

    canonical = _channel_names(channels)
    file_channels = sorted(canonical)
    by_name = {name: arr16[:, :, index] for index, name in enumerate(canonical)}

    chlist = bytearray()
    for name in file_channels:
        chlist.extend(_cstring(name.encode()))
        chlist.extend(struct.pack("<i", 1))  # HALF
        chlist.extend(b"\0\0\0\0")  # pLinear + reserved
        chlist.extend(struct.pack("<ii", 1, 1))
    chlist.extend(b"\0")

    header = bytearray()
    header.extend(_pack_attribute("channels", "chlist", bytes(chlist)))
    header.extend(_pack_attribute("compression", "compression", bytes([COMPRESSION_NONE])))
    box = struct.pack("<iiii", 0, 0, width - 1, height - 1)
    header.extend(_pack_attribute("dataWindow", "box2i", box))
    header.extend(_pack_attribute("displayWindow", "box2i", box))
    header.extend(_pack_attribute("lineOrder", "lineOrder", b"\0"))
    header.extend(_pack_attribute("pixelAspectRatio", "float", struct.pack("<f", 1.0)))
    header.extend(_pack_attribute("screenWindowCenter", "v2f", struct.pack("<ff", 0.0, 0.0)))
    header.extend(_pack_attribute("screenWindowWidth", "float", struct.pack("<f", 1.0)))
    header.extend(b"\0")

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as stream:
        stream.write(struct.pack("<II", MAGIC, VERSION))
        stream.write(header)
        offset_table_start = stream.tell()
        stream.write(b"\0" * (8 * height))
        offsets: list[int] = []
        bytes_per_channel = width * 2
        packed_size = channels * bytes_per_channel
        for y in range(height):
            offsets.append(stream.tell())
            stream.write(struct.pack("<ii", y, packed_size))
            for name in file_channels:
                row = np.ascontiguousarray(by_name[name][y, :])
                stream.write(row.tobytes(order="C"))
        end = stream.tell()
        stream.seek(offset_table_start)
        for offset in offsets:
            stream.write(struct.pack("<Q", offset))
        stream.seek(end)


def _parse_chlist(payload: bytes) -> list[tuple[str, int]]:
    stream = io.BytesIO(payload)
    channels: list[tuple[str, int]] = []
    while True:
        name = _read_cstring(stream)
        if not name:
            return channels
        raw = stream.read(16)
        if len(raw) != 16:
            raise EXRError("malformed chlist attribute")
        pixel_type = struct.unpack("<i", raw[:4])[0]
        x_sampling, y_sampling = struct.unpack("<ii", raw[8:16])
        if x_sampling != 1 or y_sampling != 1:
            raise EXRError("subsampled channels are not supported")
        channels.append((name.decode(), pixel_type))


def _read_header(stream: BinaryIO) -> dict[str, tuple[str, bytes]]:
    attrs: dict[str, tuple[str, bytes]] = {}
    while True:
        name = _read_cstring(stream)
        if not name:
            return attrs
        kind = _read_cstring(stream)
        size_raw = stream.read(4)
        if len(size_raw) != 4:
            raise EXRError("malformed attribute size")
        size = struct.unpack("<I", size_raw)[0]
        payload = stream.read(size)
        if len(payload) != size:
            raise EXRError("truncated attribute payload")
        attrs[name.decode()] = (kind.decode(), payload)


def _read_fallback(path: Path) -> np.ndarray:
    with path.open("rb") as stream:
        fixed = stream.read(8)
        if len(fixed) != 8:
            raise EXRError("file is too short to be EXR")
        magic, version = struct.unpack("<II", fixed)
        if magic != MAGIC:
            raise EXRError("not an OpenEXR file")
        if version != VERSION:
            raise EXRError(
                f"unsupported EXR version/flags field {version}; multipart/deep files need OpenEXR"
            )
        attrs = _read_header(stream)

        compression = attrs.get("compression", ("", b""))[1]
        if compression != bytes([COMPRESSION_NONE]):
            raise EXRError("compressed EXR requires the optional OpenEXR backend")
        channels = _parse_chlist(attrs["channels"][1])
        if not channels:
            raise EXRError("EXR file has no channels")
        pixel_types = {pixel_type for _, pixel_type in channels}
        if len(pixel_types) != 1:
            raise EXRError("mixed channel pixel types are not supported")
        pixel_type = pixel_types.pop()
        if pixel_type not in _PIXEL_DTYPES:
            raise EXRError(f"unsupported EXR pixel type {pixel_type}")
        dtype = _PIXEL_DTYPES[pixel_type]
        component_size = _PIXEL_SIZES[pixel_type]

        box = attrs["dataWindow"][1]
        xmin, ymin, xmax, ymax = struct.unpack("<iiii", box)
        width = xmax - xmin + 1
        height = ymax - ymin + 1
        if width <= 0 or height <= 0:
            raise EXRError("invalid EXR dataWindow")

        # One uncompressed scanline per chunk. Skip the line-offset table; chunk
        # headers still carry the true y coordinate, so increasing/decreasing line
        # order both decode correctly.
        stream.seek(8 * height, io.SEEK_CUR)
        channel_data = {name: np.empty((height, width), dtype=dtype) for name, _ in channels}
        seen: set[int] = set()
        expected_size = width * len(channels) * component_size
        for _ in range(height):
            chunk_header = stream.read(8)
            if len(chunk_header) != 8:
                raise EXRError("truncated scanline chunk header")
            y, packed_size = struct.unpack("<ii", chunk_header)
            if packed_size != expected_size:
                raise EXRError(
                    f"unsupported scanline packed size {packed_size}; expected {expected_size}"
                )
            row = y - ymin
            if row < 0 or row >= height:
                raise EXRError(f"scanline y={y} outside dataWindow")
            for name, _ in channels:
                raw = stream.read(width * component_size)
                if len(raw) != width * component_size:
                    raise EXRError("truncated scanline pixel data")
                channel_data[name][row, :] = np.frombuffer(raw, dtype=dtype, count=width)
            seen.add(row)
        if seen != set(range(height)):
            missing = sorted(set(range(height)) - seen)
            raise EXRError(f"missing scanlines: {missing[:5]}")

    file_names = [name for name, _ in channels]
    if {"R", "G", "B"}.issubset(file_names):
        ordered = [name for name in ["R", "G", "B", "A"] if name in file_names]
        ordered.extend(name for name in file_names if name not in ordered)
    else:
        ordered = file_names
    image = np.stack([channel_data[name] for name in ordered], axis=-1)
    if image.shape[-1] == 1 and file_names == ["Y"]:
        return image
    return image


def _read_with_openexr(path: Path) -> np.ndarray | None:
    try:
        import Imath  # type: ignore[import-not-found]
        import OpenEXR  # type: ignore[import-not-found]
    except Exception:
        return None

    # Traditional PyOpenEXR API (OpenEXR 2.x/3.x). This path supports compressed
    # scanline files and preserves HALF as float16.
    try:
        input_file = OpenEXR.InputFile(str(path))
        header = input_file.header()
        window = header["dataWindow"]
        width = window.max.x - window.min.x + 1
        height = window.max.y - window.min.y + 1
        channel_names = list(header["channels"].keys())
        if {"R", "G", "B"}.issubset(channel_names):
            ordered = [name for name in ["R", "G", "B", "A"] if name in channel_names]
            ordered.extend(name for name in channel_names if name not in ordered)
        else:
            ordered = channel_names
        half_type = Imath.PixelType(Imath.PixelType.HALF)
        arrays = []
        for name in ordered:
            raw = input_file.channel(name, half_type)
            arrays.append(np.frombuffer(raw, dtype=np.float16).reshape(height, width))
        return np.stack(arrays, axis=-1)
    except Exception:
        pass

    # Newer high-level API, present in some OpenEXR 3.x distributions.
    try:
        with OpenEXR.File(str(path)) as exr_file:  # type: ignore[attr-defined]
            parts = exr_file.parts
            if len(parts) != 1:
                raise EXRError("multipart EXR is not supported")
            part = parts[0]
            channels = part.channels
            ordered_names = list(channels.keys())
            if {"R", "G", "B"}.issubset(ordered_names):
                ordered_names = [n for n in ["R", "G", "B", "A"] if n in ordered_names]
            arrays = [np.asarray(part.channels[name].pixels) for name in ordered_names]
            return np.stack(arrays, axis=-1)
    except EXRError:
        raise
    except Exception:
        return None


def read_exr(path: str | Path) -> np.ndarray:
    """Read an EXR image as ``(height, width, channels)``.

    The optional OpenEXR backend is attempted first when installed. If it is not
    available, the strict uncompressed scanline fallback is used. Half precision is
    preserved as ``float16`` rather than upcast.
    """

    path = Path(path)
    external = _read_with_openexr(path)
    if external is not None:
        return external
    return _read_fallback(path)


def write_exr_exact(path: str | Path, image: np.ndarray) -> None:
    """Alias documenting the bit-exact half-float round-trip contract."""

    write_exr(path, image)
