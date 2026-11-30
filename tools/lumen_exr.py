"""NumPy-only reader and writer for the EXR files Lumen produces.

Lumen writes single-part scanline OpenEXR files with uncompressed HALF
channels (see src/lumen/io/exr.h). This module reads and writes the same
subset, plus FLOAT and UINT channels on read, so the Python side of the
pipeline (dataset loader, baselines, evaluation) needs no native EXR library.

    import lumen_exr
    rgb = lumen_exr.read_rgb("frame/beauty_s0.exr")        # (H, W, 3) float32
    depth = lumen_exr.read_channel("frame/depth.exr", "Z")  # (H, W) float32
    lumen_exr.write_rgb("out.exr", rgb)

Compressed files (ZIP, PIZ, ...) are rejected with a clear error.
"""

from __future__ import annotations

import struct
from pathlib import Path

import numpy as np

MAGIC = 20000630
UINT, HALF, FLOAT = 0, 1, 2
HALF_MAX = 65504.0
_COMPRESSION = ["NONE", "RLE", "ZIPS", "ZIP", "PIZ", "PXR24", "B44", "B44A", "DWAA", "DWAB"]
_DTYPE = {UINT: np.dtype("<u4"), HALF: np.dtype("<f2"), FLOAT: np.dtype("<f4")}


class ExrError(RuntimeError):
    pass


def _cstr(buf: bytes, pos: int) -> tuple[str, int]:
    end = buf.index(b"\0", pos)
    return buf[pos:end].decode("latin-1"), end + 1


def read_exr(path: str | Path, with_attributes: bool = False):
    """Returns {channel name: (H, W) float32 array}, optionally with string attributes."""
    buf = Path(path).read_bytes()
    if len(buf) < 8 or struct.unpack_from("<I", buf, 0)[0] != MAGIC:
        raise ExrError(f"{path}: not an OpenEXR file")
    version = struct.unpack_from("<I", buf, 4)[0]
    if version & 0xFF != 2:
        raise ExrError(f"{path}: unsupported EXR version")
    if version & (0x200 | 0x800 | 0x1000):
        raise ExrError(f"{path}: tiled, deep or multi-part EXR files are not supported")

    pos = 8
    channels: list[tuple[str, int]] = []
    compression = None
    window = None
    attributes: dict[str, str] = {}
    while True:
        name, pos = _cstr(buf, pos)
        if not name:
            break
        typ, pos = _cstr(buf, pos)
        (size,) = struct.unpack_from("<i", buf, pos)
        pos += 4
        value = buf[pos:pos + size]
        if name == "channels" and typ == "chlist":
            p = 0
            while True:
                cname, p = _cstr(value, p)
                if not cname:
                    break
                ptype, _plinear, xs, ys = struct.unpack_from("<iB3xii", value, p)
                p += 16
                if xs != 1 or ys != 1:
                    raise ExrError(f"{path}: subsampled channels are not supported")
                if ptype not in _DTYPE:
                    raise ExrError(f"{path}: unknown pixel type {ptype}")
                channels.append((cname, ptype))
        elif name == "compression":
            compression = value[0]
        elif name == "dataWindow" and typ == "box2i":
            window = struct.unpack("<iiii", value)
        elif typ == "string":
            attributes[name] = value.decode("utf-8", errors="replace")
        pos += size
    if not channels or window is None:
        raise ExrError(f"{path}: missing channels or dataWindow")
    if compression != 0:
        cname = _COMPRESSION[compression] if compression is not None and compression < len(_COMPRESSION) else compression
        raise ExrError(f"{path}: compression {cname} is not supported (Lumen writes uncompressed EXR)")

    xmin, ymin, xmax, ymax = window
    width, height = xmax - xmin + 1, ymax - ymin + 1
    offsets = np.frombuffer(buf, dtype="<u8", count=height, offset=pos)
    line_bytes = sum(_DTYPE[t].itemsize for _, t in channels) * width
    out = {name: np.empty((height, width), dtype=np.float32) for name, _ in channels}
    for off in offsets:
        off = int(off)
        y, size = struct.unpack_from("<ii", buf, off)
        y -= ymin
        if size != line_bytes or not 0 <= y < height:
            raise ExrError(f"{path}: corrupt scanline block")
        p = off + 8
        for name, ptype in channels:
            dt = _DTYPE[ptype]
            out[name][y] = np.frombuffer(buf, dtype=dt, count=width, offset=p)
            p += dt.itemsize * width
    return (out, attributes) if with_attributes else out


def write_exr(path: str | Path, channels: dict[str, np.ndarray], attributes: dict[str, str] | None = None) -> None:
    """Writes (H, W) arrays as uncompressed HALF channels, clamped to the finite half range."""
    if not channels:
        raise ExrError("write_exr: no channels")
    names = sorted(channels)
    arrays = [np.asarray(channels[n], dtype=np.float32) for n in names]
    height, width = arrays[0].shape
    if any(a.shape != (height, width) for a in arrays):
        raise ExrError("write_exr: channels differ in shape")

    def attr(name: str, typ: str, payload: bytes) -> bytes:
        return name.encode() + b"\0" + typ.encode() + b"\0" + struct.pack("<i", len(payload)) + payload

    chlist = b"".join(n.encode() + b"\0" + struct.pack("<iB3xii", HALF, 0, 1, 1) for n in names) + b"\0"
    header = struct.pack("<II", MAGIC, 2)
    header += attr("channels", "chlist", chlist)
    header += attr("compression", "compression", b"\0")
    box = struct.pack("<iiii", 0, 0, width - 1, height - 1)
    header += attr("dataWindow", "box2i", box) + attr("displayWindow", "box2i", box)
    header += attr("lineOrder", "lineOrder", b"\0")
    header += attr("pixelAspectRatio", "float", struct.pack("<f", 1.0))
    header += attr("screenWindowCenter", "v2f", struct.pack("<ff", 0.0, 0.0))
    header += attr("screenWindowWidth", "float", struct.pack("<f", 1.0))
    for k, v in (attributes or {}).items():
        header += attr(k, "string", v.encode("utf-8"))
    header += b"\0"

    line_bytes = len(names) * width * 2
    first = len(header) + 8 * height
    offsets = (first + np.arange(height, dtype=np.uint64) * np.uint64(8 + line_bytes)).astype("<u8")
    lines = np.empty((height, 8 + line_bytes), dtype=np.uint8)
    lines[:, 0:4] = np.arange(height, dtype="<i4").view(np.uint8).reshape(height, 4)
    lines[:, 4:8] = np.frombuffer(struct.pack("<i", line_bytes), dtype=np.uint8)
    for c, a in enumerate(arrays):
        half = np.clip(a, -HALF_MAX, HALF_MAX).astype("<f2")
        lines[:, 8 + c * width * 2: 8 + (c + 1) * width * 2] = half.view(np.uint8).reshape(height, width * 2)
    with open(path, "wb") as f:
        f.write(header)
        f.write(offsets.tobytes())
        f.write(lines.tobytes())


def read_rgb(path: str | Path) -> np.ndarray:
    """(H, W, 3) float32 from channels R, G, B."""
    ch = read_exr(path)
    try:
        return np.stack([ch["R"], ch["G"], ch["B"]], axis=-1)
    except KeyError as e:
        raise ExrError(f"{path}: missing channel {e}") from None


def read_channel(path: str | Path, name: str | None = None) -> np.ndarray:
    """(H, W) float32; with name=None the file must have exactly one channel."""
    ch = read_exr(path)
    if name is None:
        if len(ch) != 1:
            raise ExrError(f"{path}: expected one channel, found {sorted(ch)}")
        return next(iter(ch.values()))
    if name not in ch:
        raise ExrError(f"{path}: no channel {name}")
    return ch[name]


def write_rgb(path: str | Path, rgb: np.ndarray, attributes: dict[str, str] | None = None) -> None:
    rgb = np.asarray(rgb)
    write_exr(path, {"R": rgb[..., 0], "G": rgb[..., 1], "B": rgb[..., 2]}, attributes)


def write_channel(path: str | Path, data: np.ndarray, name: str = "Z", attributes: dict[str, str] | None = None) -> None:
    write_exr(path, {name: data}, attributes)
