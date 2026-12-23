"""A recorded depth frame on disk, lossless and small (J4): the run ledger's ``sensors/<sha256><suffix>`` files.

A camera's depth is little-endian float32 metres, row-major, ``height`` rows of ``width`` (``perception.DepthFrame``'s
``depth_f32``); its key is the sha256 of those bytes (``runtime.fingerprint``), the content's hash, never the file's,
so the same reading has the same key in an old run and a new one.

- ``RAW_SUFFIX`` (``.depth.f32``): the bytes themselves. What runs made before 10 Nov 2026 recorded (3.7 MB a 1280 x 720
  frame), and what a look's tool data still hands an outside tool (``mapnav_agent.tool_inputs``).
- ``SUFFIX`` (``.depth.npz``): what the ledger writes now, ``CODEC``. A NumPy ``.npz`` (the repository's array
  format: the run log's ``_depth.npz``, the BIM truth caches), read by ``numpy.load`` with no pickle, holding
  ``planes`` (uint8, 4 x N: the four byte planes, low byte first, of the samples' uint32 bit patterns, each row
  differenced along itself, wrapping, so that neighbouring samples' equal high bytes become runs of zeros), ``shape``
  (int64, [height, width]) and ``codec`` (the codec's name). Deflate then takes a 1280 x 720 frame of area C on Isaac
  from 3.69 MB to about 1.6 MB (44%, measured on 20 frames of the paid Isaac trip of 10 Nov 2026), where the array as
  it is would deflate to 80%. The transform is exact on the bit patterns, so every float, a NaN's payload and a
  negative zero included, comes back bit for bit. The zip is written with fixed member times, so one reading gives
  one file's bytes.

``write`` makes the file; ``read`` gives back the raw bytes of either form (``ValueError`` for a file that is
neither, or whose content is not its key when a key is given); ``recorded`` finds a reading's file in a folder.
"""
from __future__ import annotations

import hashlib
import io
from pathlib import Path
import zipfile

RAW_SUFFIX = ".depth.f32"
SUFFIX = ".depth.npz"
CODEC = "mapnav.depth/1 row-delta uint32 byte-planes deflate"
ZIP_TIME = (1980, 1, 1, 0, 0, 0)       # every member's time: the same reading, the same bytes


def _planes(depth_f32: bytes, width: int, height: int):
    import numpy as np
    if len(depth_f32) != width * height * 4:
        raise ValueError(f"depth of {len(depth_f32)} bytes is not {width} x {height} float32 samples")
    bits = np.frombuffer(depth_f32, dtype="<u4").reshape(height, width)
    delta = bits.copy()
    delta[:, 1:] -= bits[:, :-1]                  # uint32: wraps, exact
    return np.ascontiguousarray(delta.astype("<u4").view(np.uint8).reshape(-1, 4).T)


def encode(depth_f32: bytes, width: int, height: int) -> bytes:
    """The ``SUFFIX`` file's bytes of one reading (``CODEC``)."""
    import numpy as np
    arrays = {"planes": _planes(depth_f32, width, height), "shape": np.array([height, width], dtype="<i8"),
              "codec": np.array(CODEC)}
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name, array in arrays.items():
            member = io.BytesIO()
            np.lib.format.write_array(member, array, allow_pickle=False)
            info = zipfile.ZipInfo(f"{name}.npy", date_time=ZIP_TIME)
            info.compress_type = zipfile.ZIP_DEFLATED
            archive.writestr(info, member.getvalue())
    return out.getvalue()


def decode(data: bytes) -> bytes:
    """The raw float32 bytes of a ``SUFFIX`` file's ``data``; ValueError when it is no such file."""
    import numpy as np
    try:
        with np.load(io.BytesIO(data), allow_pickle=False) as archive:
            codec, shape, planes = str(archive["codec"]), archive["shape"], archive["planes"]
    except (OSError, ValueError, KeyError, zipfile.BadZipFile) as exc:
        raise ValueError(f"not a recorded depth file ({CODEC}): {exc}") from None
    if codec != CODEC or shape.shape != (2,) or planes.dtype != np.uint8:
        raise ValueError(f"not a recorded depth file of {CODEC!r}: codec {codec!r}")
    height, width = int(shape[0]), int(shape[1])
    if planes.shape != (4, height * width):
        raise ValueError(f"a recorded depth file whose planes {planes.shape} are not {height} x {width}")
    delta = np.ascontiguousarray(planes.T).view("<u4").reshape(height, width)
    return np.cumsum(delta, axis=1, dtype=np.uint32).astype("<u4").tobytes()


def read(path: str | Path, sha256: str | None = None) -> bytes:
    """The raw float32 bytes of a recorded depth file of either form (``SUFFIX`` decoded, ``RAW_SUFFIX`` as it is);
    with ``sha256`` (its key) ValueError unless the bytes are that content."""
    path = Path(path)
    data = path.read_bytes()
    if path.name.endswith(SUFFIX):
        data = decode(data)
    elif not path.name.endswith(RAW_SUFFIX):
        raise ValueError(f"{path} is no recorded depth file (*{SUFFIX} or *{RAW_SUFFIX})")
    if sha256 is not None and hashlib.sha256(data).hexdigest() != sha256:
        raise ValueError(f"{path} does not hold the depth {sha256} its name says")
    return data


def write(folder: str | Path, depth_f32: bytes, width: int, height: int, sha256: str) -> Path:
    """Record one reading in ``folder`` as ``<sha256>`` + ``SUFFIX`` (written atomically, ``records.atomic_bytes``)."""
    from .records import atomic_bytes
    path = Path(folder) / f"{sha256}{SUFFIX}"
    atomic_bytes(path, encode(depth_f32, width, height))
    return path


def recorded(folder: str | Path, sha256: str) -> Path | None:
    """The file that records the reading ``sha256`` in ``folder``: the compressed one, else an old run's raw one; None
    when neither is there."""
    for suffix in (SUFFIX, RAW_SUFFIX):
        path = Path(folder) / f"{sha256}{suffix}"
        if path.is_file():
            return path
    return None


__all__ = ["CODEC", "RAW_SUFFIX", "SUFFIX", "decode", "encode", "read", "recorded", "write"]
