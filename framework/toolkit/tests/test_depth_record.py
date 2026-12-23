"""J4: the ledger's recorded depth is lossless and small (``mapnav_toolkit.depth_record``): every float comes back bit
for bit (NaN payloads, infinities, negative zero, denormals), the key stays the content's hash, one reading gives one
file's bytes, and an old run's raw file still reads."""
import hashlib
import io
import zipfile

import numpy as np
import pytest

from mapnav_toolkit import depth_record


def _reading(seed=0, width=64, height=36):
    rng = np.random.default_rng(seed)
    depth = (rng.random((height, width), dtype=np.float32) * 40.0 + 0.2).astype("<f4")
    bits = depth.view("<u4")
    bits[0, :4] = [0x7FC00001, 0x7F800000, 0xFF800000, 0x80000000]      # NaN with a payload, +inf, -inf, -0.0
    bits[1, :2] = [0x00000001, 0x007FFFFF]                               # denormals
    depth[2:5, :] = np.nan                                                # no return: whole rows
    return depth.tobytes(), width, height


def test_a_reading_round_trips_bit_for_bit_and_keeps_its_content_key(tmp_path):
    raw, width, height = _reading()
    sha = hashlib.sha256(raw).hexdigest()
    path = depth_record.write(tmp_path, raw, width, height, sha)
    assert path.name == f"{sha}{depth_record.SUFFIX}"
    assert depth_record.read(path, sha) == raw
    assert depth_record.recorded(tmp_path, sha) == path


def test_a_smooth_frame_is_small_and_the_bytes_are_one_readings():
    yy, xx = np.mgrid[0:720, 0:1280].astype(np.float32)
    depth = (2.0 + 0.004 * yy + 0.0005 * xx + np.random.default_rng(3).normal(0, 1e-4, (720, 1280))).astype("<f4")
    raw = depth.tobytes()
    data = depth_record.encode(raw, 1280, 720)
    assert len(data) < 0.6 * len(raw)                          # a smooth floor: well under the raw size
    assert data == depth_record.encode(raw, 1280, 720)          # fixed member times: the same bytes
    assert depth_record.decode(data) == raw
    with np.load(io.BytesIO(data), allow_pickle=False) as archive:      # an .npz NumPy reads with no pickle
        assert str(archive["codec"]) == depth_record.CODEC and list(archive["shape"]) == [720, 1280]


def test_an_old_raw_file_still_reads(tmp_path):
    raw, width, height = _reading(1)
    sha = hashlib.sha256(raw).hexdigest()
    old = tmp_path / f"{sha}{depth_record.RAW_SUFFIX}"
    old.write_bytes(raw)
    assert depth_record.recorded(tmp_path, sha) == old and depth_record.read(old, sha) == raw


def test_a_file_that_is_not_its_key_or_not_a_record_is_refused(tmp_path):
    raw, width, height = _reading(2)
    sha = hashlib.sha256(raw).hexdigest()
    path = depth_record.write(tmp_path, raw, width, height, sha)
    other, _, _ = _reading(5)
    path.write_bytes(depth_record.encode(other, width, height))        # another reading under this key
    with pytest.raises(ValueError, match="does not hold the depth"):
        depth_record.read(path, sha)
    assert depth_record.read(path) == other                             # control: read without the key
    bogus = tmp_path / f"{sha}x{depth_record.SUFFIX}"
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("planes.npy", b"no")
    bogus.write_bytes(buffer.getvalue())
    with pytest.raises(ValueError, match="not a recorded depth file"):
        depth_record.read(bogus)
    with pytest.raises(ValueError, match="no recorded depth file"):
        depth_record.read(tmp_path / "x.png") if (tmp_path / "x.png").write_bytes(b"") is not None else None
    with pytest.raises(ValueError, match="is not 64 x 36 float32 samples"):
        depth_record.encode(raw[:-4], width, height)
