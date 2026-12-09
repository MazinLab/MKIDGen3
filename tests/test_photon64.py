"""The 64-bit photon record of the retired HLS trigger still decodes.

Nothing on this branch emits or consumes this record any more: the driver
that produced it and the FeedlineReadoutServer client that read it back are
gone. mkidpynq.PHOTON_DTYPE and mkidpynq.unpack_photons are kept only so
captures already on disk remain readable, and this is their one test.

Layout of the packed uint64: phase in bits [15:0], channel id in [27:16],
time in [63:28].
"""
import numpy as np
import pytest

from mkidgen3.mkidpynq import PHOTON_DTYPE, unpack_photons


def _pack(time, rid, phase):
    return ((np.asarray(time, np.uint64) << np.uint64(28))
            | (np.asarray(rid, np.uint64) << np.uint64(16))
            | (np.asarray(phase, np.int16).view(np.uint16).astype(np.uint64)))


def test_dtype():
    assert PHOTON_DTYPE == np.dtype([('time', np.uint64), ('phase', np.int16),
                                     ('id', np.uint16)])


def test_unpack_fields():
    time = np.array([0, 1, 123456789, (1 << 36) - 1], np.uint64)
    rid = np.array([0, 2047, 1035, 4095], np.uint64)
    phase = np.array([0, -1, 32767, -32768], np.int16)
    photons = unpack_photons(_pack(time, rid, phase))
    assert photons.dtype == PHOTON_DTYPE and photons.shape == (4,)
    np.testing.assert_array_equal(photons['time'], time)
    np.testing.assert_array_equal(photons['id'], rid)
    np.testing.assert_array_equal(photons['phase'], phase)


def test_unpack_accumulates_into_an_existing_array():
    packed = _pack([5, 6, 7], [1, 2, 3], [-10, 20, -30])
    out = np.zeros(8, dtype=PHOTON_DTYPE)
    assert unpack_photons(packed, out=out, n=4) is out
    np.testing.assert_array_equal(out['time'][4:7], [5, 6, 7])
    np.testing.assert_array_equal(out['id'][4:7], [1, 2, 3])
    np.testing.assert_array_equal(out['phase'][4:7], [-10, 20, -30])
    assert not out['time'][:4].any() and out['time'][7] == 0
    with pytest.raises(IndexError):
        unpack_photons(packed, out=out, n=6)
