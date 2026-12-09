"""PhasematchDriver against a recording FIFO (stand-in pynq, see boardstubs).

Geometry of the supported build: two planes (TH2, D2) of two lanes each, 1024
coefficient sets per lane. TH2 filters have 30 taps, D2 filters 15, so a
reload packet is 31 words on TDEST 0/1 and 16 words on TDEST 2/3. Coefficient
words are signed 12 bits, Q11.
"""
from types import SimpleNamespace

import numpy as np
import pytest

from mkidgen3.recordfmt import (FIR_COEFF_MAX, FIR_COEFF_MIN, UNITY_TAP,
                                check_fir_coefficients, fir_reload_packet,
                                quantize_fir_coefficients,
                                unity_coefficient_sets)


class RecordingFifo:
    def __init__(self):
        self.frames = []      # (tdest, uint16 words actually valid)

    def _record(self, data, destination, last_bytes):
        raw = np.asarray(data, dtype=np.uint32).tobytes()
        raw = raw[:len(raw) - (4 - last_bytes)]
        self.frames.append((destination, np.frombuffer(raw, dtype=np.uint16)))

    def tx(self, data, destination=0, last_bytes=4, wait=True,
           check_vacancy=True):
        self._record(data, destination, last_bytes)

    def tx_chunked(self, data, destination=0, last_bytes=4, **kwargs):
        self._record(data, destination, last_bytes)


@pytest.fixture
def phasematch(board):
    module = board.module('mkidgen3.drivers.phasematch')
    fifo = RecordingFifo()
    description = {
        'ip': {f'matched_filter_512x{tdest}':
               {'parameters': {'C_NUM_TAPS': str(taps)}}
               for tdest, taps in enumerate((30, 30, 15, 15))},
        'hierarchies': {'reload': {'ip': {'axi_fifo_mm_s_0': {
            'type': 'xilinx.com:ip:axi_fifo_mm_s:4.3'}}}},
        'fakes': {'reload': SimpleNamespace(axi_fifo_mm_s_0=fifo)},
    }
    assert module.PhasematchDriver.checkhierarchy(description)
    driver = module.PhasematchDriver(description)
    return driver, fifo


def _reloads(fifo):
    """{tdest: {set: taps in coefficient order (index 0 = lag 0)}}."""
    banks = {}
    for tdest, words in fifo.frames:
        if tdest == 4:
            continue
        taps = words[1:][::-1].astype(np.int16)
        banks.setdefault(tdest, {})[int(words[0])] = taps
    return banks


def test_geometry_from_construction(phasematch):
    driver, _ = phasematch
    assert driver.record_version == 3
    assert driver.filter_taps == {'th2': 30, 'd2': 15}
    assert driver.n_lanes == 2 and driver.n_sets == 1024
    assert driver.COEFF_FORMAT == (1, 11)
    driver.record_version = 3                # the daemon's call: a no-op
    with pytest.raises(ValueError, match='record version'):
        driver.record_version = 2


def test_unity_request_loads_plus_2047_on_tap_zero(phasematch):
    driver, fifo = phasematch
    driver.configure(coefficients='unity2048', d2_coefficients='unity2048')
    banks = _reloads(fifo)
    assert sorted(banks) == [0, 1, 2, 3]
    for tdest, n_taps in ((0, 30), (1, 30), (2, 15), (3, 15)):
        assert sorted(banks[tdest]) == list(range(1024))
        for taps in banks[tdest].values():
            assert taps.size == n_taps
            assert taps[0] == 2047           # lag 0, non-inverting
            assert not taps[1:].any()
    # each plane commits on TDEST 4 with the 1024-entry channel sequence
    commits = [words for tdest, words in fifo.frames if tdest == 4]
    assert commits
    assert all(np.array_equal(c, np.arange(1024, dtype=np.uint16))
               for c in commits)


def test_unity_means_the_same_bank_as_an_explicit_array(phasematch):
    driver, fifo = phasematch
    driver.configure(coefficients='unity5', d2_coefficients='unity5')
    by_name = [(t, w.copy()) for t, w in fifo.frames]
    fifo.frames.clear()
    th2 = np.zeros((2048, 30), np.int16)
    d2 = np.zeros((2048, 15), np.int16)
    th2[:5, 0] = 2047
    d2[:5, 0] = 2047
    driver.configure(coefficients=th2, d2_coefficients=d2)
    assert len(fifo.frames) == len(by_name)
    for (t0, w0), (t1, w1) in zip(by_name, fifo.frames):
        assert t0 == t1 and np.array_equal(w0, w1)


def test_reload_packet_lengths_and_destinations(phasematch):
    driver, fifo = phasematch
    driver.load_coeff(5, np.arange(30, dtype=np.int16),
                      d2_coeffs=np.arange(15, dtype=np.int16), raw=True,
                      defer_commit=True)
    (th2_dest, th2), (d2_dest, d2) = fifo.frames
    assert th2_dest == 1 and d2_dest == 3    # lane = 5 % 2; D2 = 2 + lane
    assert th2.size == 31 and d2.size == 16
    assert th2[0] == 2 and d2[0] == 2        # set = 5 // 2
    np.testing.assert_array_equal(th2[1:], np.arange(30)[::-1])
    np.testing.assert_array_equal(d2[1:], np.arange(15)[::-1])


@pytest.mark.parametrize('bad', (2048, -2049, 32767, -32768))
def test_configure_refuses_out_of_range_words_before_sending(phasematch, bad):
    driver, fifo = phasematch
    th2 = np.zeros((2048, 30), np.int16)
    d2 = np.zeros((2048, 15), np.int16)
    th2[1500, 7] = bad
    with pytest.raises(ValueError, match=r'TH2.*\[1500, 7\].*-2048, 2047'):
        driver.configure(coefficients=th2, d2_coefficients=d2)
    assert fifo.frames == []
    th2[1500, 7] = 0
    d2[2047, 14] = bad
    with pytest.raises(ValueError, match=r'D2.*\[2047, 14\].*-2048, 2047'):
        driver.configure(coefficients=th2, d2_coefficients=d2)
    assert fifo.frames == []


def test_range_limits_are_accepted(phasematch):
    driver, fifo = phasematch
    th2 = np.full(30, FIR_COEFF_MAX, np.int16)
    d2 = np.full(15, FIR_COEFF_MIN, np.int16)
    driver.load_coeff(0, th2, d2_coeffs=d2, raw=True, defer_commit=True)
    banks = _reloads(fifo)
    assert (banks[0][0] == 2047).all() and (banks[2][0] == -2048).all()


def test_load_coeff_sends_nothing_when_one_quadrature_is_bad(phasematch):
    driver, fifo = phasematch
    good = np.zeros(30, np.int16)
    bad = np.zeros(15, np.int16)
    bad[3] = 4000
    for vet in (True, False):                # the packet builder checks too
        with pytest.raises(ValueError, match='coefficient range'):
            driver.load_coeff(10, good, d2_coeffs=bad, raw=True, vet=vet)
        assert fifo.frames == []


def test_fractional_taps_are_quantized_to_q11(phasematch):
    driver, fifo = phasematch
    taps = np.zeros(30)
    taps[:4] = (1.0, -1.0, 0.5, -0.25)
    driver.load_coeff(0, taps, defer_commit=True)        # raw=False
    words = _reloads(fifo)[0][0]
    assert list(words[:4]) == [2047, -2048, 1024, -512]
    with pytest.raises(ValueError):
        driver.load_coeff(0, taps * 1.5)


# --- the pure helpers --------------------------------------------------------

def test_unity_tap_is_the_largest_q11_coefficient():
    assert (FIR_COEFF_MIN, FIR_COEFF_MAX, UNITY_TAP) == (-2048, 2047, 2047)
    bank = unity_coefficient_sets(3, 3, n_taps=15)
    assert bank.dtype == np.int16 and bank.shape == (2048, 15)
    assert (bank[:3, 0] == 2047).all() and not bank[3:].any()
    assert not bank[:, 1:].any()
    check_fir_coefficients(bank)


def test_old_unity_value_is_refused():
    # -32768 has zero low 12 bits: the cores would have loaded all zeros.
    with pytest.raises(ValueError, match='-32768'):
        check_fir_coefficients(np.array([-32768], np.int16))


@pytest.mark.parametrize('bad', (2048, -2049, 65535, 1 << 40))
def test_reload_packet_refuses_out_of_range_words(bad):
    taps = np.zeros(15, np.int64)
    taps[4] = bad
    with pytest.raises(ValueError, match=r'TDEST 2 channel 6 taps\[4\]'):
        fir_reload_packet(6, taps, 3, expected_taps=15, tdest=2)


def test_coefficient_words_must_be_integers():
    with pytest.raises(ValueError, match='integer coefficient words'):
        check_fir_coefficients(np.zeros(30))
    with pytest.raises(ValueError, match='coefficient range'):
        check_fir_coefficients(np.array([0xF800], np.uint16))  # not 2's compl.
    out = check_fir_coefficients(np.array([-2048, 0, 2047], np.int16))
    assert out.dtype == np.int64


def test_quantize_fir_coefficients():
    q = quantize_fir_coefficients([1.0, -1.0, 0.0, 0.5, 2047 / 2048, 1 / 4096])
    assert q.dtype == np.int16
    assert list(q) == [2047, -2048, 0, 1024, 2047, 1]
    with pytest.raises(ValueError):
        quantize_fir_coefficients([1.01])


def test_quantization_matches_fpbinary_q11():
    fpbinary = pytest.importorskip('fpbinary')
    rng = np.random.default_rng(11)
    values = np.concatenate([rng.uniform(-1, 1, 2000),
                             [1.0, -1.0, 0.0, 0.5 / 2048, -0.5 / 2048,
                              1.5 / 2048, -1.5 / 2048]])
    expected = [fpbinary.FpBinary(int_bits=1, frac_bits=11, signed=True,
                                  value=float(v)).bits_to_signed()
                for v in values]
    np.testing.assert_array_equal(quantize_fir_coefficients(values), expected)
