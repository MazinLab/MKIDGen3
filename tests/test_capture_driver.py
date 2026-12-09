"""CaptureHierarchy run against register models (see capturefakes)."""
import numpy as np
import pytest

from capturefakes import make_capture
from mkidgen3.drivers.sweepacc import (IQSweepAccumulator, MIN_DISCARD_FRAMES,
                                       clamp_discard_frames)


@pytest.fixture
def rig(board, monkeypatch):
    return make_capture(board, monkeypatch)


# --- sweep accumulator: discard_frames >= 1 ---------------------------------
# With discard_frames = 0, iq_sweep_acc 0.2 drops the first frame of channels
# 16 to 31 and adds their sums onto the previous point's (xsim, 2026-12-08).

def test_clamp_discard_frames():
    assert MIN_DISCARD_FRAMES == 1
    assert clamp_discard_frames(0) == 1
    assert clamp_discard_frames(1) == 1
    assert clamp_discard_frames(1024) == 1024
    with pytest.raises(ValueError):
        clamp_discard_frames(-1)


def _accumulator():
    acc = object.__new__(IQSweepAccumulator)
    acc.writes = []
    acc.write = lambda offset, value: acc.writes.append((offset, value))
    return acc


@pytest.mark.parametrize(('asked', 'programmed'), ((0, 1), (1, 1), (64, 64)))
def test_start_point_never_programs_zero_discard(asked, programmed):
    acc = _accumulator()
    acc.start_point(4096, asked)
    assert acc.writes == [(IQSweepAccumulator.ADDR_N_FRAMES, 4096),
                          (IQSweepAccumulator.ADDR_DISCARD_FRAMES, programmed),
                          (IQSweepAccumulator.ADDR_CTRL, IQSweepAccumulator.AP_START)]


def test_start_point_default_discard_is_one():
    acc = _accumulator()
    acc.start_point(16)
    assert (IQSweepAccumulator.ADDR_DISCARD_FRAMES, 1) in acc.writes


@pytest.mark.parametrize('double_tap', (True, False))
@pytest.mark.parametrize('asked', (0, 1, 1024))
def test_capture_sweep_sums_clamps_every_accumulator_start(rig, double_tap, asked):
    capture, fakes = rig
    sums = capture.capture_sweep_sums(256, asked, double_tap=double_tap)
    assert sums.shape == (2048, 4) and sums.dtype == np.int64
    assert fakes.acc.calls, 'the accumulator was never started'
    assert all(discard >= 1 for _, discard in fakes.acc.calls)
    # the measurement itself: the requested frames, the clamped discard
    assert fakes.acc.calls[-1] == (256, max(1, asked))
    # double_tap primes the trap with one extra start before arming
    assert len(fakes.acc.calls) == (2 if double_tap else 1)
    assert fakes.switch.routes == [4]            # iqsweep
    assert fakes.axis2mm.starts[-1][1] == 2048 * 32


def test_capture_sweep_sums_default_discard_is_one(rig):
    capture, fakes = rig
    capture.capture_sweep_sums(8, double_tap=False)
    assert fakes.acc.calls == [(8, 1)]


def test_capture_sweep_sums_keeps_rows_and_double_tap(rig):
    capture, fakes = rig
    sums = capture.capture_sweep_sums(8, 0, None, 1920, False)   # positional
    assert sums.shape == (1920, 4)
    assert fakes.axis2mm.starts[-1][1] == 1920 * 32


def test_timeout_diagnostics_also_clamp(rig):
    capture, fakes = rig
    buffer = capture._allocate((2048, 4), 'i8')
    capture._sweep_timeout_ladder(fakes.acc, buffer)
    assert fakes.acc.calls == [(2, 1)]


def test_probe_sweep_burst_clamps(rig):
    capture, fakes = rig
    capture.probe_sweep_burst(n_frames=16, discard_frames=0, extra_channels=4)
    assert fakes.acc.calls == [(16, 1)]


# --- FilterPhase keep mask ----------------------------------------------------

def _phase_keep_words(filter_phase):
    words = filter_phase.mmio.words
    mask = 0
    for i in range(4):
        mask |= words.get(filter_phase.ADDR_KEEP + 4 * i, 0) << (32 * i)
    return mask, words[filter_phase.ADDR_LASTGRP]


def test_phase_keep_all(rig):
    _, fakes = rig
    fakes.filter_phase_0.keep = 'all'
    assert _phase_keep_words(fakes.filter_phase_0) == ((1 << 128) - 1, 127)
    assert fakes.filter_phase_0.keep == list(range(128))


def test_phase_keep_accepts_a_list_and_pads_with_the_lowest_free_group(rig):
    _, fakes = rig
    fakes.filter_phase_0.keep = [5]              # a list used to raise
    assert fakes.filter_phase_0.keep == [0, 5]
    assert _phase_keep_words(fakes.filter_phase_0) == ((1 << 5) | 1, 5)
    fakes.filter_phase_0.keep = (0, 1, 2)
    assert fakes.filter_phase_0.keep == [0, 1, 2, 3]


def test_phase_keep_pad_stays_inside_the_128_groups(rig):
    _, fakes = rig
    fakes.filter_phase_0.keep = set(range(127))  # odd; only 127 is free
    assert fakes.filter_phase_0.keep == list(range(128))
    assert _phase_keep_words(fakes.filter_phase_0)[1] == 127
    fakes.filter_phase_0.keep = set(range(1, 128))
    assert fakes.filter_phase_0.keep == list(range(128))


def test_phase_keep_even_sets_are_not_padded(rig):
    _, fakes = rig
    fakes.filter_phase_0.keep = {3, 127}
    assert fakes.filter_phase_0.keep == [3, 127]
    assert _phase_keep_words(fakes.filter_phase_0) == ((1 << 127) | (1 << 3), 127)


@pytest.mark.parametrize('bad', ([128], [-1], [0, 512], []))
def test_phase_keep_rejects_groups_that_do_not_exist(rig, bad):
    _, fakes = rig
    with pytest.raises(ValueError, match='0-127'):
        fakes.filter_phase_0.keep = bad
    assert fakes.filter_phase_0.mmio.writes() == []


# --- paired TH2/D2 phase tap (filter_phase 0.6) -------------------------------
# Format from blocks/iq-capture/src/filter.cpp and the TH2D2AXIS tap in
# bd/gen3_top.tcl: beat b carries [TH2(2b), TH2(2b+1), D2(2b), D2(2b+1)];
# four beats make a 256-bit word; a kept group (8 beats, 16 channels) leaves
# as two words, 64 bytes, per frame.

def _th2(frame, channel):
    return (frame * 37 + channel * 5) % 4001 - 2000


def _d2(frame, channel):
    return -((frame * 11 + channel * 3) % 3001) - 1


def tap_stream(n_frames, groups):
    """Bytes in the order filter_phase 0.6 emits them, built beat by beat."""
    out = bytearray()
    for frame in range(n_frames):
        for group in sorted(groups):
            for word in range(2):
                for lane in range(4):
                    beat = 8 * group + 4 * word + lane
                    for value in (_th2(frame, 2 * beat), _th2(frame, 2 * beat + 1),
                                  _d2(frame, 2 * beat), _d2(frame, 2 * beat + 1)):
                        out += int(value).to_bytes(2, 'little', signed=True)
    return bytes(out)


def _stream_into(fakes, groups):
    stream = np.frombuffer(tap_stream(64, groups), dtype=np.uint8)

    def fill(buffer, nbytes):
        buffer.view(np.uint8).reshape(-1)[:nbytes] = stream[:nbytes]
    fakes.axis2mm.fill = fill


def _expected(n_frames, groups):
    channels = [16 * g + c for g in sorted(groups) for c in range(16)]
    th2 = np.array([[_th2(f, ch) for ch in channels] for f in range(n_frames)])
    d2 = np.array([[_d2(f, ch) for ch in channels] for f in range(n_frames)])
    return th2, d2, channels


def test_decode_phase_pairs_is_two_words_per_group():
    from mkidgen3.recordfmt import (PHASE_PAIR_GROUP_BYTES, decode_phase_pairs,
                                    phase_pair_channels)
    assert PHASE_PAIR_GROUP_BYTES == 64
    groups = (2, 9, 127)
    raw = tap_stream(5, groups)
    assert len(raw) == 5 * 3 * 64
    th2, d2 = decode_phase_pairs(np.frombuffer(raw, np.int16), len(groups))
    e_th2, e_d2, channels = _expected(5, groups)
    assert th2.shape == d2.shape == (5, 48) and th2.dtype == np.int16
    np.testing.assert_array_equal(th2, e_th2)
    np.testing.assert_array_equal(d2, e_d2)
    np.testing.assert_array_equal(phase_pair_channels((127, 2, 9)), channels)
    # every one of a group's 16 channels is there, not the lower 8 only
    assert list(phase_pair_channels([2])) == list(range(32, 48))


def test_decode_phase_pairs_refuses_a_partial_frame():
    from mkidgen3.recordfmt import decode_phase_pairs
    raw = tap_stream(3, (0, 1))
    with pytest.raises(ValueError, match='whole number'):
        decode_phase_pairs(np.frombuffer(raw[:-64], np.int16), 2)
    with pytest.raises(ValueError):
        decode_phase_pairs(np.zeros(0, np.int16), 2)


@pytest.mark.parametrize('groups', ([0, 1], [3, 40, 41, 127], 'all'))
def test_capture_phase_pairs_decoded(rig, groups):
    capture, fakes = rig
    kept = range(128) if groups == 'all' else groups
    _stream_into(fakes, kept)
    n = 6
    th2, d2, channels = capture.capture_phase_pairs(n, groups=groups,
                                                    decode=True)
    e_th2, e_d2, e_channels = _expected(n, kept)
    assert fakes.switch.routes == [3]            # filtphase
    assert fakes.axis2mm.starts == [(0x5_0000_0000, n * 64 * len(kept))]
    np.testing.assert_array_equal(th2, e_th2)
    np.testing.assert_array_equal(d2, e_d2)
    np.testing.assert_array_equal(channels, e_channels)
    assert type(th2) is np.ndarray and th2.flags.owndata


def test_capture_phase_pairs_decoded_releases_the_buffer(rig, board):
    capture, fakes = rig
    _stream_into(fakes, [0, 1])
    capture.capture_phase_pairs(4, groups=[0, 1], decode=True)
    assert board.pynq.allocations[-1].freed == 1


def test_capture_phase_pairs_decoded_reports_the_padded_group(rig):
    capture, fakes = rig
    _stream_into(fakes, [0, 5])                  # [5] is padded with group 0
    th2, d2, channels = capture.capture_phase_pairs(2, groups=[5], decode=True)
    assert list(channels) == list(range(16)) + list(range(80, 96))
    np.testing.assert_array_equal(th2, _expected(2, [0, 5])[0])


def test_capture_phase_pairs_raw_default_is_unchanged(rig, board):
    # gen3d asks for twice the samples it wants and decodes the flat span.
    capture, fakes = rig
    groups = [3, 40, 41, 127]
    _stream_into(fakes, groups)
    n = 5
    buffer = capture.capture_phase_pairs(2 * n, groups=groups,
                                         tap_location='filtphase')
    assert buffer.shape == (2 * n, 4 * len(groups), 4)
    assert buffer.dtype == np.int16
    assert fakes.axis2mm.starts == [(0x5_0000_0000, 2 * n * 32 * len(groups))]
    assert buffer.freed == 0                     # the caller's to free
    assert buffer is board.pynq.allocations[-1]
    from mkidgen3.recordfmt import decode_phase_pairs
    th2, d2 = decode_phase_pairs(buffer, len(groups))
    e_th2, e_d2, _ = _expected(n, groups)
    np.testing.assert_array_equal(th2, e_th2)
    np.testing.assert_array_equal(d2, e_d2)


def test_capture_phase_pairs_raw_signature_defaults(rig):
    import inspect
    capture, _ = rig
    parameters = inspect.signature(capture.capture_phase_pairs).parameters
    assert list(parameters) == ['n', 'groups', 'duration', 'tap_location',
                                'wait', 'decode']
    assert parameters['decode'].default is False
    assert parameters['groups'].default == 'all'
    assert parameters['tap_location'].default == 'filtphase'


def test_capture_phase_pairs_decode_needs_a_waited_capture(rig):
    capture, fakes = rig
    with pytest.raises(ValueError, match='waited'):
        capture.capture_phase_pairs(4, groups=[0, 1], wait=False, decode=True)
    assert fakes.axis2mm.starts == []
