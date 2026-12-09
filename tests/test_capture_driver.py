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


# --- sweep after a route change: the DMA must be on a packet boundary ---------
# Leaving a running stream cuts it mid packet. An armed DMA then discards
# everything up to the next TLAST, which on the silent sweep route is the end
# of the result burst itself (board B, 2026-12-09: progress 0, then a timeout).

NOT_SYNCD = 1 << 26


def _dump_reframes(fakes):
    """Make the fake accumulator's dump end in a TLAST the DMA sees."""
    start_point = fakes.acc.start_point

    def start_and_frame(n_frames, discard_frames=1):
        start_point(n_frames, discard_frames)
        fakes.axis2mm.reg0 &= ~NOT_SYNCD
    fakes.acc.start_point = start_and_frame


def test_sweep_reframes_an_unframed_dma_before_arming(rig):
    capture, fakes = rig
    _dump_reframes(fakes)
    fakes.axis2mm.reg0 = NOT_SYNCD
    sums = capture.capture_sweep_sums(256, 1, double_tap=False)
    assert sums.shape == (2048, 4)
    # one throwaway dump first, then the point itself, and one armed transfer
    assert fakes.acc.calls == [(2, 1), (256, 1)]
    assert len(fakes.axis2mm.starts) == 1
    assert fakes.switch.routes == [4]


def test_sweep_spends_no_dump_when_the_dma_is_framed(rig):
    capture, fakes = rig
    _dump_reframes(fakes)
    capture.capture_sweep_sums(256, 1, double_tap=False)
    capture.capture_sweep_sums(256, 1, double_tap=False)
    assert fakes.acc.calls == [(256, 1), (256, 1)]


def test_sweep_refuses_to_arm_a_dma_it_cannot_reframe(rig):
    capture, fakes = rig
    fakes.axis2mm.reg0 = NOT_SYNCD            # and the dump never arrives
    with pytest.raises(IOError, match='not on a packet boundary'):
        capture._select_source('iqsweep')
        capture._frame_sweep_stream(fakes.acc, timeout=0.01)
    assert fakes.axis2mm.starts == []


def test_probe_sweep_burst_reframes_too(rig):
    capture, fakes = rig
    _dump_reframes(fakes)
    fakes.axis2mm.reg0 = NOT_SYNCD
    capture.probe_sweep_burst(n_frames=16, discard_frames=1, extra_channels=4)
    assert fakes.acc.calls == [(2, 1), (16, 1)]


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


def test_decode_phase_pairs_input_forms():
    from mkidgen3.recordfmt import decode_phase_pairs
    raw = tap_stream(4, (1, 6))
    expected = decode_phase_pairs(raw, 2)                # bytes
    as_i2 = np.frombuffer(raw, np.int16).reshape(8, 8, 4).copy()
    for form in (bytearray(raw), np.frombuffer(raw, np.uint8), as_i2,
                 np.frombuffer(raw, np.uint64),
                 np.asfortranarray(as_i2)):              # not C contiguous
        th2, d2 = decode_phase_pairs(form, 2)
        np.testing.assert_array_equal(th2, expected[0])
        np.testing.assert_array_equal(d2, expected[1])
    # the planes are copies: the capture buffer can be freed afterwards
    th2, _ = decode_phase_pairs(as_i2, 2)
    as_i2[:] = 0
    np.testing.assert_array_equal(th2, expected[0])
    np.testing.assert_array_equal(expected[0], _expected(4, (1, 6))[0])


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


def test_capture_phase_pairs_decoded_refuses_what_will_not_fit_in_ps_ram(rig):
    capture, fakes = rig
    with pytest.raises(RuntimeError, match='RAM'):
        capture.capture_phase_pairs(2 ** 19, groups='all', decode=True)  # 4 GiB
    assert fakes.axis2mm.starts == []


def test_capture_phase_pairs_decode_needs_a_waited_capture(rig):
    capture, fakes = rig
    with pytest.raises(ValueError, match='waited'):
        capture.capture_phase_pairs(4, groups=[0, 1], wait=False, decode=True)
    assert fakes.axis2mm.starts == []


# --- construction, routing and the PL DDR4 window ----------------------------

def test_taps_and_switch_inputs(rig):
    capture, fakes = rig
    assert capture.SOURCE_MAP == dict(adc=0, rawiq=1, ddciq=2, filtphase=3,
                                      iqsweep=4)
    assert capture.switch is fakes.switch
    assert capture.filter_iq['rawiq'] is capture.filter_iq[0] is fakes.filter_iq_0
    assert capture.filter_iq['ddciq'] is capture.filter_iq[1] is fakes.filter_iq_1
    assert capture.filter_phase['filtphase'] is fakes.filter_phase_0
    assert capture.axis2mm is fakes.axis2mm
    assert not hasattr(capture, 'noddr')


@pytest.mark.parametrize(('tap', 'route', 'unit'),
                         (('rawiq', 1, 32), ('ddciq', 2, 32)))
def test_capture_iq_routes_and_sizes(rig, tap, route, unit):
    capture, fakes = rig
    buffer = capture.capture_iq(10, groups=[0, 1, 2, 3], tap_location=tap)
    assert buffer.shape == (10, 32, 2) and buffer.dtype == np.int16
    assert fakes.switch.routes == [route]
    assert fakes.axis2mm.starts == [(0x5_0000_0000, 10 * 4 * unit)]
    assert buffer.freed == 0


def test_capture_iq_all_groups(rig):
    capture, fakes = rig
    buffer = capture.capture_iq(4, groups='all', tap_location='ddciq')
    assert buffer.shape == (4, 2048, 2)
    assert fakes.axis2mm.starts[-1][1] == 4 * 256 * 32


def test_capture_adc(rig):
    capture, fakes = rig
    buffer = capture.capture_adc(1015, complex=False)
    assert buffer.shape == (1008, 2)             # clipped to a multiple of 8
    assert fakes.switch.routes == [0]
    assert fakes.axis2mm.starts == [(0x5_0000_0000, 4032)]
    fakes.axis2mm.reg0 = 0
    samples = capture.capture_adc(64, complex=True)
    assert samples.dtype == np.complex64 and samples.shape == (64,)


def test_unknown_taps_raise_capture_not_supported(rig, board):
    capture, fakes = rig
    not_supported = board.module('mkidgen3.drivers.capture').CaptureNotSupported
    with pytest.raises(not_supported, match='ddciq'):
        capture.capture_iq(8, tap_location='debugiq')
    with pytest.raises(not_supported, match='filtphase'):
        capture.capture_phase_pairs(8, tap_location='debugphase')
    assert fakes.axis2mm.starts == []


def test_generic_capture_dispatches_each_tap(rig):
    capture, fakes = rig
    assert capture.capture(64, 'adc').shape == (64, 2)
    fakes.axis2mm.reg0 = 0
    assert capture.capture(4, 'ddciq', groups=[0, 1]).shape == (4, 16, 2)
    fakes.axis2mm.reg0 = 0
    # a phase tap is the raw paired TH2/D2 buffer
    assert capture.capture(4, 'filtphase', groups=[0, 1]).shape == (4, 8, 4)
    with pytest.raises(ValueError, match='not a valid capture location'):
        capture.capture(4, 'photons')
    assert fakes.switch.routes == [0, 2, 3]


def test_route_is_committed_only_when_it_changes(rig):
    capture, fakes = rig
    for _ in range(3):
        fakes.axis2mm.reg0 = 0
        capture.capture_iq(2, groups=[0, 1], tap_location='ddciq')
    assert fakes.switch.routes == [2]


def test_a_buffer_outside_the_pl_ddr_window_is_never_armed(rig):
    capture, fakes = rig
    with pytest.raises(RuntimeError, match='outside the PL DDR4 window'):
        capture._check_arm(0x4000_0000, 4096, 4096)
    with pytest.raises(RuntimeError, match='outside the PL DDR4 window'):
        capture._check_arm(0x5_FFFF_F000, 8192, 8192)   # runs off the end
    with pytest.raises(RuntimeError, match='not a whole number'):
        capture._check_arm(0x5_0000_0000, 100, 4096)
    capture._check_arm(0x5_0000_0000, 4096, 4096)


def test_allocation_falls_back_to_the_window_pool(board, monkeypatch):
    # zocl handing back a PS CMA address for a PL DDR request: the driver
    # must carve the buffer from the window itself rather than arm it.
    module = board.module('mkidgen3.drivers.capture')
    pooled = []

    class Pool:
        def __init__(self, base, size):
            self.base, self.size = base, size

        def allocate(self, shape, dtype):
            buf = np.zeros(shape, dtype).view(board.pynq.buffer.PynqBuffer)
            buf.device_address = self.base
            pooled.append(buf)
            return buf

    monkeypatch.setattr(module, '_PLDDRPool', Pool)
    from types import SimpleNamespace
    ps_cma = SimpleNamespace(base_address=0x7000_0000, size=1 << 32)
    capture, fakes = make_capture(board, monkeypatch, ddr4_0=ps_cma)
    monkeypatch.setattr(capture, '_pl_window', lambda: (0x5_0000_0000, 1 << 32))
    buffer = capture._allocate((16, 2), 'i2')
    assert buffer is pooled[0] and buffer.device_address == 0x5_0000_0000
    assert board.pynq.allocations[-1].freed == 1       # the PS CMA one
    assert capture._pl_ddr_pool.base == 0x5_0000_0000
    capture._allocate((16, 2), 'i2')
    assert len(pooled) == 2


def test_pl_ddr_pool_spans(board):
    module = board.module('mkidgen3.drivers.capture')
    pool = module._PLDDRPool(0x5_0000_0000, 3 * 4096)
    pool._bytes = lambda: np.zeros(3 * 4096, np.uint8)
    a = pool.allocate((4096,), 'u1')
    b = pool.allocate((100,), 'u1')
    assert (a.device_address, b.device_address) == (0x5_0000_0000,
                                                    0x5_0000_1000)
    a.freebuffer()
    c = pool.allocate((10,), 'u1')
    assert c.device_address == 0x5_0000_0000           # first fit reuses it
    d = pool.allocate((4096,), 'u1')               # held: a dropped span frees
    assert d.device_address == 0x5_0000_2000
    with pytest.raises(RuntimeError, match='exhausted'):
        pool.allocate((1,), 'u1')
    del b, c, d
    assert pool._spans == {}


# --- upsizer drop counter (builds with the RTL capture upsizer) --------------

class _Upsizer:
    """Stand-in for CaptureUpsizer: a count and a log of clears."""

    def __init__(self, events, dropped_after_arm=0):
        self.events = events
        self.dropped_after_arm = dropped_after_arm
        self._dropped = 12345           # left over from before the arm

    @property
    def dropped(self):
        return self._dropped

    def clear_dropped(self):
        self.events.append('clear')
        self._dropped = self.dropped_after_arm


def _capture_with_upsizer(board, monkeypatch, dropped_after_arm):
    from types import SimpleNamespace
    from capturefakes import RecordingSwitch
    events = []
    upsizer = _Upsizer(events, dropped_after_arm)
    capture, fakes = make_capture(
        board, monkeypatch,
        switchboard=SimpleNamespace(axis_switch_0=RecordingSwitch(), capture_upsizer_0=upsizer))
    start = fakes.axis2mm.start

    def recording_start(*args, **kwargs):
        events.append('start')
        return start(*args, **kwargs)

    fakes.axis2mm.start = recording_start
    return capture, events


def test_no_upsizer_register_means_no_drop_report(rig):
    capture, fakes = rig
    assert capture.upsizer is None and capture.dropped is None
    capture.clear_dropped()                      # nothing to clear, no error
    capture.capture_iq(256, tap_location='ddciq')


def test_every_arm_clears_the_drop_counter_before_the_dma_starts(board, monkeypatch):
    capture, events = _capture_with_upsizer(board, monkeypatch, dropped_after_arm=0)
    capture.capture_iq(256, tap_location='ddciq')
    assert events == ['clear', 'start']
    assert capture.dropped == 0


@pytest.mark.parametrize('method, kwargs, tap', [
    ('capture_iq', {'n': 256, 'tap_location': 'ddciq'}, 'ddciq'),
    ('capture_iq', {'n': 256, 'tap_location': 'rawiq'}, 'rawiq'),
    ('capture_adc', {'n': 4096}, 'adc'),
    ('capture_phase_pairs', {'n': 256}, 'filtphase'),
    ('capture_sweep_sums', {'n_frames': 4}, 'iqsweep'),
])
def test_a_capture_that_dropped_beats_raises_overrun(board, monkeypatch, method, kwargs, tap):
    module = board.module('mkidgen3.drivers.capture')
    capture, events = _capture_with_upsizer(board, monkeypatch, dropped_after_arm=7)
    with pytest.raises(module.CaptureOverrun) as raised:
        getattr(capture, method)(**kwargs)
    assert raised.value.dropped == 7 and raised.value.tap == tap
    assert isinstance(raised.value, OSError)
    assert events[:2] == ['clear', 'start']


def test_capture_upsizer_register_access(board):
    module = board.module('mkidgen3.drivers.capture')
    assert module.CaptureUpsizer.bindto == ['xilinx.com:module_ref:cap_upsizer:1.0']
    assert module.CaptureUpsizer.ADDR_DROPPED == 0


# --- upsizer bench hook: discard beats on purpose ----------------------------
# The only way to see the drop counter move on a board.

def test_force_drop_writes_the_count_and_reads_what_is_left(board):
    module = board.module('mkidgen3.drivers.capture')
    upsizer = module.CaptureUpsizer(None)
    upsizer.force_drop(37)
    assert upsizer.mmio.words[upsizer.ADDR_TEST_DROP] == 37
    assert upsizer.test_drop_pending == 37
    upsizer.force_drop(0)                        # cancels
    assert upsizer.test_drop_pending == 0
    assert upsizer.ADDR_DROPPED not in upsizer.mmio.words   # the count is untouched


@pytest.mark.parametrize('bad', (-1, 65536))
def test_force_drop_refuses_what_the_register_cannot_hold(board, bad):
    module = board.module('mkidgen3.drivers.capture')
    upsizer = module.CaptureUpsizer(None)
    with pytest.raises(ValueError, match='n must be in'):
        upsizer.force_drop(bad)
    assert upsizer.mmio.words == {}


# --- ADC capture size and the decode buffer ----------------------------------

@pytest.mark.parametrize('asked, got', [(1, 16), (17, 16), (24, 16), (40, 32), (4096, 4096)])
def test_capture_adc_rounds_to_whole_dma_beats(rig, asked, got):
    capture, fakes = rig
    assert capture.capture_adc(asked).shape == (got, 2)
    assert fakes.axis2mm.starts[-1][1] == got * 4
    assert fakes.axis2mm.starts[-1][1] % 64 == 0


def test_a_decode_that_raises_still_releases_the_capture_buffer(rig, board, monkeypatch):
    capture, fakes = rig
    module = board.module('mkidgen3.drivers.capture')
    released = []
    release = capture._release

    def recording_release(buffer, writing, what, **kwargs):
        released.append(what)
        return release(buffer, writing, what, **kwargs)

    def broken_decode(buffer, n_groups):
        raise ValueError('not a whole frame')

    monkeypatch.setattr(capture, '_release', recording_release)
    monkeypatch.setattr(module, 'decode_phase_pairs', broken_decode)
    with pytest.raises(ValueError, match='not a whole frame'):
        capture.capture_phase_pairs(4, groups=[0, 1], decode=True)
    assert released == ['paired phase capture']
