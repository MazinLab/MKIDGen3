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
