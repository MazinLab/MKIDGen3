"""PPSSync against fake registers and a fake clock.

gen3d starts the engine only as
``start_engine(PPSMode[...], skew=..., clk_period_ns=...)`` with FORCE_START.
The first tests pin that path.

Every other mode is refused: PPS synchronization is not commissioned on this
gateware (holdover does not work, a restart after a PPS-mode run can add a
spurious second; d2-15-review-evaluation-2026-12-08, section 2.3 item 10).
The second group checks the refusal at each entry point that selects a mode.

The last group keeps the three defects fixed in the PPS-mode code from
coming back. That code is unreachable while the modes are refused, so those
tests open the gate for themselves (the ``commissioned`` fixture); they say
nothing about the gateware, only that the driver logic is right for the day
the modes are commissioned.
"""
from types import SimpleNamespace

import pytest

from mkidgen3.drivers import ppssync
from mkidgen3.drivers.ppssync import (COMMISSIONED_MODES, NS_PER_SEC, PPSMode,
                                      PPSModeNotCommissioned, PPSSource,
                                      PPSSync, SanityMode)

REFUSED_MODES = (PPSMode.PPS_FREERUN, PPSMode.PPS_SYNC, PPSMode.SYSREF_SYNC,
                 PPSMode.SYSREF_FREERUN)


class Reg:
    """A pynq Register stand-in: reg[:] reads, reg[:] = v writes."""

    width = 32

    def __init__(self, value=0, on_write=None):
        self.value = value
        self.writes = []
        self._on_write = on_write

    def __getitem__(self, key):
        return self.value

    def __setitem__(self, key, value):
        self.value = int(value)
        self.writes.append(int(value))
        if self._on_write is not None:
            self._on_write(int(value))


class Clock:
    """time.time / time_ns / sleep on a clock only sleep() advances."""

    def __init__(self, now):
        self.now = now

    def time(self):
        return self.now

    def time_ns(self):
        return int(round(self.now * NS_PER_SEC))

    def sleep(self, seconds):
        self.now += max(float(seconds), 0.01)


@pytest.fixture
def rig(monkeypatch):
    clock = Clock(1_700_000_000.30)
    monkeypatch.setattr(ppssync, 'time', clock)
    status = Reg()
    armed_at = []

    def mode_written(value):
        mode = value & 0xf
        if mode:
            armed_at.append(clock.now)
            status.value |= 1            # the engine reports started
        else:
            status.value &= ~1

    regs = SimpleNamespace(
        counter_status_reg=status,
        mode_reg=Reg(on_write=mode_written),
        counter_config_reg=Reg(), lockout_reg=Reg(), rollover_thresh_reg=Reg(),
        load_secs_reg=Reg(), load_ns_reg=Reg(), load_subns_reg=Reg(),
        delay_ns_reg=Reg(),
        capture_subns_reg=Reg(), capture_ns_reg=Reg(), capture_secs_reg=Reg(),
        current_subns_reg=Reg(), current_ns_reg=Reg(), current_secs_reg=Reg())
    pps = object.__new__(PPSSync)       # no pynq, no overlay
    pps.register_map = regs
    import threading
    pps.capture_event = threading.Event()
    pps.started_event = threading.Event()
    return SimpleNamespace(pps=pps, regs=regs, clock=clock, armed_at=armed_at)


def _mode_fields(word):
    return dict(mode=PPSMode(word & 0xf), sanity=SanityMode((word >> 16) & 0x7),
                source=PPSSource((word >> 24) & 0x7))


# --- the path gen3d uses ----------------------------------------------------

def test_force_start_programs_the_engine_and_starts_at_once(rig, monkeypatch):
    def no_sampling(*args, **kwargs):
        raise AssertionError('FORCE_START must not sample the PPS skew')
    monkeypatch.setattr(PPSSync, 'sample_skew', no_sampling)
    t0 = rig.clock.now

    rig.pps.start_engine(PPSMode['FORCE_START'], skew=250,
                         clk_period_ns=1.953125)

    assert rig.clock.now == t0                       # no wait of any kind
    assert rig.armed_at == [t0]
    assert _mode_fields(rig.regs.mode_reg.value) == dict(
        mode=PPSMode.FORCE_START, sanity=SanityMode(0), source=PPSSource.PPS0)
    assert rig.regs.mode_reg.writes[0] & 0xf == 0     # stopped first
    assert rig.regs.delay_ns_reg.value == NS_PER_SEC - 250
    # 1.953125 ns = 1 ns + 244/256 ns: subns[7:0], ns[13:8]
    assert rig.regs.counter_config_reg.value == (1 << 8) | 244
    # the counters are loaded with the system time at the call
    assert rig.regs.load_secs_reg.value == 1_700_000_000
    assert rig.regs.load_ns_reg.value == pytest.approx(300_000_000, abs=1000)
    assert rig.regs.load_subns_reg.value == 0
    assert rig.pps.started_event.is_set()


def test_force_start_without_a_skew_uses_zero_delay(rig):
    rig.pps.start_engine(PPSMode.FORCE_START, clk_period_ns=1.953125)
    assert rig.regs.delay_ns_reg.value == 0
    assert _mode_fields(rig.regs.mode_reg.value)['mode'] is PPSMode.FORCE_START


def test_force_start_times_out_if_the_engine_never_starts(rig):
    rig.regs.mode_reg._on_write = None               # status never rises
    with pytest.raises(TimeoutError):
        rig.pps.start_engine(PPSMode.FORCE_START, skew=0, timeout=0.5,
                             poll=0.1)


# --- the clock period has to fit its register field ------------------------

@pytest.mark.parametrize('period', (64.0, 64, 100.5, 1e6, -0.5, -1,
                                    float('inf'), float('nan')))
def test_a_clock_period_that_does_not_fit_the_field_is_refused(rig, period):
    # ns_per_clk is counter_config_reg[13:8]. 64 was written as bit 14, above
    # the field, with nothing raised.
    with pytest.raises(ValueError, match='clk_period_ns'):
        rig.pps.start_engine(PPSMode.FORCE_START, skew=0, clk_period_ns=period)
    assert _all_writes(rig) == []            # refused before any register
    assert rig.armed_at == []


def test_the_largest_clock_period_that_fits_is_accepted(rig):
    rig.pps.start_engine(PPSMode.FORCE_START, skew=0, clk_period_ns=63.5)
    assert rig.regs.counter_config_reg.value == (63 << 8) | 128
    rig.pps.start_engine(PPSMode.FORCE_START, skew=0, clk_period_ns=0.5)
    assert rig.regs.counter_config_reg.value == 128


# --- every mode but FORCE_START is refused -----------------------------------

def _all_writes(rig):
    return [w for reg in vars(rig.regs).values() for w in reg.writes]


def test_the_enum_keeps_all_its_members():
    # gen3d indexes PPSMode by name; the refusal is in the driver, not here.
    assert [m.name for m in PPSMode] == ['STOPPED', 'FORCE_START',
                                         'PPS_FREERUN', 'PPS_SYNC',
                                         'SYSREF_SYNC', 'SYSREF_FREERUN']
    assert PPSMode['PPS_SYNC'] is PPSMode.PPS_SYNC
    assert COMMISSIONED_MODES == (PPSMode.STOPPED, PPSMode.FORCE_START)
    assert set(REFUSED_MODES) == set(PPSMode) - set(COMMISSIONED_MODES)


@pytest.mark.parametrize('mode', REFUSED_MODES)
def test_start_engine_refuses_the_uncommissioned_modes(rig, mode):
    with pytest.raises(PPSModeNotCommissioned,
                       match=rf'{mode.name} is not commissioned.*FORCE_START'):
        rig.pps.start_engine(mode, skew=0, clk_period_ns=1.953125)
    assert _all_writes(rig) == []            # refused before any register
    assert rig.armed_at == []
    assert not rig.pps.started_event.is_set()


def test_the_refusal_is_a_not_implemented_error():
    assert issubclass(PPSModeNotCommissioned, NotImplementedError)


def test_start_engine_default_mode_is_refused(rig):
    # The default is PPS_SYNC. It is left that way on purpose: an explicit
    # error is better than silently free-running when a lock was expected.
    with pytest.raises(PPSModeNotCommissioned, match='PPS_SYNC'):
        rig.pps.start_engine()
    assert _all_writes(rig) == []


@pytest.mark.parametrize('mode', REFUSED_MODES)
def test_a_refused_start_leaves_a_running_engine_running(rig, mode):
    rig.pps.start_engine(PPSMode.FORCE_START, skew=0)
    before = {name: (reg.value, len(reg.writes))
              for name, reg in vars(rig.regs).items()}
    with pytest.raises(PPSModeNotCommissioned):
        rig.pps.start_engine(mode, skew=0)
    assert before == {name: (reg.value, len(reg.writes))
                      for name, reg in vars(rig.regs).items()}
    assert _mode_fields(rig.regs.mode_reg.value)['mode'] is PPSMode.FORCE_START
    assert rig.pps.started and rig.pps.started_event.is_set()


def test_sample_skew_is_refused(rig):
    with pytest.raises(PPSModeNotCommissioned, match='PPS_SYNC'):
        rig.pps.sample_skew(timeout=1, poll=0.01)
    assert _all_writes(rig) == []


@pytest.mark.parametrize('mode', REFUSED_MODES)
def test_assigning_an_uncommissioned_mode_is_refused(rig, mode):
    with pytest.raises(PPSModeNotCommissioned, match=mode.name):
        rig.pps.mode = mode
    assert _all_writes(rig) == []


def test_mode_attribute_still_takes_the_commissioned_modes(rig):
    rig.pps.mode = PPSMode.FORCE_START
    assert rig.pps.mode is PPSMode.FORCE_START
    assert rig.regs.mode_reg.value & 0xf == 1
    rig.pps.mode = PPSMode.STOPPED
    assert rig.pps.mode is PPSMode.STOPPED
    assert rig.regs.mode_reg.value & 0xf == 0


def test_stopping_is_always_allowed(rig):
    rig.pps.start_engine(PPSMode.FORCE_START, skew=0)
    rig.pps.start_engine(PPSMode.STOPPED)
    assert _mode_fields(rig.regs.mode_reg.value)['mode'] is PPSMode.STOPPED
    assert not rig.pps.started_event.is_set()
    rig.pps.start_engine(PPSMode.FORCE_START, skew=0)
    rig.pps.stop_engine()
    assert rig.regs.mode_reg.value & 0xf == 0


@pytest.mark.parametrize('not_a_mode', (3, 'PPS_SYNC', None))
def test_a_mode_must_be_a_ppsmode(rig, not_a_mode):
    with pytest.raises(TypeError):
        rig.pps.start_engine(not_a_mode)
    assert _all_writes(rig) == []


# --- the PPS-mode code, with the gate opened ---------------------------------
# Unreachable in use while the modes are refused. These keep the three fixed
# defects fixed for when the modes are commissioned.

@pytest.fixture
def commissioned(monkeypatch):
    monkeypatch.setattr(ppssync, 'COMMISSIONED_MODES', tuple(PPSMode))


# --- defect 1: start_after in seconds was compared with time_ns() ------------

def test_pps_sync_waits_until_200ms_before_the_chosen_second(rig, commissioned):
    rig.pps.start_engine(PPSMode.PPS_SYNC, skew=0, poll=0.01)
    # now = ...000.30, so the next whole second is ...001 and the engine must
    # not be armed before ...000.80. The old comparison armed it at once.
    assert rig.regs.load_secs_reg.value == 1_700_000_001
    assert rig.regs.load_ns_reg.value == 0
    assert len(rig.armed_at) == 1
    assert rig.armed_at[0] == pytest.approx(1_700_000_000.80, abs=0.011)
    assert rig.armed_at[0] >= 1_700_000_000.80 - 1e-6


def test_pps_sync_late_in_the_second_skips_to_the_one_after(rig, commissioned):
    rig.clock.now = 1_700_000_000.80                 # +1 s lands at .80 > .75
    rig.pps.start_engine(PPSMode.PPS_SYNC, skew=0, poll=0.01)
    assert rig.regs.load_secs_reg.value == 1_700_000_002
    assert rig.armed_at[0] >= 1_700_000_001.80 - 1e-6


# --- defect 2: sample_skew passed timeout and poll as start_second and skew --

def test_sample_skew_passes_timeout_and_poll_by_name(rig, monkeypatch,
                                                     commissioned):
    calls = []

    def record(self, mode=None, *args, **kwargs):
        calls.append((mode, args, kwargs))

    monkeypatch.setattr(PPSSync, 'start_engine', record)
    monkeypatch.setattr(PPSSync, 'stop_engine', lambda self: None)
    rig.regs.mode_reg.value = 0
    rig.regs.delay_ns_reg.value = 0
    rig.pps.mode = PPSMode.STOPPED
    rig.pps.delay_ns = 0

    rig.pps.sample_skew(timeout=3, poll=0.05, pps_source=PPSSource.PPS1)

    assert calls == [(PPSMode.PPS_SYNC, (), dict(
        skew=0, pps_source=PPSSource.PPS1, timeout=3, poll=0.05))]


def test_pps_sync_samples_the_skew_once_and_keeps_the_source(rig, commissioned):
    # skew=None in a PPS mode samples the skew through a nested start, which
    # must not recurse and must not leave the default source selected.
    rig.pps.start_engine(PPSMode.PPS_SYNC, pps_source=PPSSource.PPS1,
                         timeout=5, poll=0.01)
    assert len(rig.armed_at) == 2                    # the sample, then the run
    fields = _mode_fields(rig.regs.mode_reg.value)
    assert fields['mode'] is PPSMode.PPS_SYNC
    assert fields['source'] is PPSSource.PPS1
    sampled = int(round(rig.armed_at[0] * NS_PER_SEC)) % NS_PER_SEC
    assert rig.regs.delay_ns_reg.value == (NS_PER_SEC - sampled) % NS_PER_SEC


# --- defect 3: current_time_ns compared the wrong variable -------------------

def test_current_time_rereads_across_a_seconds_rollover(rig):
    secs = iter([5, 6, 6, 6, 6, 6])
    ns = iter([10, 12])

    class Sequence(Reg):
        def __init__(self, values):
            super().__init__()
            self._values = values

        def __getitem__(self, key):
            return next(self._values)

    rig.regs.current_secs_reg = Sequence(secs)
    rig.regs.current_ns_reg = Sequence(ns)
    # First pass reads secs=5, ns=10 (already rolled), secs=6: inconsistent,
    # so it must read again. The old test compared the second read with a
    # third one, found them equal, and returned 5 s + 10 ns: a second early.
    assert rig.pps.current_time_ns == 6 * NS_PER_SEC + 12


def test_current_time_single_pass_when_the_second_is_stable(rig):
    rig.regs.current_secs_reg.value = 7
    rig.regs.current_ns_reg.value = 123
    assert rig.pps.current_time_ns == 7 * NS_PER_SEC + 123
