"""Off-board tests for the BxBFFT mode 12 gain controller.

A fake GPIO models the BxBFFT detector semantics from user guide v3.2:
detector i reads the pre-shift peak at scaling position i, so runtime
shift j only lowers readings at positions > j; readings are sticky
maxima until the detector reset bit is pulsed.

The one place the guide is WRONG is the readback bit order: hardware
packs location 0 in the high pair, not bits [1:0] (bench, 2026-07-24).
FakeGpio._pack reproduces the hardware, and read_overflow reverses it.
"""
import pytest

from mkidgen3.drivers.fftgain import FFTGainControl


def _reading(headroom_bits):
    """Peak reading for a given headroom in bits (guide table 5.5)."""
    return max(0, min(3, 4 - headroom_bits))


class FakeGpio:
    """Duck-typed AxiGPIO with the BxBFFT behind it.

    base[i] is detector i's headroom in bits when all runtime shifts are
    zero (the compile time static shift is upstream of every detector's
    dependence on runtime shifts, so it is folded into base).
    """

    def __init__(self, base):
        self.base = base
        self.ch1_state = 0x0FF  # hardware reset default: shifts 3,3,3,3
        self.resets = 0
        self._latched = self._current()
        gpio = self

        class Ch1:
            def write(self, val, mask):
                old = gpio.ch1_state
                gpio.ch1_state = (old & ~mask) | (val & mask)
                if gpio.ch1_state & 0x100 and not old & 0x100:
                    gpio.resets += 1
                    gpio._latched = gpio._current()
                gpio._latch()

        class Ch2:
            def read(self):
                gpio._latch()
                return gpio._pack(gpio._latched)

        self.channel1 = Ch1()
        self.channel2 = Ch2()

    def shifts(self):
        return [(self.ch1_state >> (2 * i)) & 3 for i in range(4)]

    def _current(self):
        s = self.shifts()
        return [
            _reading(self.base[i] + sum(s[:i]))
            for i in range(4)
        ]

    def _latch(self):
        self._latched = [
            max(a, b) for a, b in zip(self._latched, self._current())
        ]

    @staticmethod
    def _pack(readings):
        """Pack as the HARDWARE does: location 0 in the HIGH pair.

        Measured 2026-07-24, opposite to user guide v3.2 s5.5 -- see
        FFTGainControl.read_overflow, which reverses to compensate. This
        model must stay reversed or the tests would validate the driver
        against hardware that does not exist.
        """
        word = 0
        for i, r in enumerate(reversed(readings)):
            word |= (r & 3) << (2 * i)
        return word


def test_pack_unpack_roundtrip():
    for shifts in [(0, 0, 0, 0), (3, 3, 3, 3), (2, 1, 0, 3)]:
        word = FFTGainControl.pack(shifts)
        assert FFTGainControl.unpack(word) == tuple(shifts)
    with pytest.raises(ValueError):
        FFTGainControl.pack((4, 0, 0, 0))
    with pytest.raises(ValueError):
        FFTGainControl.pack((0, 0, 0))


def test_set_shifts_preserves_reset_bit():
    gpio = FakeGpio(base=(4, 4, 4, 4))
    ctl = FFTGainControl(gpio)
    gpio.channel1.write(0x100, 0x100)  # hold detector reset high
    ctl.set_shifts((1, 2, 3, 0))
    assert gpio.ch1_state & 0x100
    assert gpio.shifts() == [1, 2, 3, 0]
    assert ctl.shifts == (1, 2, 3, 0)


def test_reset_overflow_pulses():
    gpio = FakeGpio(base=(4, 4, 4, 4))
    ctl = FFTGainControl(gpio)
    ctl.reset_overflow()
    assert gpio.resets == 1
    assert not gpio.ch1_state & 0x100


def test_readings_sticky_until_reset():
    gpio = FakeGpio(base=(1, 1, 1, 1))  # hot input: reading 3 at loc 0
    ctl = FFTGainControl(gpio)
    assert ctl.read_overflow()[0] == 3
    gpio.base = (4, 4, 4, 4)  # signal removed; sticky bits must persist
    assert ctl.read_overflow()[0] == 3
    assert ctl.measure(dwell=0)[0] == 0  # reset clears the latch


def test_autoset_nominal():
    gpio = FakeGpio(base=(4, 1, 0, -1))
    ctl = FFTGainControl(gpio)
    shifts, readings, input_hot = ctl.autoset(target=1, dwell=0)
    assert shifts == (2, 1, 1, 0)
    assert readings == (0, 1, 1, 1)
    assert not input_hot
    assert ctl.total_shift == 1 + 4
    assert ctl.gain == 2 ** -5


def test_autoset_cold_signal_reaches_minimum_shifts():
    gpio = FakeGpio(base=(10, 10, 10, 10))
    ctl = FFTGainControl(gpio)
    shifts, readings, input_hot = ctl.autoset(target=1, dwell=0)
    assert shifts == (0, 0, 0, 0)
    assert not input_hot
    assert ctl.total_shift == 1
    assert ctl.gain == 0.5


def test_autoset_flags_hot_input():
    gpio = FakeGpio(base=(1, 5, 5, 5))
    ctl = FFTGainControl(gpio)
    shifts, readings, input_hot = ctl.autoset(target=1, dwell=0)
    assert input_hot  # detector 0 is upstream of every runtime shift
    assert readings[0] == 3


def test_safe_restores_full_shifts():
    gpio = FakeGpio(base=(4, 1, 0, -1))
    ctl = FFTGainControl(gpio)
    ctl.autoset(target=1, dwell=0)
    ctl.safe()
    assert gpio.shifts() == [3, 3, 3, 3]
    assert ctl.total_shift == 13


GPIO_PATH = "photon_pipe/opfb/bxbchan/axi_gpio_0"
OLD_GPIO_PATH = "photon_pipe/opfb/fft/axi_gpio_0"
GAIN_GPIO_SHAPE = {"C_IS_DUAL": "1", "C_GPIO_WIDTH": "9"}


class FakeOverlay:
    """ip_dict plus the attribute chain from_overlay walks."""

    def __init__(self, params, path=GPIO_PATH):
        self.ip_dict = {path: {"parameters": params}}
        self.gpio = object()
        node = self
        *hierarchy, leaf = path.split("/")
        for name in hierarchy:
            child = type("Hierarchy", (), {})()
            setattr(node, name, child)
            node = child
        setattr(node, leaf, self.gpio)


def test_present_requires_the_gain_gpio_shape():
    assert FFTGainControl.present(FakeOverlay(GAIN_GPIO_SHAPE))
    # a 12 wide single channel GPIO is not the gain control
    assert not FFTGainControl.present(
        FakeOverlay({"C_IS_DUAL": "0", "C_GPIO_WIDTH": "12"})
    )
    assert not FFTGainControl.present(FakeOverlay({}))

    class NoGpio:
        ip_dict = {}

    assert not FFTGainControl.present(NoGpio())


def test_gain_gpio_is_looked_for_only_under_bxbchan():
    # The standalone BxBFFT builds had the same GPIO under opfb/fft. That
    # hierarchy does not exist on the supported build and is not consulted.
    old = FakeOverlay(GAIN_GPIO_SHAPE, path=OLD_GPIO_PATH)
    assert not FFTGainControl.present(old)
    with pytest.raises(RuntimeError, match="bxbchan"):
        FFTGainControl.from_overlay(old)


def test_from_overlay_wraps_the_bxbchan_gpio():
    overlay = FakeOverlay(GAIN_GPIO_SHAPE)
    control = FFTGainControl.from_overlay(overlay)
    assert control._gpio is overlay.gpio
    assert control._gpio is overlay.photon_pipe.opfb.bxbchan.axi_gpio_0


# --- detector order probe -----------------------------------------------------
# The 2026-07-24 bench session claimed read_overflow comes back reversed, but
# its dataset held location 0 at shift 3 in every schedule, so it could not
# identify the mapping. probe_detector_order varies exactly that.

class _ProbeGPIO:
    """Fake GPIO whose ch2 readings respond to ch1's location-0 shift.

    `reversed_hw` picks which end of the returned word location 0 lands on.
    """

    def __init__(self, reversed_hw, floor=False):
        self._reversed = reversed_hw
        self._floor = floor
        self._word = 0
        outer = self

        class _Ch:
            def __init__(self, n):
                self.n = n

            def write(self, val, mask):
                if self.n == 1:
                    outer._word = (outer._word & ~mask) | (val & mask)

            def read(self):
                s0 = outer._word & 3
                # location 0 shift attenuates everything downstream of it;
                # its own detector is upstream and never moves.
                # index 0 fixed but MID-RANGE, so "it did not move" is
                # informative rather than merely railed
                per_loc = [2, max(0, 3 - s0), max(0, 3 - s0), max(0, 3 - s0)]
                if outer._floor:
                    # weak drive: everything sits on the floor and cannot move
                    per_loc = [0, 0, max(0, 2 - s0), max(0, 2 - s0)]
                if outer._reversed:
                    per_loc = per_loc[::-1]
                return sum(v << (2 * i) for i, v in enumerate(per_loc))

        self.channel1 = _Ch(1)
        self.channel2 = _Ch(2)


def test_probe_confirms_order_when_reversal_matches_hardware():
    # hardware packs location 0 in the HIGH pair; read_overflow reverses, so
    # the driver sees location order and index 0 must be the one holding still
    g = FFTGainControl(_ProbeGPIO(reversed_hw=True))
    low, high, verdict = g.probe_detector_order(dwell=0)
    assert low[0] == high[0]
    assert "ORDER OK" in verdict


def test_probe_flags_reversal_when_hardware_is_documented_order():
    g = FFTGainControl(_ProbeGPIO(reversed_hw=False))
    low, high, verdict = g.probe_detector_order(dwell=0)
    assert low[3] == high[3]
    assert "REVERSED" in verdict


def test_probe_refuses_a_railed_index_as_evidence():
    """A reading floored at 0 cannot move, so it is not evidence of anything.

    This is the 11.4% ADC fill case that made the probe answer backwards.
    """

    g = FFTGainControl(_ProbeGPIO(reversed_hw=False, floor=True))
    low, high, verdict = g.probe_detector_order(dwell=0)
    assert "inconclusive" in verdict
    assert "railed" in verdict
