"""The IF board driver against a scripted serial link (see boardstubs).

Nothing here talks to a board. ``send`` is replaced by a recorder, the
TRF3765 is given a dict for its register file, and the divider math is pure.
"""
import json
import logging
from fractions import Fraction

import pytest


@pytest.fixture
def ifboard(board):
    return board.module('mkidgen3.equipment_drivers.ifboard')


@pytest.fixture
def rig(ifboard):
    """(IFBoard, list of commands sent). AT? answers with 10 dB everywhere."""
    device = ifboard.IFBoard(connect=False)
    sent = []

    def send(msg, connect=True):
        if msg == 'AT?':
            return json.dumps(dict(adc1=10.0, adc2=10.0, dac1=10.0, dac2=10.0))
        sent.append(msg)
        return ''

    device.send = send
    return device, sent


def _status_text(lo, f_lo):
    status = {
        'global': dict(coms=True, boot=3, ver='test', gen2=False, fract=True,
                       g3fcal=False, lo=lo, power=True),
        'attens': dict(adc1=1.0, adc2=2.0, dac1=3.0, dac2=4.0),
        'trf': [dict(f_REF=10, f_PFD=None, f_calclk=None, df_RF=None,
                     f_LO=f_lo, pll_locked=False), {'r0': {'raw': 0}}],
    }
    return '#================\n' + json.dumps(status) + '\n#================'


# --- 2a: status with the LO unset ------------------------------------------

@pytest.mark.parametrize(('lo', 'f_lo'), ((None, None), (None, 6000.0),
                                          (6000.0, None)))
def test_status_works_when_the_lo_is_unset(ifboard, lo, f_lo):
    device = ifboard.IFBoard(connect=False)
    device.send = lambda msg, connect=True: _status_text(lo, f_lo)
    status = device.status()            # raised TypeError for lo=None
    assert 'Err: nan MHz' in status.lo_mode
    assert f'Req: {lo} MHz Attained: {f_lo} MHz' in status.lo_mode
    assert 'DAC attens: (3.0, 4.0)' in str(status)


def test_status_reports_the_lo_error_when_both_are_known(ifboard):
    status = ifboard.IFStatus(_status_text(6000.0, 6000.5).replace('#================', ''))
    assert 'Req: 6000.0 MHz Attained: 6000.5 MHz Err: 0.5 MHz' in status.lo_mode


# --- 2b: _TRFReg ignored its nocache argument --------------------------------

def test_trf_register_nocache_bits_always_reach_the_chip(ifboard):
    writes = []
    reg = ifboard._TRFReg(2, (lambda address: 0,
                              lambda address, value: writes.append(value)),
                          nocache=1 << 31, readcache=True)
    assert reg.nocache == 1 << 31
    reg.__set__(None, 0x1234)
    reg.__set__(None, 0x1234)                    # cached: one write
    assert writes == [0x1234]
    reg.__set__(None, (1 << 31) | 0x1234)
    reg.__set__(None, (1 << 31) | 0x1234)        # a nocache bit: both written
    assert writes == [0x1234, (1 << 31) | 0x1234, (1 << 31) | 0x1234]


# --- 2c: attenuations --------------------------------------------------------

def test_set_attens_sends_valid_values_unchanged(rig):
    device, sent = rig
    device.set_attens((31.75, 31.75), (20, 20))
    device.set_attens(40, 23)
    assert sent == ['AT31.75,31.75,20.00,20.00', 'AT31.75,8.25,0.00,23.00']


@pytest.mark.parametrize('kwargs', (
    dict(output_attens=float('nan'), input_attens=10),
    dict(output_attens=10, input_attens=float('nan')),
    dict(output_attens=[float('nan'), 0], input_attens=[0, 0]),
    dict(output_attens=[0, 0], input_attens=[0, float('nan')]),
    dict(output_attens=[float('inf'), 0], input_attens=[0, 0]),
))
@pytest.mark.filterwarnings('ignore:invalid value encountered:RuntimeWarning')
def test_set_attens_refuses_nan(rig, kwargs):
    device, sent = rig
    with pytest.raises(ValueError):
        device.set_attens(**kwargs)
    assert sent == []


def test_set_attens_clamps_a_negative_total_to_zero(rig, caplog):
    device, sent = rig
    with caplog.at_level(logging.WARNING):
        device.set_attens(-3, 10)
        device.set_attens(10, -0.25)
    assert sent == ['AT0.00,0.00,0.00,10.00', 'AT10.00,0.00,0.00,0.00']
    messages = [r.getMessage() for r in caplog.records]
    assert any('Negative output attenuation' in m for m in messages)
    assert any('Negative input attenuation' in m for m in messages)


@pytest.mark.parametrize('kwargs', (
    dict(output_attens=[-5, 0], input_attens=[0, 0]),
    dict(output_attens=[0, 0], input_attens=[0, -0.25]),
))
def test_set_attens_refuses_a_negative_individual_value(rig, kwargs):
    device, sent = rig
    with pytest.raises(ValueError, match='not negative'):
        device.set_attens(**kwargs)
    assert sent == []


# --- 2d: the LO range is reported in LO units ------------------------------

@pytest.mark.parametrize('freq', (500, 599.9, 9600.1, 12000))
def test_set_lo_names_the_lo_range_and_the_request(rig, freq):
    device, sent = rig
    with pytest.raises(ValueError,
                       match=rf'LO frequency {freq} MHz not in \[600, 9600\] MHz'):
        device.set_lo(freq)
    assert sent == []


def test_set_lo_programs_half_the_lo(rig):
    device, sent = rig
    calls = []
    device.trf_control.set_output = lambda *args, **kwargs: calls.append((args, kwargs))
    device.set_lo(6000)
    device.set_lo(600)
    device.set_lo(9600, fractional=False)
    assert calls == [((3000.0,), dict(wait_for_lock=False, fractional=None)),
                     ((300.0,), dict(wait_for_lock=False, fractional=None)),
                     ((4800.0,), dict(wait_for_lock=False, fractional=False))]


# --- 2e: divider math --------------------------------------------------------

def test_fraction_that_rounds_to_the_modulus_carries_into_nint(ifboard):
    # 250 - 2**-27 reference periods: the fraction rounds to 2**25, which is
    # one more than the 25-bit NFRAC field holds. It raised ValueError.
    target = Fraction(2500) - Fraction(10, 2 ** 27)
    config = ifboard.TRFDividerConfig.from_target(target, 10)
    assert (config.nint, config.nfrac) == (250, 0)
    assert config.frequency == 2500

    config = ifboard.TRFDividerConfig.from_target(2500 - 1e-8, 10)
    assert (config.nint, config.nfrac) == (250, 0)


def test_fraction_just_below_the_modulus_is_kept(ifboard):
    target = Fraction(2500) - Fraction(10, 2 ** 25)       # exactly one LSB short
    config = ifboard.TRFDividerConfig.from_target(target, 10)
    assert (config.nint, config.nfrac) == (249, 2 ** 25 - 1)
    assert config.frequency == target


@pytest.mark.parametrize(('f_ref', 'rdiv'), ((10, 1), (100, 3), (150, 4),
                                             (200, 5)))
def test_reference_divider_keeps_the_phase_detector_at_or_below_48mhz(
        ifboard, f_ref, rdiv):
    # ceil(48 / f_ref) is 1 for every reference of 48 MHz and up, so the
    # divider never brought a faster reference down to the phase detector's
    # limit. These references are chosen to give NINT >= 75: from_target does
    # not terminate when the 4/5 prescaler leaves f_N above 375 MHz.
    config = ifboard.TRFDividerConfig.from_target(3000, f_ref)
    assert config.rdiv == rdiv
    assert Fraction(f_ref, config.rdiv) <= 48
    assert config.f_pfd <= 48
    assert config.frequency == 3000


# --- the register fix as the TRF3765 sees it -------------------------------

class FakeTRF:
    """Seven registers. EN_CAL (r2 bit 31) clears as soon as it is written."""

    def __init__(self):
        self.regs = {address: 0 for address in range(7)}
        self.writes = []

    def read(self, address):
        return self.regs[address]

    def write(self, address, value):
        self.writes.append((address, value))
        if address == 2:
            value &= ~(1 << 31)
        self.regs[address] = value


def test_trf_bool_fields_clear(ifboard):
    chip = FakeTRF()
    chip.regs[1] = 0xFFFFFFFF
    trf = ifboard.TRF3765((chip.read, chip.write), 10)
    trf.icpdouble = False                        # r1 bit 26
    assert chip.regs[1] == 0xFFFFFFFF ^ (1 << 26)
    trf.icpdouble = True
    assert chip.regs[1] == 0xFFFFFFFF


@pytest.mark.parametrize(('frequency', 'en_frac', 'nint', 'nfrac'), (
    (3000, False, 300, 0),
    (Fraction(2500005, 1000), True, 250, 16777),
))
def test_set_output_leaves_en_frac_matching_the_divider(
        ifboard, frequency, en_frac, nint, nfrac):
    # __program sets EN_FRAC while it loads the fractional calibration, then
    # clears it for an integer divider. The clear never reached the chip.
    chip = FakeTRF()
    trf = ifboard.TRF3765((chip.read, chip.write), 10)
    trf.set_output(frequency, wait_for_lock=False)
    assert bool(chip.regs[4] >> 31) is en_frac
    assert (chip.regs[2] >> 5) & 0xFFFF == nint
    assert (chip.regs[3] >> 5) & 0x1FFFFFF == nfrac
    assert any(address == 2 and value >> 31 for address, value in chip.writes)


# --- the register cache must not outlive a power cycle -----------------------

@pytest.mark.parametrize('cycle', ('power_on', 'power_off'))
def test_a_power_cycle_makes_the_next_register_write_reach_the_chip(rig, cycle):
    device, sent = rig
    writes = []
    device._trf_set_reg = lambda address, value: writes.append((address, value))
    device._trf_get_reg = lambda address: 0
    reg = device.trf_control.r4
    reg.__set__(None, 0x5a5a)
    reg.__set__(None, 0x5a5a)                    # same value: cached, one write
    assert writes == [(4, 0x5a5a)]
    getattr(device, cycle)()
    reg.__set__(None, 0x5a5a)                    # the chip may hold anything now
    assert writes == [(4, 0x5a5a), (4, 0x5a5a)]
