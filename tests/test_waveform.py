"""FreqlistWaveform: the all-zero comb and the normalization divisor.

server/waveform.py imports matplotlib at module scope and, through funcs and
util, pyyaml. It is imported here against the stubbed copy of the package
(see boardstubs) with an empty stand-in for matplotlib when that is not
installed, so these tests run wherever numpy does.
"""
import importlib
import sys
import types

import numpy as np
import pytest

_SERVER_MODULES = ('mkidgen3.server', 'mkidgen3.server.waveform')


@pytest.fixture
def waveform(board, monkeypatch):
    board.installed(monkeypatch)
    try:
        import matplotlib.pyplot  # noqa: F401
    except ImportError:
        matplotlib = types.ModuleType('matplotlib')
        matplotlib.pyplot = types.ModuleType('matplotlib.pyplot')
        monkeypatch.setitem(sys.modules, 'matplotlib', matplotlib)
        monkeypatch.setitem(sys.modules, 'matplotlib.pyplot', matplotlib.pyplot)
    package = board.module('mkidgen3')
    had_server = hasattr(package, 'server')
    saved = {name: sys.modules.pop(name) for name in _SERVER_MODULES
             if name in sys.modules}
    try:
        yield importlib.import_module('mkidgen3.server.waveform')
    finally:
        for name in _SERVER_MODULES:
            sys.modules.pop(name, None)
        sys.modules.update(saved)
        if not had_server and hasattr(package, 'server'):
            del package.server


@pytest.mark.parametrize('extra', (
    dict(),                                  # the IFFT path
    dict(iq_ratios=[0.5, 1.0]),              # the tone-by-tone path
))
def test_all_zero_comb_is_a_silent_table(waveform, extra):
    # Divided by a zero peak, then UnboundLocalError in the phase search.
    comb = waveform.WaveformFactory(frequencies=[200e6, 400e6],
                                    amplitudes=[0, 0], compute=True, **extra)
    values = comb.output_waveform
    assert values.shape == (2 ** 19,)
    assert values.dtype == np.complex128
    assert not values.any()
    assert comb.quant_error == 0.0
    assert comb.norm_divisor == 0.0
    assert comb.output_waveform is values            # cached, not recomputed


def test_one_zero_amplitude_among_others_is_still_normalized(waveform):
    comb = waveform.WaveformFactory(frequencies=[200e6, 400e6],
                                    amplitudes=[0, 1], phases=[0.0, 0.0],
                                    compute=True)
    assert np.abs(comb.output_waveform.real).max() == 8191 << 2


@pytest.mark.parametrize('extra', (
    dict(),
    dict(iq_ratios=[0.5, 1.0]),
))
@pytest.mark.parametrize('dyn_range', (1.0, 0.5))
def test_norm_divisor_is_the_peak_the_table_was_divided_by(waveform, extra,
                                                           dyn_range):
    comb = waveform.WaveformFactory(frequencies=[200e6, 400e6],
                                    amplitudes=[1.0, 0.5], phases=[0.3, 1.1],
                                    dac_dynamic_range=dyn_range, **extra)
    assert comb.norm_divisor is None                 # nothing computed yet
    values = comb.output_waveform
    divisor = comb.norm_divisor

    raw = comb._compute_waveform()
    peak = max(np.abs(raw.real).max(), np.abs(raw.imag).max())
    assert divisor == pytest.approx(float(peak), rel=1e-6)
    assert divisor > 0

    # The table is the raw waveform over the divisor, scaled to the largest
    # allowed 14-bit code and shifted up to the 16-bit DAC word.
    max_allowed = round(dyn_range * 8191)
    expected = max_allowed * raw.astype(np.complex128) / divisor
    assert np.abs(values.real / 4 - expected.real).max() <= 0.51
    assert np.abs(values.imag / 4 - expected.imag).max() <= 0.51
    assert max(np.abs(values.real).max(), np.abs(values.imag).max()) == max_allowed << 2

    with pytest.raises(AttributeError):
        comb.norm_divisor = 1.0                      # read only
