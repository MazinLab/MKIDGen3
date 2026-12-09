"""rfdcclock.configure with stand-ins for xrfclk and xrfdc.

gen3d calls ``configure(programming_key=..., clock_source=...)`` on an
RFSoC4x2. These tests pin that path and the register files it loads.
"""
import sys
import types

import pytest

from mkidgen3.drivers import rfdcclock


@pytest.fixture
def clocks(monkeypatch):
    calls = []
    inner = types.SimpleNamespace(
        _Config={'lmk04828': {}, 'lmx2594': {}, 'lmk04208': {}},
        _write_LMK_regs=lambda regs, lmk: calls.append(('lmk', regs, lmk)))
    xrfclk = types.ModuleType('xrfclk')
    xrfclk.xrfclk = inner
    xrfclk.lmk_devices = ['lmk-a']
    xrfclk.set_ref_clks = lambda **kw: calls.append(('ref', kw))
    monkeypatch.setitem(sys.modules, 'xrfclk', xrfclk)
    monkeypatch.setitem(sys.modules, 'xrfdc', types.ModuleType('xrfdc'))
    monkeypatch.setattr(rfdcclock, 'get_board_name', lambda: 'RFSoC4x2')
    return calls, inner._Config


@pytest.mark.parametrize(('key', 'freq'), (
    ('4.096GSPS_MTS', '512.0_MTS'),
    ('4.096GSPS_MTS_dualloop', '512.0_MTS_dualloop'),
    ('4.096GSPS_MTS_direct', '4096.0_MTS'),
    ('5.000GSPS_MTS', '500.0_MTS'),
))
def test_programming_keys_on_the_rfsoc4x2(clocks, key, freq):
    calls, config = clocks
    rfdcclock.configure(programming_key=key, clock_source='external')
    assert calls == [('ref', dict(lmk_freq=freq, lmx_freq=freq)),
                     ('lmk', [0x1470a], 'lmk-a')]
    # the register files behind every key were found and parsed
    assert set(config['lmk04828']) == {'256.0_MTS', '512.0_MTS',
                                       '512.0_MTS_dualloop', '4096.0_MTS',
                                       '500.0_MTS'}
    assert set(config['lmx2594']) == {'500.0_MTS', '512.0_MTS',
                                      '512.0_MTS_dualloop', '4096.0_MTS',
                                      '409.6_MTS'}
    for part in ('lmk04828', 'lmx2594'):
        for registers in config[part].values():
            assert registers and all(isinstance(r, int) for r in registers)
    assert config['lmk04208'] == {}          # the ZCU111 part is not touched
    assert rfdcclock.get_clock() == (key, 'external')


def test_internal_reference_and_default_key(clocks):
    calls, _ = clocks
    rfdcclock.configure()
    assert calls == [('ref', dict(lmk_freq=245.76, lmx_freq=409.6)),
                     ('lmk', [0x1471a], 'lmk-a')]
    assert rfdcclock.get_clock() == ('', 'internal')


def test_other_boards_are_refused(clocks, monkeypatch):
    calls, _ = clocks
    monkeypatch.setattr(rfdcclock, 'get_board_name', lambda: 'ZCU111')
    with pytest.raises(ValueError, match='RFSoC4x2'):
        rfdcclock.configure(programming_key='4.096GSPS_MTS',
                            clock_source='external')
    assert calls == []
