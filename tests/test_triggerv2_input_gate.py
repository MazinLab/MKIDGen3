"""The input gate must not reprogram a channel.

TriggerControl (words 4-5 of the s_axi_ctrl bank) is one register holding
input_gate[0] and the write-only config field [37:1] = {bin[10:0],
threshold[15:0], holdoff[7:0], postage, enabled}. amaranth-soc commits it on
the write of word 5 and the commit strobes both fields, so the gateware writes
one config RAM row on every commit (rtl/mkidaranth trigger_peripheral.py,
TriggerControl and the ``cw`` write port). The model below does the same.
"""
import logging

import numpy as np

from mkidgen3.drivers.triggerv2 import TriggerSubsystemV2


class _TriggerControlModel:
    """Config RAM and gate behind words 4 and 5, with commit-on-last-word."""

    def __init__(self):
        self.gate = 0
        self.rows = {}          # bin -> (threshold, holdoff, postage, enabled)
        self.commits = []       # bin of every config strobe, in order
        self._shadow0 = 0
        self.writes = []

    def write(self, offset, value):
        word = offset // 4
        self.writes.append((word, value))
        if word == 4:
            self._shadow0 = value & 0xffffffff
        elif word == 5:
            v = self._shadow0 | ((value & 0xffffffff) << 32)
            self.gate = v & 1
            cw = v >> 1
            b = cw & 0x7ff
            self.rows[b] = ((cw >> 11) & 0xffff, (cw >> 27) & 0xff,
                            (cw >> 35) & 1, (cw >> 36) & 1)
            self.commits.append(b)
        else:
            raise AssertionError(f'unexpected write to word {word}')

    def read(self, offset):
        assert offset // 4 == 4
        return self.gate


def _driver():
    model = _TriggerControlModel()
    drv = object.__new__(TriggerSubsystemV2)   # no pynq, no overlay
    drv.read = model.read
    drv.write = model.write
    drv._init_state()
    return drv, model


def test_gate_does_not_touch_any_channel():
    drv, model = _driver()
    drv.configure_channel(0, -1200, 25, enabled=True)
    drv.configure_channel(1, -900, 30, enabled=True)
    drv.configure_channel(2047, 300, 7, enabled=False)
    programmed = dict(model.rows)

    for gate in (1, 0, 1, 1, 0):
        drv.input_gate = gate
        assert model.gate == gate
        assert drv.input_gate == gate
        assert model.rows == programmed

    # in particular bin 0, which the old setter rewrote as disabled
    assert model.rows[0] == (-1200 & 0xffff, 25, 0, 1)


def test_gate_recommits_the_last_programmed_row():
    drv, model = _driver()
    drv.configure_channel(5, 100, 10)
    drv.configure_channel(9, 200, 20, postage=True)
    model.commits.clear()
    drv.input_gate = True
    assert model.commits == [9]
    assert model.rows[9] == (200, 20, 1, 1)


def test_gate_survives_a_full_configure_and_keeps_its_value():
    drv, model = _driver()
    drv.input_gate = 1                       # gate first, the usual order
    thresholds = np.arange(-1024, 1024)
    holdoffs = np.full(2048, 15)
    drv.configure(thresholds, holdoffs, enabled=True)
    assert model.gate == 1                   # configure preserves the gate
    programmed = dict(model.rows)
    assert len(programmed) == 2048
    drv.input_gate = 0
    assert model.gate == 0
    assert model.rows == programmed
    assert all(row[3] == 1 for row in model.rows.values())


def test_gate_without_a_known_row_writes_nothing_when_unchanged():
    drv, model = _driver()
    drv.input_gate = 0
    assert model.writes == []
    model.gate = 1
    drv.input_gate = True
    assert model.writes == []


def test_gate_without_a_known_row_is_a_power_on_write_and_says_so(caplog):
    drv, model = _driver()
    with caplog.at_level(logging.WARNING, logger='mkidgen3.drivers.triggerv2'):
        drv.input_gate = 1
        drv.input_gate = 0
    assert model.gate == 0
    # bin 0 as all zeros: what the config RAM holds after configuration
    assert model.commits == [0, 0]
    assert model.rows == {0: (0, 0, 0, 0)}
    warnings = [r for r in caplog.records if 'bin 0' in r.getMessage()]
    assert len(warnings) == 1                # once per driver object


def test_both_words_are_written_low_word_first():
    drv, model = _driver()
    drv.configure_channel(3, 1, 2)
    model.writes.clear()
    drv.input_gate = 1
    assert [word for word, _ in model.writes] == [4, 5]
