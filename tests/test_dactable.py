"""DACTableURAM against a fake block RAM (stand-in pynq, see boardstubs)."""
from types import SimpleNamespace

import numpy as np
import pytest


@pytest.fixture
def table(board, monkeypatch):
    module = board.module('mkidgen3.drivers.dactable')
    monkeypatch.setattr(module.time, 'sleep', lambda seconds: None)
    bram = SimpleNamespace(mmio=SimpleNamespace(
        array=np.zeros(2 ** 19, dtype=np.uint32)))
    description = {'fullpath': 'dactable', 'ip': {},
                   'fakes': {'axi_bram_ctrl_0': bram}}
    assert module.DACTableURAM.checkhierarchy(description)
    return module.DACTableURAM(description), bram


def _expected_words(iq):
    """16 uint16 per clock: 8 I samples then 8 Q samples."""
    words = np.zeros(2 ** 20, dtype=np.uint16)
    i = iq.real.astype(np.int16).reshape(-1, 8)
    q = iq.imag.astype(np.int16).reshape(-1, 8)
    packed = words.reshape(-1, 16)
    packed[:, :8] = i.view(np.uint16)
    packed[:, 8:] = q.view(np.uint16)
    return np.frombuffer(words, dtype=np.uint32)


def test_replay_writes_the_table(table):
    dac, bram = table
    rng = np.random.default_rng(3)
    iq = (rng.integers(-8192, 8192, 2 ** 19)
          + 1j * rng.integers(-8192, 8192, 2 ** 19)).astype(np.complex64)
    dac.replay(iq, fpgen=None)
    np.testing.assert_array_equal(bram.mmio.array, _expected_words(iq))


def test_replay_accepts_stop_if_needed(table):
    dac, bram = table
    iq = np.full(2 ** 19, 100 - 200j, dtype=np.complex64)
    dac.replay(iq, fpgen=None, stop_if_needed=True)
    np.testing.assert_array_equal(bram.mmio.array, _expected_words(iq))


def test_play_waveform_helper_reaches_the_uram_table(board, table, monkeypatch):
    # overlay_helpers.play_waveform passes stop_if_needed=True, which the
    # URAM table's replay did not accept: TypeError before anything was
    # written.
    dac, bram = table
    helpers = board.module('mkidgen3.overlay_helpers')
    monkeypatch.setattr(helpers, '_gen3_overlay',
                        SimpleNamespace(dac_table=dac))
    iq = np.full(2 ** 19, -7 + 9j, dtype=np.complex64)
    helpers.play_waveform(iq, fpgen=None)
    np.testing.assert_array_equal(bram.mmio.array, _expected_words(iq))


def test_configure_and_quiet(table):
    dac, bram = table
    iq = np.full(2 ** 19, 5 + 6j, dtype=np.complex64)
    dac.configure(waveform=SimpleNamespace(output_waveform=iq))
    np.testing.assert_array_equal(bram.mmio.array, _expected_words(iq))
    dac.quiet()
    assert not bram.mmio.array.any()
    assert dac.status()['running'] is True
