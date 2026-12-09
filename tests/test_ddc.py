"""ThreepartDDC and the overlay quirk that attaches it.

The digests pin the table ThreepartDDC.configure wrote before it was cut
loose from the DDC/CenteringDDC base classes (drivers for cells that are not
in the supported build). They need the real fpbinary, which does the
quantization; without it those tests skip.
"""
import hashlib
import logging
from types import SimpleNamespace

import numpy as np
import pytest

GOLDEN = {
    'tones': 'c164bf8af93ea1b72d34c064c2eab4cb3263be3ee8f454bdcac767e0078d0de9',
    'full': 'c5fa29c54bdacf183c6e13627fa1f19c34074463f35445d4bdbcef5873755bd3',
    'noquant': 'b9feefb86295dd0e99c3e2da9dbc18a35f217b17bbb7e9949d7c16139ac33b4c',
    'rel': '0c9fae00d58ca3abea4961d52d008cec253ee1c1eab5450c31c2f74daedacb62',
    'short': '02f565c7fae6dbf83bb674d1828ecdcc204584dc2840ee7fc342378bd2200510',
}


def _cases():
    rng = np.random.default_rng(7)
    freqs = np.sort(rng.uniform(-2.0e9, 2.0e9, 2048))
    phase = rng.uniform(-np.pi, np.pi, 2048)
    center = rng.uniform(-0.7, 0.7, 2048) + 1j * rng.uniform(-0.7, 0.7, 2048)
    relative = rng.uniform(-0.9e6, 0.9e6, 2048)
    return {
        'tones': dict(tones=freqs),
        'full': dict(tones=freqs, phase_offset=phase, loop_center=center),
        'noquant': dict(tones=freqs, phase_offset=phase, loop_center=center,
                        quantize=False),
        'rel': dict(tones=relative, center_relative=True),
        'short': dict(tones=freqs[:100], phase_offset=phase[:100],
                      loop_center=center[:100]),
    }


@pytest.mark.parametrize('name', sorted(GOLDEN))
def test_configure_writes_the_same_table_as_before(board, name):
    if not board.has_real('fpbinary'):
        pytest.skip('fpbinary is not installed')
    ddc = board.module('mkidgen3.drivers.ddc')
    mmio = SimpleNamespace(array=np.zeros(4096, dtype=np.uint32))
    ddc.ThreepartDDC(mmio).configure(**_cases()[name])
    assert hashlib.sha256(mmio.array.tobytes()).hexdigest() == GOLDEN[name]


def test_threepart_ddc_has_no_vlnv_binding(board):
    ddc = board.module('mkidgen3.drivers.ddc')
    assert not hasattr(ddc.ThreepartDDC, 'bindto')
    assert ddc.ThreepartDDC not in board.pynq.ip_drivers.values()
    assert not hasattr(ddc, 'DDC') and not hasattr(ddc, 'CenteringDDC')


def test_post_configure_attaches_the_ddc_and_the_dac_table_alias(
        board, monkeypatch):
    board.installed(monkeypatch)        # the quirk imports the DDC lazily
    quirks = board.module('mkidgen3.quirks')
    ddc = board.module('mkidgen3.drivers.ddc')
    bram = SimpleNamespace(mmio=SimpleNamespace(array=np.zeros(4096, np.uint32)))
    reschan = SimpleNamespace()
    dactable = object()
    overlay = SimpleNamespace(
        ip_dict={'axi_intc_0': {}, 'photon_pipe/reschan/bin_to_res': {}},
        mem_dict={'photon_pipe/reschan/axi_bram_ctrl_0': {},
                  'dactable/axi_bram_ctrl_0': {}, 'capture/ddr4_0': {}},
        photon_pipe=SimpleNamespace(reschan=reschan),
        photon_pipereschanaxi_bram_ctrl_0=bram,
        dactable=dactable)

    quirks.Overlay(overlay).post_configure()

    assert isinstance(reschan.ddccontrol_0, ddc.ThreepartDDC)
    assert reschan.ddccontrol_0.mmio is bram.mmio
    assert overlay.dac_table is dactable
    # the interrupt-name fix only applies to a nested axi_intc
    assert quirks.Overlay(overlay).interrupt_mangled is False


@pytest.mark.parametrize(('phases', 'clipped'), (
    ([-4.0, 0.5], True),
    ([-np.pi, 0.5], False),
    ([3.0, -3.0], False),
))
def test_configure_warns_when_it_clips_a_phase_offset(board, monkeypatch,
                                                      caplog, phases, clipped):
    # Phase offsets outside [-pi, pi] are clipped, as the docstring says, but
    # nothing said so when it happened.
    ddc = board.module('mkidgen3.drivers.ddc')
    written = []
    monkeypatch.setattr(ddc.ThreepartDDC, '_configure',
                        lambda self, tones, centers: written.append(tones))
    with caplog.at_level(logging.WARNING, logger=ddc.__name__):
        ddc.ThreepartDDC(None).configure(tones=np.array([10.3e6, -55.2e6]),
                                         phase_offset=phases)
    warned = [r for r in caplog.records
              if r.name == ddc.__name__ and 'clipped' in r.getMessage()]
    assert bool(warned) is clipped
    np.testing.assert_allclose(
        written[0][1, :2], np.clip(np.asarray(phases) / np.pi, -1, 1))
