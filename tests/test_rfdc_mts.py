"""RFDCHierarchy.enable_mts against a recording stand-in for xrfdc.RFdc.

Off board. What the converter does with the calls is a bench question; these
pin which tiles are named and what is reported back.
"""
from types import SimpleNamespace

import pytest


class _Tile:
    def __init__(self, log, name):
        self.log, self.name = log, name

    def Reset(self):
        self.log.append((self.name, 'reset'))

    def SetupFIFOBoth(self, value):
        self.log.append((self.name, 'fifo', value))


def _config():
    return SimpleNamespace(Tiles=0, RefTile=0, SysRef_Enable=0, Target_Latency=0,
                           Latency=[0, 0, 0, 0], Offset=[0, 0, 0, 0])


@pytest.fixture
def rig(board, monkeypatch):
    board.installed(monkeypatch)        # sync_tiles imports mkidgen3.quirks when called
    module = board.module('mkidgen3.drivers.rfdc')
    monkeypatch.setattr(module, 'get_board_name', lambda: 'RFSoC4x2')
    log = []
    rfdc = SimpleNamespace(mts_dac_config=_config(), mts_adc_config=_config(),
                           dac_tiles=[_Tile(log, f'dac{i}') for i in range(4)],
                           adc_tiles=[_Tile(log, f'adc{i}') for i in range(4)])

    def mts_dac():
        log.append(('dac', 'sync', rfdc.mts_dac_config.Tiles, rfdc.mts_dac_config.RefTile))
        rfdc.mts_dac_config.Latency = [11, 0, 13, 0]
        rfdc.mts_dac_config.Offset = [0, 0, 2, 0]

    def mts_adc():
        log.append(('adc', 'sync', rfdc.mts_adc_config.Tiles, rfdc.mts_adc_config.RefTile))
        rfdc.mts_adc_config.Latency = [7, 0, 0, 0]

    rfdc.mts_dac, rfdc.mts_adc = mts_dac, mts_adc
    hierarchy = module.RFDCHierarchy.__new__(module.RFDCHierarchy)
    hierarchy.rfdc = rfdc
    return hierarchy, rfdc, log


def test_the_default_call_syncs_the_dac_tiles_and_leaves_the_adc_alone(rig):
    hierarchy, rfdc, log = rig
    result = hierarchy.enable_mts()
    assert not [entry for entry in log if entry[0].startswith('adc')]
    assert ('dac', 'sync', 0b0101, 2) in log
    assert ('dac0', 'reset') in log and ('dac2', 'reset') in log
    assert result == {'dac': {'tiles': 0b0101, 'ref_tile': 2, 'target_latency': -1,
                              'latency': [11, 0, 13, 0], 'offset': [0, 0, 2, 0]}}


def test_adc_sync_names_the_one_adc_tile_the_design_has(rig):
    hierarchy, rfdc, log = rig
    result = hierarchy.enable_mts(adc=True)
    adc_syncs = [entry for entry in log if entry[:2] == ('adc', 'sync')]
    assert adc_syncs and all(entry[3] == 0 for entry in adc_syncs)   # tile 0 is its own reference
    assert adc_syncs[-1][2] == 0b0001
    # the FIFO is turned off and then back on, on tile 0 only
    assert [entry for entry in log if entry[1] == 'fifo'] == [('adc0', 'fifo', 0), ('adc0', 'fifo', 1)]
    assert result['adc']['latency'] == [7, 0, 0, 0] and result['adc']['ref_tile'] == 0


def test_a_failed_sync_is_not_swallowed(rig):
    hierarchy, rfdc, log = rig

    def failing():
        raise RuntimeError('Function XRFdc_MultiConverter_Sync call failed')
    rfdc.mts_dac = failing
    with pytest.raises(RuntimeError, match='XRFdc_MultiConverter_Sync'):
        hierarchy.enable_mts()
