"""Check the drivers against the hardware handoff of the supported build.

pynq binds a driver to a cell only when the cell's VLNV string equals one in
the driver's ``bindto`` exactly, and a hierarchy driver only when its
``checkhierarchy`` accepts the hierarchy. A stale version number therefore
costs nothing at import and everything at first use: the cell comes back as a
bare DefaultIP. This file reads the HWH of the closed BxBChan stage-2 W12
D2-15 build and checks every ``bindto``, every hierarchy driver and every
hierarchy path the library hard-codes against it.

The HWH is confidential gateware and is not in this repository. It is looked
for in the sibling Gen3builds checkout, or at ``$MKIDGEN3_HWH``; without it
the whole module is skipped.
"""
import os
from pathlib import Path
from types import SimpleNamespace
from xml.etree import ElementTree

import pytest

ARTIFACT = 'bxbchan_v3_w12_sf15_mfscale_eventq64_rev1208_caprtl_d2t15_closed'


def _find_hwh():
    override = os.environ.get('MKIDGEN3_HWH')
    if override:
        return Path(override)
    artifact = (Path(__file__).resolve().parents[2] / 'Gen3builds' / 'artifacts'
                / ARTIFACT)
    found = sorted(artifact.glob('*.hwh'))
    return found[0] if found else None


HWH = _find_hwh()
pytestmark = pytest.mark.skipif(
    HWH is None or not HWH.is_file(),
    reason=f'no HWH for {ARTIFACT} (set MKIDGEN3_HWH to check another copy)')


class Design:
    """The parts of an HWH that pynq turns into ip_dict and hierarchy_dict."""

    def __init__(self, path):
        root = ElementTree.parse(path).getroot()
        self.cells = {}          # 'capture/axis2mm' -> {'type', 'parameters'}
        processor = None
        for module in root.iter('MODULE'):
            name = module.attrib['FULLNAME'].strip('/')
            self.cells[name] = {
                'type': module.attrib['VLNV'],
                'parameters': {p.attrib['NAME']: p.attrib.get('VALUE')
                               for p in module.iter('PARAMETER')},
            }
            if module.attrib['VLNV'].startswith('xilinx.com:ip:zynq_ultra_ps_e:'):
                processor = module
        assert processor is not None, 'no PS in the HWH'

        by_instance = {}
        for name in self.cells:
            by_instance.setdefault(name.replace('/', '_'), []).append(name)
        self.ip = {}             # register-mapped cells, as pynq's ip_dict
        self.memories = {}       # memory-mapped cells, as pynq's mem_dict
        for memrange in processor.iter('MEMRANGE'):
            names = by_instance.get(memrange.attrib['INSTANCE'], [])
            assert len(names) == 1, (memrange.attrib['INSTANCE'], names)
            target = (self.memories if memrange.attrib.get('MEMTYPE') == 'MEMORY'
                      else self.ip)
            target[names[0]] = self.cells[names[0]]
        self.hierarchies = self._hierarchies()

    def _hierarchies(self):
        """Same construction as pynq's HWH parser (init_hierarchy_dict)."""
        mapped = set(self.ip) | set(self.memories)
        names = {n.rpartition('/')[0] for n in mapped if '/' in n}
        while True:
            grown = names | {n.rpartition('/')[0] for n in names if '/' in n}
            if grown == names:
                break
            names = grown
        hierarchies = {n: dict(ip={}, hierarchies={}, memories={}, fullpath=n)
                       for n in names}
        for name, description in hierarchies.items():
            for kind, source in (('ip', self.ip), ('memories', self.memories),
                                 ('hierarchies', hierarchies)):
                for path, value in source.items():
                    parent, _, leaf = path.rpartition('/')
                    if parent == name:
                        description[kind][leaf] = value
        return hierarchies

    @property
    def vlnvs(self):
        return {cell['type'] for cell in self.cells.values()}


@pytest.fixture(scope='module')
def design():
    return Design(HWH)


# Cell -> the class pynq must hand back for it.
EXPECTED_IP_DRIVERS = {
    'capture/axis2mm': 'AXIS2MMIP',
    'capture/filter_iq_0': 'FilterIQ',
    'capture/filter_iq_1': 'FilterIQ',
    'capture/filter_phase_0': 'FilterPhase',
    'capture/iq_sweep_acc_0': 'IQSweepAccumulator',
    'capture/switchboard/axis_switch_0': 'AxisSwitch',
    'photon_pipe/phase/iq_transform_0': 'IQTransform',
    'photon_pipe/phasematch/reload/axi_fifo_mm_s_0': 'AxisFIFO',
    'photon_pipe/reschan/bin_to_res': 'BinToResIP',
    'pps_synchronization/pps_synchronizer_con_0': 'PPSSync',
    'trigger_subsystem_0': 'TriggerSubsystemV2',
}

# Register-mapped only in the builds with the RTL capture upsizer, which has a
# drop counter. Expected exactly when the design has a cell of that type.
RTL_ONLY_IP_DRIVERS = {
    'capture/switchboard/capture_upsizer_0': 'CaptureUpsizer',
}


# Register-mapped only in ETH_100G=1 overlays (qsfp-100gbe branch).
ETH_100G_IP_DRIVERS = {
    'capture/filter_loiq_0': 'FilterIQ',
    'eth_100g/cmac_usplus_0': 'CMAC100G',
    'eth_100g/eth_100g_udp_0': 'Eth100GUDP',
    'eth_100g/eth_capture_pkt_0': 'EthCapturePkt',
    'eth_100g/eth_photon_pkt_0': 'EthPhotonPkt',
    'eth_100g/eth_postage_pkt_0': 'EthPostagePkt',
    'iq_roi_select_0': 'IQROISelect',
}


def expected_ip_drivers(design):
    expected = dict(EXPECTED_IP_DRIVERS)
    if 'xilinx.com:module_ref:cap_upsizer:1.0' in design.vlnvs:
        expected.update(RTL_ONLY_IP_DRIVERS)
    if 'eth_100g' in design.hierarchies:
        expected.update(ETH_100G_IP_DRIVERS)
    return expected


def expected_hierarchy_drivers(design):
    expected = dict(EXPECTED_HIERARCHY_DRIVERS)
    if 'eth_100g' in design.hierarchies:
        expected['eth_100g'] = 'Eth100GHierarchy'
    return expected


# Hierarchy -> the driver whose checkhierarchy must claim it. Every other
# hierarchy in the design must be claimed by none.
EXPECTED_HIERARCHY_DRIVERS = {
    'capture': 'CaptureHierarchy',
    'dactable': 'DACTableURAM',
    'photon_pipe/phasematch': 'PhasematchDriver',
    'rfdc': 'RFDCHierarchy',
}

# Blocks that exist as an HLS core in the older supported builds and as an RTL
# module in the newer ones: the driver names both and a design holds one.
HLS_OR_RTL = [
    {'xilinx.com:module_ref:bin2res:1.0', 'mazinlab:mkidgen3:bin_to_res:1.36'},
    {'xilinx.com:module_ref:cap_filter_iq:1.0', 'mazinlab:mkidgen3:filter_iq:0.3'},
    {'xilinx.com:module_ref:cap_filter_phase:1.0', 'mazinlab:mkidgen3:filter_phase:0.6'},
    {'xilinx.com:module_ref:sweep_acc:1.0', 'mazinlab:mkidgen3:iq_sweep_acc:0.2'},
    {'xilinx.com:module_ref:trigger_subsystem:1.0', 'xilinx.com:module_ref:trigger_subsystem_100g:1.0'},
]
# The RTL upsizer has a drop counter. The HLS upsizer had no registers, so in
# the older builds no cell has this type.
RTL_ONLY = {'xilinx.com:module_ref:cap_upsizer:1.0'}

# Blocks present only on ETH_100G=1 overlays (qsfp-100gbe branch).
ETH_100G_ONLY = {
    'xilinx.com:ip:cmac_usplus:3.1',
    'xilinx.com:module_ref:eth_100g_udp:1.0',
    'xilinx.com:module_ref:iq_roi_select:1.0',
    'xilinx.com:module_ref:eth_photon_pkt:1.0',
    'xilinx.com:module_ref:eth_postage_pkt:1.0',
    'xilinx.com:module_ref:eth_capture_pkt:1.0',
}


def test_every_bindto_vlnv_is_a_cell_of_the_design(board, design):
    # Exact string comparison, as pynq does it: 'axis2mm: 1.0' with a stray
    # space, or 'MazinLab' against 'mazinlab', binds nothing.
    stale = sorted(set(board.pynq.ip_drivers) - design.vlnvs - set().union(*HLS_OR_RTL) - RTL_ONLY - ETH_100G_ONLY)
    assert not stale, f'bindto entries that match no cell in {HWH.name}: {stale}'
    # The HLS and RTL builds are both in use until the RTL ones have passed on
    # a board. A design holds exactly one of each pair.
    for pair in HLS_OR_RTL:
        assert len(pair & design.vlnvs) == 1, pair


def test_each_addressed_cell_gets_its_driver(board, design):
    # package_vlnvs is what `import mkidgen3` alone registers, which is all
    # the daemon does before it opens the overlay.
    for cell, expected in expected_ip_drivers(design).items():
        assert cell in design.ip, f'{cell} is not register-mapped in the HWH'
        vlnv = design.ip[cell]['type']
        driver = board.package_vlnvs.get(vlnv)
        assert driver is not None, (
            f'{cell} ({vlnv}) has no driver after `import mkidgen3`')
        assert driver.__name__ == expected, (cell, vlnv, driver.__name__)


def test_the_registered_vlnvs_are_exactly_these(board):
    # Independent of the HWH file being present: one entry per driver class,
    # nothing for hardware that is not in the supported build.
    assert {vlnv: driver.__name__
            for vlnv, driver in board.pynq.ip_drivers.items()} == {
        'MazinLab:mkidgen3:pps_synchronizer_control:0.3': 'PPSSync',
        'mazinlab:mkidgen3:bin_to_res:1.36': 'BinToResIP',
        'mazinlab:mkidgen3:filter_iq:0.3': 'FilterIQ',
        'mazinlab:mkidgen3:filter_phase:0.6': 'FilterPhase',
        'mazinlab:mkidgen3:iq_sweep_acc:0.2': 'IQSweepAccumulator',
        'xilinx.com:ip:axi_fifo_mm_s:4.3': 'AxisFIFO',
        'xilinx.com:ip:axis_switch:1.1': 'AxisSwitch',
        'xilinx.com:ip:cmac_usplus:3.1': 'CMAC100G',
        'xilinx.com:module_ref:axis2mm:1.0': 'AXIS2MMIP',
        'xilinx.com:module_ref:bin2res:1.0': 'BinToResIP',
        'xilinx.com:module_ref:cap_filter_iq:1.0': 'FilterIQ',
        'xilinx.com:module_ref:cap_filter_phase:1.0': 'FilterPhase',
        'xilinx.com:module_ref:cap_upsizer:1.0': 'CaptureUpsizer',
        'xilinx.com:module_ref:eth_100g_udp:1.0': 'Eth100GUDP',
        'xilinx.com:module_ref:eth_capture_pkt:1.0': 'EthCapturePkt',
        'xilinx.com:module_ref:eth_photon_pkt:1.0': 'EthPhotonPkt',
        'xilinx.com:module_ref:eth_postage_pkt:1.0': 'EthPostagePkt',
        'xilinx.com:module_ref:iq_roi_select:1.0': 'IQROISelect',
        'xilinx.com:module_ref:iq_transform:1.0': 'IQTransform',
        'xilinx.com:module_ref:sweep_acc:1.0': 'IQSweepAccumulator',
        'xilinx.com:module_ref:trigger_subsystem:1.0': 'TriggerSubsystemV2',
        'xilinx.com:module_ref:trigger_subsystem_100g:1.0': 'TriggerSubsystemV2',
    }
    assert board.package_vlnvs == board.pynq.ip_drivers
    assert [driver.__name__ for driver in board.pynq.hierarchy_drivers] == [
        'CaptureHierarchy', 'DACTableURAM', 'PhasematchDriver', 'RFDCHierarchy', 'Eth100GHierarchy']


def test_no_driver_binds_a_cell_it_was_not_written_for(board, design):
    bound = {cell for cell, description in design.ip.items()
             if description['type'] in board.pynq.ip_drivers}
    assert bound == set(expected_ip_drivers(design))


def test_hierarchy_drivers_claim_exactly_their_hierarchies(board, design):
    claimed = {}
    for name, description in design.hierarchies.items():
        # pynq takes the first registered driver that accepts the hierarchy.
        takers = [driver.__name__ for driver in board.package_hierarchies
                  if driver.checkhierarchy(description)]
        if takers:
            claimed[name] = takers
    assert claimed == {name: [driver] for name, driver
                       in expected_hierarchy_drivers(design).items()}


# Paths the library reaches by attribute or by name, with where it does so.
HARD_CODED_REGISTER_CELLS = {
    'capture/axis2mm': 'CaptureHierarchy.axis2mm',
    'capture/switchboard/axis_switch_0': 'CaptureHierarchy.switch',
    'capture/filter_iq_0': "CaptureHierarchy.filter_iq['rawiq']",
    'capture/filter_iq_1': "CaptureHierarchy.filter_iq['ddciq']",
    'capture/filter_phase_0': "CaptureHierarchy.filter_phase['filtphase']",
    'capture/iq_sweep_acc_0': 'CaptureHierarchy.capture_sweep_sums',
    'photon_pipe/phasematch/reload/axi_fifo_mm_s_0': 'PhasematchDriver.fifo',
    'photon_pipe/reschan/bin_to_res': 'overlay_helpers.set_channels',
    'rfdc/usp_rf_data_converter_0': 'RFDCHierarchy.rfdc',
    'Clocktree/RF_CLKGEN': 'rfdc.reset_clockwizard',
}
HARD_CODED_MEMORIES = {
    'capture/ddr4_0': 'CaptureHierarchy._allocate (PL DDR4 window)',
    'dactable/axi_bram_ctrl_0': 'DACTableURAM.replay',
    'photon_pipe/reschan/axi_bram_ctrl_0': 'quirks.Overlay.do_threepart_ddc',
}


def test_hard_coded_paths_exist(design):
    is_eth_100g = 'eth_100g' in design.hierarchies
    for cell, user in HARD_CODED_REGISTER_CELLS.items():
        assert cell in design.ip, f'{cell} (used by {user}) is not in the HWH'
    for cell, user in HARD_CODED_MEMORIES.items():
        if is_eth_100g and cell == 'capture/ddr4_0':
            assert cell not in design.memories, 'PL DDR4 must be absent in ETH_100G=1 builds'
            continue
        assert cell in design.memories, (
            f'{cell} (used by {user}) is not a mapped memory in the HWH')


def test_capture_hierarchy_children_are_where_the_driver_looks(design):
    is_eth_100g = 'eth_100g' in design.hierarchies
    capture = design.hierarchies['capture']
    expected_ips = {'axis2mm', 'filter_iq_0', 'filter_iq_1', 'filter_phase_0',
                    'iq_sweep_acc_0'}
    if is_eth_100g:
        expected_ips.add('filter_loiq_0')
    assert expected_ips <= set(capture['ip'])
    assert 'filter_iq_2' not in capture['ip']
    assert 'filter_phase_1' not in capture['ip']
    assert set(capture['hierarchies']) == {'switchboard'}
    assert 'axis_switch_0' in capture['hierarchies']['switchboard']['ip']
    if is_eth_100g:
        assert 'ddr4_0' not in capture['memories']
    else:
        assert 'ddr4_0' in capture['memories']


def test_threepart_ddc_quirk_finds_one_bram(design):
    # quirks.Overlay keys the DDC on a memory whose name contains both
    # 'reschan' and 'axi_bram_ctrl', and names the result ddccontrol_<n>.
    matches = [name for name in design.memories
               if 'reschan' in name and 'axi_bram_ctrl' in name]
    assert matches == ['photon_pipe/reschan/axi_bram_ctrl_0']


def test_interrupt_controller_is_at_the_top_level(design):
    # quirks.Overlay.interrupt_mangled only acts on a nested axi_intc.
    controllers = [name for name in design.ip if 'axi_intc' in name]
    assert controllers == ['axi_intc_0']


def test_fft_gain_gpio_is_present(board, design):
    fftgain = board.module('mkidgen3.drivers.fftgain')
    overlay = SimpleNamespace(ip_dict=design.ip)
    assert fftgain._GPIO_IP_PATH in design.ip
    assert fftgain.FFTGainControl.present(overlay)
    # the only GPIO with this shape, so nothing else can be mistaken for it
    same_shape = [name for name, cell in design.ip.items()
                  if cell['type'].startswith('xilinx.com:ip:axi_gpio:')
                  and cell['parameters'].get('C_IS_DUAL') == '1'
                  and cell['parameters'].get('C_GPIO_WIDTH') == '9']
    assert same_shape == [fftgain._GPIO_IP_PATH]


def test_matched_filter_geometry(board, design):
    recordfmt = board.module('mkidgen3.recordfmt')
    description = dict(design.hierarchies['photon_pipe/phasematch'])
    description['overlay'] = SimpleNamespace(
        bitfile_name=str(HWH.with_suffix('.bit')))
    taps = recordfmt.fir_taps_from_description(description)
    assert taps == (30, 30, 15, 15)
    assert recordfmt.fir_taps_by_quadrature(taps) == {'th2': 30, 'd2': 15}
    lanes = {design.cells[f'photon_pipe/phasematch/matched_filter_512x{t}']
             ['parameters']['Coefficient_Width'] for t in range(4)}
    assert lanes == {str(recordfmt.FIR_COEFF_BITS)}
    fifo = design.cells['photon_pipe/phasematch/reload/axi_fifo_mm_s_0']
    assert fifo['parameters']['C_TX_FIFO_DEPTH'] == '1024'
    for tdest in range(4):
        parameters = design.cells[
            f'photon_pipe/phasematch/matched_filter_512x{tdest}']['parameters']
        assert parameters['Coefficient_Sets'] == str(recordfmt.FIR_SETS)
        assert parameters['Coefficient_Fractional_Bits'] == '0'
