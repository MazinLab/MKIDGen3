"""Off-hardware tests for the trigger loss accounting properties.

The register layout must match Trigger.DropCounters and Trigger.QueueStatus in
Gen3builds rtl/mkidaranth (commit 74dee8b): DropCounters at words 20-23,
QueueStatus at word 24 of the s_axi_ctrl bank.
"""
from mkidgen3.drivers.triggerv2 import TriggerSubsystemV2


class _FakeBank:
    """Stands in for the MMIO bank: `words` maps word offset to value."""

    def __init__(self, words):
        self.words = dict(words)
        self.reads = []

    def read(self, offset):
        assert offset % 4 == 0
        self.reads.append(offset // 4)
        return self.words.get(offset // 4, 0)


def _driver(words):
    bank = _FakeBank(words)
    drv = object.__new__(TriggerSubsystemV2)   # no pynq, no overlay
    drv.read = bank.read
    return drv, bank


def test_feature_absent_on_older_bitstream():
    drv, bank = _driver({16: 0x0000a203})       # RecordVersion only, as before eventq64
    assert drv.has_drop_counters is False
    assert drv.drop_counters is None
    assert drv.queue_status is None
    assert bank.reads == [24]                   # one detection read, then nothing


def test_detection_is_cached():
    drv, bank = _driver({24: 0x40})
    assert drv.has_drop_counters is True
    assert drv.has_drop_counters is True
    assert bank.reads == [24]


def test_drop_counters_fields_and_read_order():
    drv, bank = _driver({20: 7, 21: 0xffff_fffe, 22: 3, 23: 0x1234_5678, 24: 0x40})
    assert drv.drop_counters == dict(queue=(7, 0xffff_fffe), output=(3, 0x1234_5678))
    # Word 20 must be read first: that read latches the other three.
    assert bank.reads[-4:] == [20, 21, 22, 23]


def test_queue_status_fields():
    drv, _ = _driver({24: 0x40 | (65 << 8) | (9 << 16)})
    assert drv.queue_status == dict(depth=64, high_water=(65, 9))


# --- register table ---------------------------------------------------------

def test_register_table_is_public_and_the_private_name_is_an_alias():
    from mkidgen3.drivers import triggerv2
    assert triggerv2._Reg is triggerv2.TriggerRegisters
    assert triggerv2.TriggerRegisters.DMA_DEBUG == 8


def test_register_offsets_match_the_gateware_csr_map():
    """Word offsets against rtl/mkidaranth/integration.v.json, if present."""
    import json
    from pathlib import Path

    import pytest

    from mkidgen3.drivers.triggerv2 import TriggerRegisters as R

    path = (Path(__file__).resolve().parents[2] / 'Gen3builds' / 'rtl'
            / 'mkidaranth' / 'integration.v.json')
    if not path.is_file():
        pytest.skip(f'{path} not available')
    start = {'/'.join(part[0] for part in entry['path']): entry['start']
             for entry in json.loads(path.read_text())}
    assert start['Trigger/ChunkSampler'] == R.CHUNK_SAMPLER
    assert start['Trigger/TriggerControl'] == R.TRIGGER_CONTROL
    assert start['Trigger/PostageControl'] == R.POSTAGE_CONTROL
    assert start['Trigger/ValveControl'] == R.VALVE_CONTROL
    assert start['Trigger/ValveStatus'] == R.VALVE_STATUS
    assert start['Trigger/InterruptStatus'] == R.INTERRUPT_STATUS
    assert start['Trigger/InterruptEnable'] == R.INTERRUPT_ENABLE
    assert start['Trigger/BaselineControl'] == R.BASELINE_CONTROL
    assert start['Trigger/BaselineHoldoff'] == R.BASELINE_HOLDOFF
    assert start['Trigger/BaselineRead'] == R.BASELINE_READ
    assert start['Trigger/BaselineValue'] == R.BASELINE_VALUE
    assert start['Trigger/RecordVersion'] == R.RECORD_VERSION
    assert start['Trigger/DropCounters'] == R.DROP_COUNTERS
    assert start['Trigger/QueueStatus'] == R.QUEUE_STATUS
    for bank, base in (('TriggerDMA', R.TRIG_DMA), ('PostageDMA', R.POSTAGE_DMA)):
        assert start[f'{bank}/AddressFIFO'] == base + R.DMA_ADDRESS_FIFO
        assert start[f'{bank}/DMAControl'] == base + R.DMA_CONTROL
        assert start[f'{bank}/InputFIFO'] == base + R.DMA_INPUT_FIFO
        assert start[f'{bank}/Debug'] == base + R.DMA_DEBUG
