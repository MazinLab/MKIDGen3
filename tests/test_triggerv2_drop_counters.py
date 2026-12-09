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
