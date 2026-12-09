"""mkidgen3.registers fields against a stand-in pynq register.

A single-bit field was written with ``getmask(32) ^ (1 < sl)``: a comparison
where a shift belongs. For bit 2 and above that cleared bit 0 of the register
and left the field's own bit alone, so the field could be set and never
cleared. For bits 0 and 1 nothing was cleared at all.
"""
import pytest

from mkidgen3 import registers


class Reg:
    """A pynq Register stand-in: reg[:] reads, reg[:] = v writes."""

    width = 32

    def __init__(self, value=0):
        self.value = value

    def __getitem__(self, key):
        return self.value

    def __setitem__(self, key, value):
        self.value = int(value)


class Block:
    def __init__(self, value=0):
        self.raw = Reg(value)

    @registers.register
    def word(self):
        return self.raw

    bit0 = registers.field_bool(0, word)
    bit1 = registers.field_bool(1, word)
    bit2 = registers.field_bool(2, word)
    bit19 = registers.field_bool(19, word)
    bit31 = registers.field_bool(31, word)
    nibble = registers.field(slice(8, 12), word)
    wide = registers.field(slice(12, 28), word)


@pytest.mark.parametrize('bit', (0, 1, 2, 19, 31))
def test_single_bit_field_clears_and_leaves_the_other_bits(bit):
    block = Block(0xFFFFFFFF)
    setattr(block, f'bit{bit}', False)
    assert block.raw.value == 0xFFFFFFFF ^ (1 << bit)
    assert getattr(block, f'bit{bit}') is False
    setattr(block, f'bit{bit}', True)
    assert block.raw.value == 0xFFFFFFFF


@pytest.mark.parametrize('bit', (0, 1, 2, 19, 31))
def test_single_bit_field_sets_and_leaves_the_other_bits(bit):
    block = Block(0)
    setattr(block, f'bit{bit}', True)
    assert block.raw.value == 1 << bit
    assert getattr(block, f'bit{bit}') is True
    setattr(block, f'bit{bit}', False)
    assert block.raw.value == 0


def test_setting_a_high_bit_does_not_clear_bit_zero():
    block = Block(0x1)
    block.bit19 = True
    assert block.raw.value == (1 << 19) | 0x1


@pytest.mark.parametrize('background', (0, 0xFFFFFFFF, 0xA5A5A5A5))
def test_multi_bit_fields_set_and_clear(background):
    block = Block(background)
    block.nibble = 0xA
    assert block.nibble == 0xA
    assert block.raw.value == (background & ~0xF00) | 0xA00
    block.nibble = 0
    assert block.nibble == 0
    assert block.raw.value == background & ~0xF00

    block.wide = 0xBEEF
    assert block.wide == 0xBEEF
    assert block.raw.value == (background & ~0xF00 & ~0x0FFFF000) | (0xBEEF << 12)
    block.wide = 0
    assert block.raw.value == background & ~0xF00 & ~0x0FFFF000
