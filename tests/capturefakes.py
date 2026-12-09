"""A CaptureHierarchy wired to register models (stand-in pynq, see boardstubs).

``make_capture(board)`` builds the real CaptureHierarchy from a description
whose children are fakes: an axis2mm model that completes a transfer the
moment it is started and can fill the armed buffer, a recording switch,
real FilterIQ/FilterPhase objects on fake register files, and a recording
sweep accumulator.
"""
import threading
from types import SimpleNamespace

import numpy as np

PL_DDR_BASE = 0x5_0000_0000
PL_DDR_SIZE = 1 << 32


class Axis2mmModel:
    """Register model behind the real _AXIS2MM mixin.

    A start completes immediately. ``fill`` (if set) is called as
    fill(buffer, nbytes) with the buffer armed for that transfer, so a test
    can put the bytes the DMA would have written there.
    """

    def __init__(self, pynq):
        self._pynq = pynq
        self.reg0 = 0
        self.address = 0
        self.length = 0
        self.starts = []          # (address, nbytes) per start
        self.fill = None
        self.complete_on_start = True
        self._interrupts = {'o_int': {'fullpath': 'capture/axis2mm/o_int'}}

    def read(self, offset=0):
        if offset == 0x00:
            return self.reg0
        if offset == 0x10:
            return self.address & 0xffffffff
        if offset == 0x14:
            return self.address >> 32
        if offset == 0x18:
            return self.length
        raise AssertionError(f'unexpected axis2mm read at {offset:#x}')

    def write(self, offset, value):
        if offset == 0x10:
            self.address = int.from_bytes(value, 'little')
        elif offset == 0x18:
            self.length = int(value)
        elif offset == 0x00:
            if value & 0x80000000:
                self.starts.append((self.address, self.length))
                if self.fill is not None:
                    self.fill(self._pynq.allocations[-1], self.length)
                if self.complete_on_start:
                    self.address += self.length
                    self.reg0 = 1 << 29          # r_complete
                else:
                    self.reg0 = 1 << 31          # r_busy
            elif value == 0x26000000:            # abort
                self.reg0 = 1 << 30              # r_err, quiet
            elif value == 0x40000000:            # clear_error
                self.reg0 = 0
            else:
                raise AssertionError(f'unexpected control write {value:#x}')
        else:
            raise AssertionError(f'unexpected axis2mm write at {offset:#x}')


class RecordingSwitch:
    def __init__(self):
        self.routes = []

    def set_driver(self, slave=0, master=0, disable=False, commit=True):
        self.routes.append(slave)


class RecordingAccumulator:
    def __init__(self):
        self.calls = []           # (n_frames, discard_frames) per start

    def start_point(self, n_frames, discard_frames=1):
        self.calls.append((int(n_frames), int(discard_frames)))

    @property
    def status(self):
        return dict(start=False, done=True, idle=True, ready=False)


class _InterruptManager:
    @staticmethod
    def get_monitor(name, id=None):
        return None, threading.Event()

    @staticmethod
    def get_status(name):
        return {}


def make_capture(board, monkeypatch, **overrides):
    """(capture hierarchy, namespace of its fakes)."""
    module = board.module('mkidgen3.drivers.capture')
    monkeypatch.setattr(module, 'ThreadedPLInterruptManager', _InterruptManager)

    class Axis2mm(module._AXIS2MM, Axis2mmModel):
        pass

    fakes = SimpleNamespace(
        axis2mm=Axis2mm(board.pynq),
        switch=RecordingSwitch(),
        filter_iq_0=module.FilterIQ(None),
        filter_iq_1=module.FilterIQ(None),
        filter_phase_0=module.FilterPhase(None),
        acc=RecordingAccumulator(),
        ddr4_0=SimpleNamespace(base_address=PL_DDR_BASE, size=PL_DDR_SIZE),
    )
    children = {
        'axis2mm': fakes.axis2mm,
        'switchboard': SimpleNamespace(axis_switch_0=fakes.switch),
        'filter_iq_0': fakes.filter_iq_0,
        'filter_iq_1': fakes.filter_iq_1,
        'filter_phase_0': fakes.filter_phase_0,
        'iq_sweep_acc_0': fakes.acc,
        'ddr4_0': fakes.ddr4_0,
    }
    children.update(overrides)
    description = {
        'fullpath': 'capture',
        'ip': {
            'axis2mm': {'type': 'xilinx.com:module_ref:axis2mm:1.0'},
            'filter_iq_0': {'type': 'mazinlab:mkidgen3:filter_iq:0.3'},
            'filter_iq_1': {'type': 'mazinlab:mkidgen3:filter_iq:0.3'},
            'filter_phase_0': {'type': 'mazinlab:mkidgen3:filter_phase:0.6'},
            'iq_sweep_acc_0': {'type': 'mazinlab:mkidgen3:iq_sweep_acc:0.2'},
        },
        'fakes': children,
    }
    assert module.CaptureHierarchy.checkhierarchy(description)
    capture = module.CaptureHierarchy(description)
    return capture, fakes
