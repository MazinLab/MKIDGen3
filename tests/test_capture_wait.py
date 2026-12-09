"""CaptureHierarchy.wait with a timeout (stand-in pynq, see capturefakes).

wait() polled axis2mm.complete, or blocked on the interrupt event, with no
way out: a capture that never completes held the caller for good. The
timeout is optional and None keeps that behaviour.
"""
import threading

import pytest

from capturefakes import make_capture

BUSY = 1 << 31
COMPLETE = 1 << 29


def test_polling_wait_raises_when_the_capture_does_not_complete(
        board, monkeypatch):
    capture, fakes = make_capture(board, monkeypatch)
    fakes.axis2mm.reg0 = BUSY
    with pytest.raises(TimeoutError, match='did not complete in 0.02 s'):
        capture.wait(timeout=0.02)
    assert fakes.axis2mm.reg0 == BUSY            # nothing aborted or cleared


def test_polling_wait_returns_when_the_capture_completes_in_time(
        board, monkeypatch):
    capture, fakes = make_capture(board, monkeypatch)
    module = board.module('mkidgen3.drivers.capture')
    fakes.axis2mm.reg0 = BUSY
    sleeps = []

    def complete_on_third_poll(seconds):
        sleeps.append(seconds)
        if len(sleeps) == 3:
            fakes.axis2mm.reg0 = COMPLETE

    monkeypatch.setattr(module.time, 'sleep', complete_on_third_poll)
    capture.wait(duration=5, timeout=30)
    assert sleeps == [5 / 5000] * 3


def test_wait_without_a_timeout_is_unchanged(board, monkeypatch):
    capture, fakes = make_capture(board, monkeypatch)
    fakes.axis2mm.reg0 = COMPLETE
    capture.wait()
    capture.wait(duration=1, interrupt=False)
    capture.wait(timeout=None)


def test_interrupt_wait_raises_when_the_interrupt_never_fires(
        board, monkeypatch):
    capture, fakes = make_capture(board, monkeypatch)
    with pytest.raises(TimeoutError, match='did not complete in 0.02 s'):
        capture.wait(interrupt=True, timeout=0.02)


@pytest.mark.parametrize('timeout', (None, 5))
def test_interrupt_wait_returns_when_the_interrupt_has_fired(
        board, monkeypatch, timeout):
    capture, fakes = make_capture(board, monkeypatch)
    module = board.module('mkidgen3.drivers.capture')
    fired = threading.Event()
    fired.set()
    monkeypatch.setattr(module.ThreadedPLInterruptManager, 'get_monitor',
                        staticmethod(lambda name, id=None: (None, fired)))
    capture.wait(interrupt=True, timeout=timeout)
