import numpy as np
import pynq.buffer as buffer
from pynq import allocate, DefaultIP, DefaultHierarchy
import time
import asyncio
import threading
from logging import getLogger
from typing import Iterable

from ..mkidpynq import N_IQ_GROUPS, MAX_CAP_RAM_BYTES, PL_DDR4_ADDR, \
    flush_transfer, arm_fault, \
    CaptureBufferRelease, check_description_for  # config, overlay details
from ..system_parameters import N_CHANNELS, N_IQ_GROUPS, N_PHASE_GROUPS, channel_to_iqgroup, channel_to_phasegroup, iqgroup_to_channel, phasegroup_to_channel, ADC_INPUT_WARN
from ..util import ps_ram_sane, format_bytes
from ..interrupts import ThreadedPLInterruptManager
from ..recordfmt import (PHASE_PAIR_GROUP_BYTES, decode_phase_pairs,
                         phase_pair_channels)
from .sweepacc import MIN_DISCARD_FRAMES, clamp_discard_frames


class _PLDDRBuffer(np.ndarray):
    """A capture buffer carved from the PL DDR4 window by ``_PLDDRPool``.

    Exists because zocl on this image ignores the bank index (bead dqyi,
    2026-08-12): pynq's ``allocate(target=ddr4_0)`` lands in PS CMA, which
    the capture master cannot reach. Quacks like PynqBuffer where the
    capture paths care: ``device_address``, ``nbytes``, ``invalidate`` and
    ``flush`` (no-ops -- the /dev/mem mapping is non-cacheable, so CPU and
    MIG are always coherent), ``freebuffer``. Only the object the pool
    returned frees its span; views share data but never the reservation.
    """

    def __array_finalize__(self, obj):
        if obj is not None:
            self.device_address = getattr(obj, 'device_address', None)
            self._pool = getattr(obj, '_pool', None)
            self._offset = getattr(obj, '_offset', None)
            self._is_pool_base = False

    def invalidate(self):
        pass

    def flush(self):
        pass

    def freebuffer(self):
        if getattr(self, '_is_pool_base', False):
            self._is_pool_base = False
            self._pool.free(self._offset)

    def __del__(self):
        try:
            self.freebuffer()
        except Exception:
            pass


class _PLDDRPool:
    """First-fit span allocator over the PL DDR4 window via /dev/mem.

    zocl (5.15.19-xilinx-v2022.1) hands back PS-CMA BOs whatever bank index
    it is asked for, so target= allocation cannot be trusted to produce
    PL-DDR addresses. This pool hands out spans of the window directly:
    ``device_address = base + offset``, data access through ``pynq.MMIO``
    over the window -- how pynq 2.x did PL DRAM. The mapping is lazy, and
    the normal capture flow never CPU-touches a span before the DMA that
    fills it completes, so a dead MIG fails visibly at the DMA instead of
    hanging a PS access.

    Every span is freed individually; when all are freed the pool is empty
    and allocation restarts from the base, so long sessions cannot creep
    toward exhaustion. Genuine exhaustion raises rather than wrapping onto
    live spans.
    """

    ALIGN = 4096

    def __init__(self, base, size):
        self._base = int(base)
        self._size = int(size)
        self._mmio = None
        self._spans = {}   # offset -> reserved bytes

    def _bytes(self):
        if self._mmio is None:
            from pynq import MMIO
            self._mmio = MMIO(self._base, self._size)
        return self._mmio.array.view(np.uint8)

    def allocate(self, shape, dtype):
        dtype = np.dtype(dtype)
        if not isinstance(shape, (tuple, list)):
            shape = (shape,)
        shape = tuple(int(s) for s in shape)
        nbytes = int(np.prod(shape, dtype=np.int64)) * dtype.itemsize
        if nbytes <= 0:
            raise ValueError(f'refusing a {nbytes} B allocation')
        offset = self._reserve(nbytes)
        view = self._bytes()[offset:offset + nbytes].view(dtype).reshape(shape)
        buf = view.view(_PLDDRBuffer)
        buf.device_address = self._base + offset
        buf._pool = self
        buf._offset = offset
        buf._is_pool_base = True
        return buf

    def _reserve(self, nbytes):
        want = -(-int(nbytes) // self.ALIGN) * self.ALIGN
        cursor = 0
        for offset in sorted(self._spans):
            if offset - cursor >= want:
                break
            cursor = offset + self._spans[offset]
        if cursor + want > self._size:
            live = sum(self._spans.values())
            raise RuntimeError(
                f'PL DDR4 window exhausted: {want} B requested with {live} B '
                f'live in {len(self._spans)} spans of the {self._size} B '
                'window. Leaked capture buffers, not a bigger window, are '
                'the likely cause.')
        self._spans[cursor] = want
        return cursor

    def free(self, offset):
        self._spans.pop(offset, None)


class FilterIQ(DefaultIP):
    """
    """
    # The RTL block and the HLS block it replaced have the same register map.
    bindto = ['xilinx.com:module_ref:cap_filter_iq:1.0', 'mazinlab:mkidgen3:filter_iq:0.3']
    ADDR_KEEP = 0x10  # 8 words
    ADDR_LASTGRP = 0x34  # 8 bits

    def __init__(self, description):
        super().__init__(description=description)

    @property
    def n_kept(self):
        """ Return the number of groups being preserved"""
        return len(self.keep)

    @property
    def keep(self):
        """
        Get the IQ groups that are being preserved. Returns an iterable of resonator channel group numbers (0-255).

        e.g. i in keep => resonator channels i*8 ... i*8+7 are preserved
        """
        ret = []
        for i in range(8):
            k = self.read(self.ADDR_KEEP + 0x4 * i)
            ret += [j + 32 * i for j in range(32) if k & (1 << j)]
        return ret

    def keep_channels(self, channels):
        """Like keep= but assume channels"""
        self.keep = channel_to_iqgroup(channels)

    @keep.setter
    def keep(self, groups: Iterable):
        """
        Tell the block to preserve IQ groups. Set to an iterable of resonator channel IQ group numbers (0-255). If
        iterable contains values > 255 it is assumed numbers indicate resonator channels and the necessary groups
        will be computed. 'all' may be used as a shortcut.

        IQs are processed in 256 groups of 8, so to capture the IQ values of resonator channels 0, 37,
        and 2047 groups must be set to either 'all' or should
        include e.g. (0, 4, 255). Note that this will cause IQs for channels 0-7, 32-39, and 2040-2047 to be captured.

        len(groups) must be a multiple of 2
        """

        # Determine keep, keep a group if all or if the group number is in groups
        keep = np.zeros(8, dtype=np.uint32)
        if isinstance(groups, str):
            if groups.lower() != 'all':
                raise ValueError("The only legal string for keep is 'all'")
            keep += 0xFFFFFFFF
            last = N_IQ_GROUPS-1
        else:
            groups = set(groups)

            if len(groups) % 2:
                groups.add(set(range(256)).difference(groups).pop())
            last = int(max(groups))
            if max(groups) > N_IQ_GROUPS-1 or min(groups) < 0:
                raise ValueError(f'Groups must be in range 0-{N_IQ_GROUPS-1}')

            for g in groups:
                i = g // 32  # (0-7)
                keep[i] |= (1 << (g % 32))  # set the correct bit

        for i, k in enumerate(keep):
            self.write(self.ADDR_KEEP + 0x4 * i, int(k))
        self.write(self.ADDR_LASTGRP, last)


class FilterPhase(DefaultIP):
    # The RTL block and the HLS block it replaced have the same register map.
    bindto = ['xilinx.com:module_ref:cap_filter_phase:1.0', 'mazinlab:mkidgen3:filter_phase:0.6']
    ADDR_KEEP = 0x10  # 4 words
    ADDR_LASTGRP = 0x24  # 7 bits

    def __init__(self, description):
        super().__init__(description=description)

    @property
    def n_kept(self):
        """ Return the number of groups being preserved"""
        return len(self.keep)

    @property
    def keep(self):
        """
        Get the phase groups that are being preserved. Returns an iterable of resonator channel group numbers (0-127).

        e.g. i in keep => resonator channels i*16 ... i*16+15 are preserved
        """
        ret = []
        for i in range(4):
            k = self.read(self.ADDR_KEEP + 0x4 * i)
            ret += [j + 32 * i for j in range(32) if k & (1 << j)]
        return ret

    def keep_channels(self, channels):
        """Like keep= but assume channels"""
        self.keep = channel_to_phasegroup(channels)

    @keep.setter
    def keep(self, groups):
        """
        Tell the block to preserve phase groups. Set to an iterable of resonator channel phase group numbers
        (0-127); use keep_channels to give channels instead. 'all' may be used as a shortcut.

        Phases are captured in 128 groups of 16, so to capture the values of resonator channels 0, 37,
        and 2047 groups must be set to either 'all' or should
        include (0, 2, 127). Note that this will cause phases for channels 0-15, 32-47, and 2032-2047 to be captured.

        An odd number of groups is padded to even with the lowest group not asked for, as it always has been;
        read .keep back for the set actually kept.
        """

        # Determine keep, keep a group if all or if the group number is in groups
        keep = np.zeros(4, dtype=np.uint32)
        if isinstance(groups, str):
            if groups.lower() != 'all':
                raise ValueError("The only legal string for keep is 'all'")
            keep += 0xFFFFFFFF
            last = N_PHASE_GROUPS-1
        else:
            # Any iterable, not only a set (a list used to fail on .add).
            groups = set(int(g) for g in groups)
            if not groups or max(groups) > N_PHASE_GROUPS-1 or min(groups) < 0:
                raise ValueError(f'Groups must be in range 0-{N_PHASE_GROUPS-1}')
            if len(groups) % 2:
                # Pad from the groups that exist. This drew from range(512),
                # four times the 128 groups there are, so the pad could be a
                # group the range check then rejected.
                groups.add(min(set(range(N_PHASE_GROUPS)) - groups))
            last = int(max(groups))

            for g in groups:
                i = g // 32  # (0-7)
                keep[i] |= (1 << (g % 32))  # set the correct bit

        for i, k in enumerate(keep):
            self.write(self.ADDR_KEEP + 0x4 * i, int(k))
        self.write(self.ADDR_LASTGRP, last)


class CaptureNotSupported(RuntimeError):
    """The capture tap that was asked for does not exist.

    Raised instead of KeyError or AttributeError so a daemon can map it to
    `unsupported`.
    """


class CaptureOverrun(OSError):
    """A capture completed but beats were dropped on the way to the DMA.

    The transfer has the requested length and is well framed, so nothing
    else distinguishes it from a good one: every sample after a dropped beat
    sits at the wrong channel and time. `dropped` is the number of 512 bit
    beats lost and `tap` the capture source.
    """

    def __init__(self, what, dropped, tap):
        self.dropped = dropped
        self.tap = tap
        super().__init__(
            f'{what} from {tap!r} lost {dropped} 512 bit beat(s) between the capture '
            'switch and the DMA (the DMA could not keep up); the data after the '
            'first lost beat is shifted and must not be used.')


class CaptureUpsizer(DefaultIP):
    """Drop counter of the RTL capture upsizer (capture/switchboard/capture_upsizer_0).

    The upsizer is the only place a capture beat can be lost: it takes every
    beat the switch sends and drops whole 512 bit output beats when the DMA
    holds it off. Builds with the HLS upsizer have no such register and no
    such cell in their register map.
    """
    bindto = ['xilinx.com:module_ref:cap_upsizer:1.0']
    ADDR_DROPPED = 0x00  # read: beats dropped, stops at 2**32-1; any write clears
    ADDR_TEST_DROP = 0x04  # bench hook: write N to discard N beats; reads what is left
    MAX_TEST_DROP = 0xffff

    def __init__(self, description):
        super().__init__(description=description)

    @property
    def dropped(self):
        """512 bit beats dropped since the last clear."""
        return self.read(self.ADDR_DROPPED)

    def clear_dropped(self):
        self.write(self.ADDR_DROPPED, 0)

    def force_drop(self, n):
        """Bench hook: make the upsizer discard its next n 512 bit beats.

        Nothing on a board can hold the capture DMA off long enough to lose a
        beat, so this is the only way to see `dropped` count and
        CaptureOverrun raised on hardware. Each discarded beat is counted in
        `dropped`. Beats that end a packet are never taken, so packets keep
        their TLAST and the DMA stays framed.

        The upsizer does not know whether a capture is armed. It starts
        discarding with the first beat after this write, and the capture
        sources run all the time, so:

          * call it AFTER arming (capture(..., wait=False), then force_drop,
            then wait), because arming clears `dropped` and beats discarded
            before the arm are not missing from the capture;
          * the capture must still be running n beats after the write. At a
            full rate tap that is n * 2 clocks of 512 MHz, far shorter than
            the write itself takes, so any capture of a few milliseconds
            will do;
          * whatever is left when the capture ends stays pending and comes
            out of the stream that follows, armed or not. `force_drop(0)`
            cancels it, and `test_drop_pending` reads it.

        n is at most 65535. Builds before the one that added this register
        (the tablepack build and earlier) ignore the write: `dropped` stays
        0 and `test_drop_pending` reads 0.
        """
        n = int(n)
        if not 0 <= n <= self.MAX_TEST_DROP:
            raise ValueError(f'n must be in [0, {self.MAX_TEST_DROP}], got {n}')
        self.write(self.ADDR_TEST_DROP, n)

    @property
    def test_drop_pending(self):
        """Beats the bench hook has still to discard (0 when it is idle)."""
        return self.read(self.ADDR_TEST_DROP) & self.MAX_TEST_DROP


class CaptureHierarchy(DefaultHierarchy):
    """
    Capture hierarchy of the BxBChan stage-2 build.

    Five sources feed the capture switch. The tap names are the keys callers
    use; the number is the switch input.

    0: 'adc': ADC samples
    1: 'rawiq': filter_iq_0, the output of bin_to_res (OPFB bins before the DDC)
    2: 'ddciq': filter_iq_1, the output of the DDC before the lowpass
    3: 'filtphase': filter_phase_0, the paired TH2/D2 phase tap ahead of the
       matched filters (see capture_phase_pairs)
    4: 'iqsweep': the iq_sweep_acc_0 result stream

    Capture buffers live in PL DDR4 (capture/ddr4_0), the only memory the
    capture master decodes.
    """
    IQ_MAP = {'rawiq': 0, 'ddciq': 1}  #tap name MUST include 'iq' and shall not include 'phase'
    PHASE_MAP = {'filtphase': 0} #tap name MUST include 'phase' and shall not include 'iq'
    SOURCE_MAP = dict(adc=0, rawiq=1, ddciq=2, filtphase=3, iqsweep=4)
    USE_CACHEABLE_BUFFERS = True

    def __init__(self, description):
        super().__init__(description)
        self.switch = self.switchboard.axis_switch_0
        # None on builds with the HLS upsizer, which has no registers.
        self.upsizer = getattr(self.switchboard, 'capture_upsizer_0', None)
        self._armed_source = None
        # True when PL DDR4 (capture/ddr4_0) is present; False on NODDR / ETH_100G
        # builds where axis2mm writes to PS DDR via HP0.
        self.has_pl_ddr = getattr(self, 'ddr4_0', None) is not None
        self.has_eth_100g = getattr(self, 'filter_loiq_0', None) is not None
        self._eth_capture = None
        # Keyed by tap name and by index, as they always have been.
        self.filter_iq = {}
        if getattr(self, 'filter_iq_0', None) is not None:
            self.filter_iq[0] = self.filter_iq_0
            self.filter_iq['rawiq'] = self.filter_iq_0
        if getattr(self, 'filter_iq_1', None) is not None:
            self.filter_iq[1] = self.filter_iq_1
            self.filter_iq['ddciq'] = self.filter_iq_1
        if getattr(self, 'filter_loiq_0', None) is not None:
            self.filter_iq[2] = self.filter_loiq_0
            self.filter_iq['loiq'] = self.filter_loiq_0
            self.IQ_MAP = dict(self.IQ_MAP, loiq=2)
            self.SOURCE_MAP = dict(self.SOURCE_MAP, loiq=5)
        self.filter_phase = {}
        if getattr(self, 'filter_phase_0', None) is not None:
            self.filter_phase[0] = self.filter_phase_0
            self.filter_phase['filtphase'] = self.filter_phase_0

        # The self-managed PL DDR4 window pool, built on first use if zocl
        # ignores the bank index and target= allocation lands in PS CMA.
        self._pl_ddr_pool = None
        self._zocl_bank_warned = False
        self._route_lock = threading.RLock()
        self._tapgate = None

    @staticmethod
    def checkhierarchy(description):
        found = check_description_for(description, ('xilinx.com:axis_switch', 'mazinlab:mkidgen3:filter_iq',
                                                    'xilinx.com:module_ref:axis2mm'))
        return description['fullpath'] == 'capture' and bool(len(found['xilinx.com:module_ref:axis2mm']))

    def _pl_window(self):
        """(base, size) of the PL DDR4 window the capture master decodes."""
        target = getattr(self, 'ddr4_0', None)
        base = getattr(target, 'base_address', None)
        size = getattr(target, 'size', None)
        return (int(base) if base else PL_DDR4_ADDR,
                int(size) if size else MAX_CAP_RAM_BYTES)

    def _allocate(self, shape, dtype, cacheable=False):
        """Allocate a capture buffer axis2mm can actually write into.

        The buffer must land inside the PL DDR4 window -- it is the only
        thing the capture master decodes (bead dqyi: writes anywhere else
        DECERR, and a cleared error plus a completion flag then looks
        exactly like a successful capture full of zeros). pynq is asked
        first; if zocl honors the bank index the result verifies and is
        used, and if the BO comes back with a PS-CMA address the
        self-managed window pool takes over.
        """
        if not getattr(self, 'has_pl_ddr', True):
            return allocate(shape, dtype=dtype, cacheable=cacheable)
        target = getattr(self, 'ddr4_0', None)
        base, size = self._pl_window()
        buf = allocate(shape, dtype=dtype, target=target,
                       cacheable=cacheable)
        addr = int(buf.device_address)
        if base <= addr and addr + buf.nbytes <= base + size:
            return buf
        buf.freebuffer()
        if not self._zocl_bank_warned:
            self._zocl_bank_warned = True
            getLogger(__name__).warning(
                f'zocl ignored the PL DDR4 bank: target='
                f'{type(target).__name__} idx={getattr(target, "idx", None)} '
                f'asked for [{base:#x}, {base + size:#x}) and the BO landed '
                f'at {addr:#x} (PS CMA). Using the self-managed window '
                'pool for every capture buffer this session.')
        if self._pl_ddr_pool is None:
            self._pl_ddr_pool = _PLDDRPool(base, size)
        return self._pl_ddr_pool.allocate(shape, dtype)

    def _check_arm(self, addr, nbytes, buffer_nbytes=None):
        """Refuse to arm axis2mm for an interval it cannot serve.

        Checked against what the length register will actually hold, not what
        the caller asked for. The interval must live inside the PL DDR4
        window, which is the only range the capture master decodes.
        """
        why = arm_fault(addr, nbytes, buffer_nbytes)
        if why is None:
            a, nb = int(addr), int(nbytes)
            if getattr(self, 'has_pl_ddr', True):
                base, size = self._pl_window()
                if not (base <= a and a + nb <= base + size):
                    why = (f'{nb} B at {a:#x} is outside the PL DDR4 window '
                           f'[{base:#x}, {base + size:#x}); arming axis2mm with '
                           'it would DECERR with no visible symptom')
            else:
                # HP0 PS DDR decoded windows: low 2 GiB and high 32 GiB
                in_low = (0 <= a and a + nb <= 0x8000_0000)
                in_high = (0x8_0000_0000 <= a and a + nb <= 0x10_0000_0000)
                if not (in_low or in_high):
                    why = (f'{nb} B at {a:#x} is outside PS HP0 DDR windows '
                           '[0x0, 0x80000000) and [0x800000000, 0x1000000000); '
                           'arming axis2mm with it would DECERR')
        if why is not None:
            raise RuntimeError(why)

    def _settle_axis2mm(self, timeout=0.5):
        """Abort, poll until quiescent, then clear the error latch."""
        return CaptureBufferRelease._settle_axis2mm(self, timeout)

    def _retain_stuck_buffer(self, capture_buffer):
        """Keep a DMA-unsafe buffer alive until this process exits."""
        return CaptureBufferRelease._retain_stuck_buffer(self, capture_buffer)

    def _release(self, capture_buffer, writing, what, abort_timeout=0.5):
        """Release safely without masking an exception already in flight."""
        return CaptureBufferRelease._release(
            self, capture_buffer, writing, what, abort_timeout)

    def flush(self, n, timeout=1.0, abort_timeout=0.5):
        """Capture n*64 bytes to flush a fifo.

        The buffer is u64 words while axis2mm is programmed in bytes, so a
        flush of n beats needs 8*n words, not n. The buffer is released only
        once the core is known to have stopped writing to it: axis2mm holds a
        bare physical address, so freeing CMA under a live DMA leaves it
        writing into whatever is allocated next.
        """
        words, nbytes = flush_transfer(n)
        buffer = self._allocate(words, 'u64')
        writing = [False]
        try:
            self._check_arm(buffer.device_address, nbytes, buffer.nbytes)
            self.axis2mm.addr = buffer.device_address
            self.axis2mm.len = nbytes
            self.axis2mm.start(continuous=False, increment=True, armed=writing)
            deadline = time.time() + timeout
            while not self.axis2mm.complete:
                if time.time() > deadline:
                    getLogger(__name__).warning(
                        f'Flush of {nbytes} B did not complete in {timeout:.2f} s; '
                        f'the fifo may hold less than that. Aborting.')
                    break
                time.sleep(0.0005)
            else:
                writing[0] = False   # completed on its own: nothing is writing
        finally:
            self._release(buffer, writing[0], f'{nbytes} B fifo flush', abort_timeout)

    GATED_TAPS = frozenset({'adc', 'rawiq', 'ddciq', 'filtphase', 'iqsweep'})

    def _get_route_lock(self):
        lock = getattr(self, '_route_lock', None)
        if lock is None:
            lock = threading.RLock()
            self._route_lock = lock
        return lock

    def attach_eth_capture(self, eth_capture) -> None:
        """Bind an ``EthCapturePkt`` driver so switch changes guard active 100GbE captures."""
        self._eth_capture = eth_capture

    def attach_tapgate(self, tapgate) -> None:
        """Bind ``axi_gpio_tapgate`` so gated engineering taps verify/unfreeze ``tap_aclken``."""
        self._tapgate = tapgate

    def _resolve_eth_capture(self, eth_capture=None):
        if eth_capture is not None:
            return eth_capture
        cap = getattr(self, '_eth_capture', None)
        if cap is not None:
            return cap
        dev = getattr(self, 'device', None)
        from .eth100g import get_bound_eth_capture
        cap = get_bound_eth_capture(dev)
        if cap is not None:
            return cap
        # Resolve from active overlay/bitstream if attached to device
        ol = getattr(dev, 'active_bitstream', None)
        eth_h = getattr(ol, 'eth_100g', None)
        if eth_h is not None and hasattr(eth_h, 'eth_capture_pkt_0'):
            return eth_h.eth_capture_pkt_0
        return None

    def _resolve_tapgate(self, tapgate=None):
        if tapgate is not None:
            return tapgate
        tg = getattr(self, '_tapgate', None)
        if tg is not None:
            return tg
        dev = getattr(self, 'device', None)
        tg = getattr(dev, 'axi_gpio_tapgate', None)
        if tg is not None:
            return tg
        ol = getattr(dev, 'active_bitstream', None)
        tg = getattr(ol, 'axi_gpio_tapgate', None)
        if tg is not None:
            return tg
        # Direct PYNQ fallback: map axi_gpio_tapgate from device.parser.ip_dict
        ip_dict = getattr(getattr(dev, 'parser', None), 'ip_dict', None)
        if isinstance(ip_dict, dict) and 'axi_gpio_tapgate' in ip_dict:
            entry = ip_dict['axi_gpio_tapgate']
            try:
                from pynq import MMIO
                tg = MMIO(entry['phys_addr'], entry['addr_range'], device=dev)
                self._tapgate = tg
                return tg
            except Exception:
                return None
        return None

    def _ensure_eth_capture_idle(self, eth_capture=None) -> None:
        if not getattr(self, 'has_eth_100g', False) and eth_capture is None and getattr(self, '_eth_capture', None) is None:
            return
        cap = self._resolve_eth_capture(eth_capture=eth_capture)
        if cap is not None and cap.is_busy():
            raise RuntimeError(
                f'Cannot switch capture source or filter while 100GbE capture is active ({cap.status()}); '
                'call eth_capture_pkt_0.stop() or wait_done() first'
            )

    def _ensure_axis2mm_idle(self) -> None:
        axis2mm = getattr(self, 'axis2mm', None)
        if axis2mm is not None and not axis2mm.ready:
            raise RuntimeError(
                'Cannot modify capture switch or filter while PS axis2mm DMA capture is active or not ready; '
                'wait for completion or abort axis2mm first'
            )

    def _ensure_capture_idle(self, eth_capture=None) -> None:
        self._ensure_eth_capture_idle(eth_capture=eth_capture)
        self._ensure_axis2mm_idle()

    def _ensure_tapgate_enabled(self, source: str, tapgate=None, enable_tapgate: bool = True) -> None:
        if source not in self.GATED_TAPS:
            return
        tg = self._resolve_tapgate(tapgate=tapgate)
        if tg is None:
            return
        if hasattr(tg, 'read'):
            gate_on = bool(tg.read(0) & 0x1)
        elif hasattr(tg, 'enabled'):
            gate_on = bool(tg.enabled)
        else:
            return
        if not gate_on:
            if not enable_tapgate:
                raise RuntimeError(
                    f'Engineering tap gate (axi_gpio_tapgate) is disabled; cannot arm gated source {source!r}'
                )
            if hasattr(tg, 'write'):
                tg.write(0, 1)
            else:
                tg.enabled = True
            # Allow xpm_cdc_tapgate + local tapgate_*_ff repeaters to settle (>> 1 us)
            time.sleep(0.0001)

    def looping_capture(self, source: str, n: int, buffers: buffer.PynqBuffer, callback):
        getLogger(__name__).warning('Looping capture untested, exercise case')
        if not getattr(self, 'has_pl_ddr', True) and source != 'iqsweep':
            raise CaptureNotSupported(
                f'Continuous PS-DDR looping capture of {source!r} is unsupported without PL DDR4; '
                'use 100GbE streaming via select_100g_tap() + eth_100g.eth_capture_pkt_0.start_continuous()'
            )
        if n % 64:
            raise ValueError('Can only capture in multiples of 64 bytes')
        with self._get_route_lock():
            self._ensure_eth_capture_idle()
            self._ensure_tapgate_enabled(source)
            if not self.axis2mm.ready:
                raise IOError("capture core not ready, this shouldn't happen."
                              " Try calling .axis2mm.abort() followed by .axis2mm.clear_error()"
                              " then try a small throwaway capture (data order may not be aligned in the first capture "
                              "after a reset).")
            if self.switch is not None:
                self.switch.set_driver(slave=self.SOURCE_MAP[source], commit=True)
                self._committed_route = self.SOURCE_MAP[source]

            # Every buffer in the rotation gets armed sooner or later, so validate
            # alignment, length, and memory window before arming the first transfer.
            for j, b in enumerate(buffers):
                try:
                    self._check_arm(b.device_address, n, b.nbytes)
                except RuntimeError as exc:
                    raise RuntimeError(f'looping_capture buffer {j}: {exc}') from exc

            i = 0
            self.axis2mm.addr = buffers[0].device_address
            self.axis2mm.len = n
            self.axis2mm.start(continuous=True, increment=True)

        while not self.terminate_looped_capture:
            self.wait()
            stat = self.cmd_ctrl_reg
            if stat['r_err']:
                getLogger(__name__).error(f'Aborting capture loop due to error: {stat}')
                break
            else:
                callback(buffers[i])
                i = (i + 1) % len(buffers)
                self._check_arm(buffers[i].device_address, n, buffers[i].nbytes)
                self.axis2mm.addr = buffers[i].device_address
                self.axis2mm.len = n
        self.abort()

    def select_100g_tap(
        self,
        source: str,
        groups='all',
        eth_capture=None,
        tapgate=None,
        enable_tapgate: bool = True,
    ) -> int:
        """Configure optional IQ/phase filter and route the capture switch for 100GbE streaming.

        Returns the 4-bit ``tap_id`` matching ``SOURCE_MAP[source]`` to pass to
        ``eth_100g.eth_capture_pkt_0.arm_finite()`` / ``start_continuous()``.
        ``groups`` defaults to ``'all'`` for IQ/phase taps so a freshly reset
        RTL filter does not stall capture with an empty keep mask. For gated
        engineering taps (``adc``, ``rawiq``, ``ddciq``, ``filtphase``, ``iqsweep``),
        verifies or enables ``axi_gpio_tapgate`` when bound (M5); the ungated
        ``loiq`` tap leaves the engineering gate untouched.
        """
        if not getattr(self, 'has_eth_100g', False):
            raise CaptureNotSupported(
                'select_100g_tap() requires an ETH_100G=1 overlay with 100GbE capture hardware'
            )
        if source not in self.SOURCE_MAP:
            raise ValueError(f'Unknown capture source {source!r}; valid: {sorted(self.SOURCE_MAP)}')
        if source in self.IQ_MAP and source not in self.filter_iq:
            raise CaptureNotSupported(f'IQ tap {source!r} is not present in this overlay')
        if source in self.PHASE_MAP and source not in self.filter_phase:
            raise CaptureNotSupported(f'Phase tap {source!r} is not present in this overlay')
        with self._get_route_lock():
            self._ensure_capture_idle(eth_capture=eth_capture)
            if eth_capture is not None:
                self._eth_capture = eth_capture
            if tapgate is not None:
                self._tapgate = tapgate
            self._ensure_tapgate_enabled(source, tapgate=tapgate, enable_tapgate=enable_tapgate)
            if groups is not None:
                if source in self.filter_iq:
                    self.filter_iq[source].keep = groups
                elif source in self.filter_phase:
                    self.filter_phase[source].keep = groups
            self._select_source(source, eth_capture=eth_capture)
            return int(self.SOURCE_MAP[source])

    def arm_100g_capture(
        self,
        source: str,
        target_beats=None,
        capture_id: int = 0,
        groups='all',
        beats_per_pkt: int = 128,
        feedline_id=None,
        align_tlast: bool = True,
        continuous: bool = False,
        eth_capture=None,
        tapgate=None,
        enable_tapgate: bool = True,
    ) -> int:
        """Atomically select a 100GbE tap/filter and arm ``eth_capture_pkt`` under the route lock (H7)."""
        cap = self._resolve_eth_capture(eth_capture=eth_capture)
        if cap is None:
            raise RuntimeError('No EthCapturePkt driver is bound; call attach_eth_capture() or pass eth_capture=')
        with self._get_route_lock():
            # Remember explicitly passed capture driver so subsequent keep_channels() /
            # _select_source() calls always guard this active acquisition (H14).
            self._eth_capture = cap
            tap_id = self.select_100g_tap(
                source, groups=groups, eth_capture=cap,
                tapgate=tapgate, enable_tapgate=enable_tapgate,
            )
            if continuous:
                cap.start_continuous(
                    capture_id=capture_id, tap_id=tap_id,
                    beats_per_pkt=beats_per_pkt, feedline_id=feedline_id,
                    align_tlast=align_tlast,
                )
            else:
                if target_beats is None:
                    raise ValueError('target_beats is required when continuous=False')
                cap.arm_finite(
                    target_beats=target_beats, capture_id=capture_id, tap_id=tap_id,
                    beats_per_pkt=beats_per_pkt, feedline_id=feedline_id,
                    align_tlast=align_tlast,
                )
            return tap_id

    def _select_source(self, source, eth_capture=None):
        """Route the capture switch to source, if it is not there already."""
        with self._get_route_lock():
            self._ensure_eth_capture_idle(eth_capture=eth_capture)
            if self.switch is not None:
                slave = self.SOURCE_MAP[source]
                # Re-committing an unchanged route resets the switch mid-stream,
                # and the retained-beat investigation (2026-08-11) suspects that
                # reset of inserting the spurious head beat that shifts every
                # sweep burst by one beat (the calibrated lag-2). Commit only on
                # a real route change; a change still gets the reset it needs.
                if getattr(self, '_committed_route', None) != slave:
                    self._ensure_axis2mm_idle()
                    self.switch.set_driver(slave=slave, commit=True)
                    self._committed_route = slave

    def _frame_sweep_stream(self, acc, timeout=0.25):
        """Put the idle DMA back on a packet boundary before a sweep burst.

        Call with the switch already on 'iqsweep' and the DMA idle. Returns
        True if a dump was spent on it.

        While idle the DMA takes and discards its input, and remembers
        whether the last beat it took ended a packet. Moving the switch away
        from a running stream cuts that stream wherever it happens to be,
        usually inside a packet, and the sweep route is then silent. A DMA
        armed in that state throws beats away until it has seen a TLAST, and
        the only TLAST coming is the last beat of the result burst: the whole
        burst is discarded, the transfer never starts, and by the time the
        timeout reads the flag it says the DMA is framed. That was the first
        sweep point after a route change timing out with progress 0 on board
        B (2026-12-09, 8 of 10 trials, HLS and RTL accumulator alike).

        One unarmed dump ends in a TLAST and nothing follows it, so the flag
        rising also means the dump is over and the DMA can be armed.
        """
        if self.axis2mm.tlast_syncd:
            return False
        acc.start_point(2, MIN_DISCARD_FRAMES)
        deadline = time.time() + timeout
        while not self.axis2mm.tlast_syncd:
            if time.time() > deadline:
                raise IOError(
                    f'The capture DMA is not on a packet boundary and a sweep '
                    f'accumulator dump did not put it there in {timeout:.2f} s '
                    f'(accumulator status {acc.status}). Either the dump never '
                    f'reached the DMA, so the switch route is not live, or the '
                    f'accumulator did not run, which needs a framed ddciq '
                    f'stream at its input.')
            time.sleep(0.0005)
        return True

    def _capture(self, source, n, buffer_addr, armed=None):
        self._select_source(source)
        if n % 64:
            raise ValueError('Can only capture in multiples of 64 bytes')
        # Every arm goes through here, so every arm gets the destination
        # check: an address outside what this build's capture master decodes
        # must raise, never start a DMA that DECERRs into silence.
        self._check_arm(buffer_addr, n)
        if not self.axis2mm.ready:
            raise IOError("capture core not ready, this shouldn't happen."
                          " Try calling .axis2mm.abort() followed by .axis2mm.clear_error()"
                          " then try a small throwaway capture (data order may not be aligned in the first capture "
                          "after a reset).")

        self.axis2mm.addr = buffer_addr
        self.axis2mm.len = n
        # While idle the DMA takes and discards the stream, so nothing is
        # dropped between captures: a count after this clear belongs to the
        # capture being armed.
        self.clear_dropped()
        self._armed_source = source
        _, e = ThreadedPLInterruptManager.get_monitor(self.axis2mm._interrupts['o_int']['fullpath'], id='capheir')
        e.clear()
        getLogger(__name__).debug(f'Starting capture of {format_bytes(n)} ({n // 64} beats) to address {hex(buffer_addr)} from '
                                  f'source {source}: \n Interrupt Status:' +
                                  str(ThreadedPLInterruptManager.get_status(self.axis2mm._interrupts['o_int']['fullpath'])))
        self.axis2mm.start(continuous=False, increment=True, armed=armed)

    def is_ready(self):
        return self.axis2mm.ready

    @property
    def dropped(self):
        """512 bit beats dropped since the last arm, or None if this build cannot tell."""
        if self.upsizer is None:
            return None
        return self.upsizer.dropped

    def clear_dropped(self):
        if self.upsizer is not None:
            self.upsizer.clear_dropped()

    def _raise_capture_errors(self, what, capture_buffer=None):
        """Raise if the DMA latched an error, freeing the buffer first.

        The silent-zeros failure mode (bead dqyi): a capture whose write
        bursts error still sets the completion flag, so a caller that only
        polls completion returns an unfilled buffer indistinguishable from
        real data. Every waited capture must end with this check.

        Also raises CaptureOverrun when the upsizer dropped beats during the
        capture (builds with the RTL upsizer). A caller that does not wait
        should read `dropped` itself once the transfer is complete.
        """
        errors = self.axis2mm.errors()
        if not errors:
            dropped = self.dropped
            if dropped:
                if capture_buffer is not None:
                    try:
                        capture_buffer.freebuffer()
                    except Exception:
                        pass
                raise CaptureOverrun(what, dropped, self._armed_source)
            return
        self.axis2mm.clear_error()
        if capture_buffer is not None:
            try:
                capture_buffer.freebuffer()
            except Exception:
                pass
        raise IOError(
            f'{what} completed with DMA errors {errors}; the buffer was '
            'never filled. decode_error means the armed address is outside '
            "what this build's capture master decodes.")

    def keep_channels(self, tap, channels, eth_capture=None):
        if isinstance(channels, str):
            if channels.lower() == 'all':
                channels = list(range(N_CHANNELS))
            else:
                raise ValueError(f'Invalid channel type: {channels}')
        with self._get_route_lock():
            self._ensure_capture_idle(eth_capture=eth_capture)
            if tap in self.IQ_MAP:
                return self.filter_iq[tap].keep_channels(channels)
            elif tap in self.PHASE_MAP:
                return self.filter_phase[tap].keep_channels(channels)

    def kept_channels(self, tap):
        if tap in self.IQ_MAP:
            return iqgroup_to_channel(self.filter_iq[tap].keep)
        elif tap in self.PHASE_MAP:
            return phasegroup_to_channel(self.filter_phase[tap].keep)
        else:
            return (1,)

    def capture(self, n, tap, groups='all', wait=True):
        """
        Do a capture to PL Ram
        Args:
            n: the number of samples to capture, will be truncated to the nearest capturable amount.
            tap: an iq, phase, or adc capture tap location. 'adc' or see IQ_MAP and PHASE_MAP keys. Raises value error
            if invalid. A phase tap returns the raw paired TH2/D2 buffer of capture_phase_pairs, where n
            counts half frames (see there).
            groups: Which sample groups to capture (only relevant for iq and phase)
            wait: wait for the capture to complete. If not waiting it is necessary to call axis2mm.errors()
            to check for any capture errors. If there are errors axis2mm.clear_errors() will be called.

        Returns: The capture buffer or a dictionary of capture errors

        """
        try:
            assert (int(n)-n) == 0
            n = int(n)
        except:
            raise TypeError('n must be effectively an integer')

        if tap in self.IQ_MAP:
            buf = self.capture_iq(n, tap_location=tap, duration=False, groups=groups, wait=wait)
        elif tap in self.PHASE_MAP:
            buf = self.capture_phase_pairs(n, tap_location=tap, duration=False, groups=groups, wait=wait)
        elif tap == 'adc':
            buf = self.capture_adc(n, complex=False, duration=False, wait=wait)
        else:
            valid = ('adc',) + tuple(self.IQ_MAP.keys()) + tuple(self.PHASE_MAP.keys())
            raise ValueError(f'{tap} is not a valid capture location from {valid}')

        if wait:
            errors = self.axis2mm.errors()
            if errors:
                buf.freebuffer()
                del buf
                self.axis2mm.clear_error()
                return errors

        return buf

    def capture_iq(self, n, groups='all', tap_location='ddciq', duration=False, wait=True):
        """
        potentially valid tap locations are the keys of CaptureHierarchy.IQ_MAP
        if buffer is None one will be allocated, if groups is None it will not be set
        """
        if not getattr(self, 'has_pl_ddr', True):
            raise CaptureNotSupported(
                'Bulk PS-DDR IQ capture is disabled on NODDR/ETH_100G overlays '
                '(HP0 4 GB/s ceiling); use select_100g_tap() with '
                'eth_100g.eth_capture_pkt_0 over 100GbE.')
        sample_rate_hz = 1e6 if tap_location == 'loiq' else 2e6
        if duration:
            n = int(np.floor(n * 1e-3 * sample_rate_hz))

        if n <= 0:
            raise ValueError('Must request at least 1 sample')

        if self.filter_iq.get(tap_location, None) is None:
            raise CaptureNotSupported(
                f'no IQ capture tap {tap_location!r}; available: '
                f'{sorted(self.IQ_MAP)}')

        if groups is not None:
            self.filter_iq[tap_location].keep = groups
        n_groups = len(self.filter_iq[tap_location].keep)

        # each group is 8 IQ (32 bytes)
        capture_bytes = n * n_groups * 32

        try:
            buffer = self._allocate((n, n_groups * 8, 2), 'i2',
                                    cacheable=self.USE_CACHEABLE_BUFFERS if wait else False)
        except RuntimeError:
            getLogger(__name__).warning(f'Insufficient space for requested samples.')
            raise RuntimeError('Insufficient free space')
        addr = buffer.device_address

        # NB this ignores the final bit from a non-128 multiple
        datavolume_mb = capture_bytes / 1024 ** 2
        datarate_mbps = (32 * n_groups * sample_rate_hz) / (1024 ** 2)
        captime = datavolume_mb / datarate_mbps

        msg = (f"Capturing {format_bytes(capture_bytes)} of data @ {datarate_mbps:.1f} MiBps. "
               f"ETA {datavolume_mb / datarate_mbps * 1000:.0f} ms")
        getLogger(__name__).debug(msg)

        self._capture(tap_location, capture_bytes, addr)

        if wait:
            if isinstance(wait, bool):
                wait = {}
            if 'duration' not in wait:
                wait['duration'] = captime
            self.wait(**wait)
            self._raise_capture_errors('IQ capture', buffer)

        buffer.invalidate()

        return buffer

    SWEEP_SUMS_BYTES = 2048 * 32
    SWEEP_FRAME_RATE = 512e6 / 256  # full 2048 channel frames per second on ddciq

    def _sweep_timeout_ladder(self, acc, buffer):
        """The gateware's discriminating reads for a zero-progress sweep hang.

        Run mid-hang, before anything aborts the core. (1) Re-pulse the
        accumulator WITHOUT touching the DMA and watch progress and the
        axis2mm input fifo_len (bits [20:16] of +0x00): progress jumping
        means the first dump drained into an idle DMA and was discarded
        (OPT_TREADY_WHILE_IDLE) — an arm-ordering race, and 'restart the
        accumulator, not the DMA' is the workaround. (2) Read the capture
        switch control (+0x0) and M00 mux (+0x40): anything but 4 with
        bit 31 clear means the route was never live and beats died at the
        switch. All reads/writes go through the bound drivers.
        """
        ladder = {}
        try:
            base = buffer.device_address
            acc.start_point(2, MIN_DISCARD_FRAMES)
            max_fifo = 0
            progress = 0
            for _ in range(40):
                reg = self.axis2mm.read(0)
                max_fifo = max(max_fifo, (reg >> 16) & 0x1f)
                progress = self.axis2mm.addr - base
                if progress:
                    break
                time.sleep(0.001)
            ladder['repulse_progress'] = int(progress)
            ladder['fifo_len_max'] = int(max_fifo)
            switch_mmio = getattr(self.switch, 'mmio', None)
            if switch_mmio is not None:
                ladder['switch_ctrl'] = hex(switch_mmio.read(0x0))
                ladder['switch_m00'] = hex(switch_mmio.read(0x40))
        except Exception as error:
            ladder['ladder_error'] = repr(error)
        return ladder

    def capture_sweep_sums(self, n_frames, discard_frames=MIN_DISCARD_FRAMES,
                           timeout=None, rows=2048, double_tap=True):
        """One hardware accumulated sweep point from the iq_sweep_acc block.

        Returns a (rows, 4) int64 ndarray of [sumI, sumQ, sumII, sumQQ] per
        channel, accumulated over n_frames full frames of the ddciq stream
        (2 MS/s per channel) after skipping discard_frames settling frames.
        Use mkidgen3.drivers.sweepacc.sums_to_mean_rms to get mean/rms.

        discard_frames is clamped to at least 1, here and in every internal
        start of the accumulator: with 0, iq_sweep_acc 0.2 returns wrong sums
        for channels 16 to 31 (see mkidgen3.drivers.sweepacc).

        The DMA is armed before the accumulator is started because the
        result path has no backpressure.

        ``rows`` is the number of channel rows to ARM FOR, certified per
        bitstream: the s2t6 paced build deterministically delivers 61440 of
        65536 bytes — the final 4 KiB AXI burst including TLAST never
        arrives (all attempts, 2026-08-11) — so arming 1920 rows completes
        cleanly and the last 128 channels are unsweepable on that build.
        The DMA writes strictly in order, so the rows that land are always
        channels [0, rows).

        ``double_tap`` keys the stp-trap workarounds (the pre-arm trap prime
        and the in-loop throwaway dump) to bitstream identity, per the
        gateware ruling of 2026-08-11: True on the trapped paced builds
        (s2t4/s2t6 and older), False from s2t6fix onward, where the certified
        sequence is plain arm/dump and any extra dump wastes a capture window
        and can leave a spurious tlast_syncd warning. With it False a
        one-burst-short stall is NOT compensated — it times out and is
        reported as a new finding, because on a fixed-upsizer build there is
        no trapped pair for a stall to be.
        """
        rows = int(rows)
        if not 1 <= rows <= 2048:
            raise ValueError(f'rows must be in [1, 2048], got {rows}')
        discard_frames = clamp_discard_frames(discard_frames)
        acc = getattr(self, 'iq_sweep_acc_0', None)
        if acc is None:
            raise RuntimeError('This overlay has no iq_sweep_acc block')

        if timeout is None:
            timeout = 1.0 + 4 * (int(n_frames) + int(discard_frames) + 2) / self.SWEEP_FRAME_RATE

        nbytes = rows * 32
        buffer = self._allocate((rows, 4), 'i8', cacheable=self.USE_CACHEABLE_BUFFERS)
        writing = [False]
        try:
            # Prime the stp trap BEFORE arming (gateware 2026-08-12): on the
            # paced s2t4/s2t6 builds a capture completes by one of two paths
            # — tap-completed (rotation 0) or trapped-pair-completed
            # (rotation 2, tlast_syncd True; the 2026-07-24 retained-beat
            # signature, one mechanism all along) — and which one depends on
            # whether a closing pair was trapped at arm time. Mixed paths
            # give per-capture rotation parity noise. A small unarmed dump
            # here is eaten by the idle DMA and leaves its pair trapped, so
            # EVERY capture takes the pair path: constant rotation 2,
            # absorbed by sweep_acc_pinned_lag. Keyed to bitstream identity
            # (double_tap), not left always-on: on the fixed builds the
            # gateware forbids throwaway dumps entirely.
            with self._get_route_lock():
                self._ensure_tapgate_enabled('iqsweep')
                self._select_source('iqsweep')
                self._frame_sweep_stream(acc)
                if double_tap:
                    acc.start_point(2, MIN_DISCARD_FRAMES)
                    time.sleep(0.001)
                self._capture('iqsweep', nbytes,
                              buffer.device_address, armed=writing)
                acc.start_point(n_frames, discard_frames)
            deadline = time.time() + timeout
            # Double-tap (gateware briefing 2026-08-11): on the paced s2t4/
            # s2t6 builds the upsizer traps each packet's closing beat pair
            # plus TLAST, freezing the capture one final burst short (61440
            # of 65536). With the DMA still armed, a throwaway second dump
            # pushes the trapped tail through: the capture completes to the
            # full length, correctly ordered, TLAST intact. Self-keying —
            # it fires only when the stall is exactly one burst short, so
            # builds with the upsizer fix (s2t6fix onward) never take it.
            tapped = False
            stall_seen = None
            stalled_one_short = False
            while not self.axis2mm.complete:
                if not tapped:
                    # Gate on the stall alone — NOT on ap_done, which is
                    # clear-on-read in ap_ctrl_hs: polling it here consumed
                    # the bit one iteration before the check could pass, so
                    # the tap never fired on 2026-08-11 and the mitigation
                    # went untested inside the armed window.
                    progressed = self.axis2mm.addr - buffer.device_address
                    if progressed == nbytes - 4096:
                        now = time.time()
                        if stall_seen is None:
                            stall_seen = now
                        elif now - stall_seen > 0.005:
                            stalled_one_short = True
                            if double_tap:
                                acc.start_point(2, MIN_DISCARD_FRAMES)
                                tapped = True
                    else:
                        stall_seen = None
                if time.time() > deadline:
                    # Read the diagnostics before anything aborts the core:
                    # _release does that on the way out, and an abort perturbs
                    # exactly the bits this message reports.
                    st = acc.status
                    syncd = self.axis2mm.tlast_syncd
                    ctrl = self.axis2mm.cmd_ctrl_reg
                    progressed = self.axis2mm.addr - buffer.device_address
                    ladder = self._sweep_timeout_ladder(acc, buffer)
                    if stalled_one_short and not double_tap:
                        raise IOError(
                            f'Sweep sum capture stalled exactly one burst '
                            f'short ({progressed} of {nbytes} B) on a build '
                            f'declared free of the upsizer trap '
                            f'(double_tap=False). This is a NEW finding — '
                            f'report it to gateware; do not re-enable '
                            f'double_tap to mask it. Gateware ladder: '
                            f'{ladder}.')
                    raise IOError(
                        f'Sweep sum capture did not complete in {timeout:.2f} s '
                        f'(accumulator start={st["start"]} done={st["done"]} '
                        f'idle={st["idle"]}, dma tlast_syncd={syncd} '
                        f'busy={ctrl["r_busy"]} err={ctrl["r_err"]} '
                        f'progress={progressed} B of {nbytes}). '
                        f'idle=True with done=False means the accumulator never ran; '
                        f'tlast_syncd=False means the DMA is discarding beats while it '
                        f'hunts for a packet boundary. Gateware ladder (2026-08-11): '
                        f'{ladder}. repulse_progress jumping means the first dump '
                        f'drained into an unarmed DMA (arm-ordering race); zero with '
                        f'a correct switch M00 mux (=4, bit 31 clear) reopens the '
                        f'switch-to-FIFO leg as a gateware question.')
                time.sleep(0.0005)
            writing[0] = False   # completed on its own: nothing is writing
            # A completed-with-errors sweep is the silent-zeros mode: the
            # completion flag sets even when every burst DECERRed. The finally
            # block below owns the buffer either way.
            self._raise_capture_errors('sweep sum capture')
            # The burst carries one channel per beat, so a transfer framed off a
            # TLAST boundary returns every channel's sums under the wrong index.
            # That is indistinguishable from real data downstream -- refuse it here.
            # EXCEPT in certified-shortfall mode (rows < 2048): there the dump's
            # TLAST is precisely the part of the packet this build loses, so the
            # flag reads False by construction on every successful capture and
            # says nothing about alignment. Alignment on such a build is
            # certified externally -- the comb identity gate measures the actual
            # channel shift and the operator pins it (sweep_acc_pinned_lag).
            # A tapped capture legitimately reads tlast_syncd False: the
            # tap's own dump is streaming into the now-idle DMA at check
            # time, and its trapped closing pair becomes a stable
            # ~2-channel head offset on subsequent captures — which is
            # what the comb identity gate measures and sweep_acc_pinned_lag
            # absorbs. The flag is only meaningful for untapped captures.
            if rows == 2048 and not tapped and not self.axis2mm.tlast_syncd:
                raise IOError(
                    'Sweep sum capture completed but the DMA was not framed on a TLAST '
                    'boundary, so the channel mapping of this burst is offset and the '
                    'data must not be used. This usually means the capture path was '
                    'still holding beats from a previously selected switch source when '
                    'the accumulator burst arrived.')
            buffer.invalidate()
            return np.array(buffer)
        finally:
            self._release(buffer, writing[0], 'sweep sum capture')

    def probe_sweep_burst(self, n_frames=4096, discard_frames=64, extra_channels=8,
                          timeout=None):
        """Capture MORE than one sweep burst and return the raw oversized array.

        Diagnostic for the two-channel offset. Bench work on 2026-07-24 showed
        the DMA reports tlast_syncd on every capture while the result is still
        offset by exactly two channels, which rules out the DMA picking the
        wrong start beat and leaves two candidates:

          INSERTED  something upstream prepends one 512-bit beat (two channel
                    records) to the burst -- e.g. the capture switch's output
                    register holding a stale beat at the route change, plus
                    capture_upsizer entering the burst on the wrong half of
                    its 256->512 pairing. The packet is then 1025 beats with
                    TLAST correctly on the last one, the DMA takes the first
                    1024, and channels 2046/2047 fall off the end. A DMA
                    framed on a packet boundary cannot fix a packet that is
                    one beat too long, which is why tlast_syncd stays True.

          DROPPED   iq_sweep_acc emits fewer than 2048 valid channel records,
                    so the last two never exist at all.

        The two are distinguishable in one capture: ask for extra beats and
        look at what follows. Under INSERTED the burst is one beat long and
        channels 2046/2047 appear at the very end, so the returned array holds
        [junk, junk, ch0, ch1, ... ch2047] and everything is recoverable by
        dropping the leading beat. Under DROPPED the tail stays absent.

        Returns (2048 + extra_channels, 4) int64. The extra rows are whatever
        the DMA saw next; poison them first so "not written" is visible.
        """
        acc = getattr(self, 'iq_sweep_acc_0', None)
        if acc is None:
            raise RuntimeError('This overlay has no iq_sweep_acc block')
        discard_frames = clamp_discard_frames(discard_frames)
        extra_channels = int(extra_channels)
        if extra_channels < 0 or extra_channels % 2:
            raise ValueError('extra_channels must be a nonnegative even number '
                             '(a 512-bit beat carries two channel records)')

        rows = 2048 + extra_channels
        if timeout is None:
            timeout = 1.0 + 4 * (int(n_frames) + int(discard_frames) + 2) / self.SWEEP_FRAME_RATE

        buffer = self._allocate((rows, 4), 'i8', cacheable=self.USE_CACHEABLE_BUFFERS)
        writing = [False]
        try:
            buffer[:] = -1
            buffer.flush()
            self._select_source('iqsweep')
            self._frame_sweep_stream(acc)
            self._capture('iqsweep', rows * 32, buffer.device_address,
                          armed=writing)
            acc.start_point(n_frames, discard_frames)
            deadline = time.time() + timeout
            while not self.axis2mm.complete:
                if time.time() > deadline:
                    raise IOError(
                        f'Sweep burst probe did not complete in {timeout:.2f} s. '
                        f'Asking for more than one burst can legitimately hang if '
                        f'nothing follows it -- that itself argues the burst is '
                        f'exactly {2048 * 32} bytes and nothing is being inserted.')
                time.sleep(0.0005)
            writing[0] = False   # completed on its own: nothing is writing
            buffer.invalidate()
            return np.array(buffer)
        finally:
            self._release(buffer, writing[0], 'sweep burst probe')

    def capture_adc(self, n, duration=False, complex=False, wait=True):
        """
        samples are captured in multiples of 8 will be clipped as necessary

        Set complex to return a numpy complex array of the result. This implies a copy out of the buffer so care is
        required with memory sizes (i.e. will use 5x standard memory in PS DDR).

        """
        if not getattr(self, 'has_pl_ddr', True):
            raise CaptureNotSupported(
                'Bulk PS-DDR ADC capture is disabled on NODDR/ETH_100G overlays '
                '(HP0 4 GB/s ceiling vs 16 GB/s ADC stream); use '
                'select_100g_tap("adc") with eth_100g.eth_capture_pkt_0 over 100GbE.')
        if complex and not wait:
            raise RuntimeError('Complex return not supported with immediate return.')

        if n <= 0:
            raise ValueError('Must request at least 1 sample')

        if duration:
            # n samples = t[ms] * 4.096e9[samples/sec]
            n = int(np.floor(n * 1e-3 * 4.096e9))

        # The DMA writes whole 64 byte beats and a sample is 4 bytes, so a
        # capture is a multiple of 16 samples. This rounded to 8, which made
        # a request such as 24 samples one of 96 bytes that the arm refused.
        n -= n % 16

        if n <= 0:
            n = 16

        # Compute capturesize, this is the number of adc samples to be written
        capture_bytes = n * 4

        if complex and not ps_ram_sane(n*8):
            raise RuntimeError('Not enough RAM to copy capture to complex')

        try:
            buffer = self._allocate((n, 2), 'i2',
                                    cacheable=self.USE_CACHEABLE_BUFFERS if wait else False)
        except RuntimeError:
            getLogger(__name__).warning(f'Insufficient space for requested samples.')
            raise RuntimeError('Insufficient free space')
        addr = buffer.device_address

        datavolume_mb = capture_bytes / 1024 ** 2
        datarate_mbps = 32 * 512
        captime = datavolume_mb / datarate_mbps

        msg = (f"Capturing {datavolume_mb:.1f} MB of data @ {datarate_mbps} MB/s. "
               f"ETA {datavolume_mb / datarate_mbps * 1000:.0f} ms")
        getLogger(__name__).debug(msg)

        self._capture('adc', capture_bytes, addr)

        if wait or complex:
            if isinstance(wait, bool):
                wait = {}
            if 'duration' not in wait or (complex and wait['duration'] < captime):
                wait['duration'] = captime
            self.wait(**wait)
            self._raise_capture_errors('ADC capture', buffer)

        buffer.invalidate()

        if complex:
            d = np.zeros(n, dtype=np.complex64)
            d.real[:] = buffer[:, 0]
            d.imag[:] = buffer[:, 1]
            buffer.freebuffer()
            del buffer
            return d
        else:
            return buffer

    def wait(self, duration=0, interrupt=False, timeout=None):
        """Wait for a capture to complete, use interrupt on axis2mm by default, otherwise sleep for duration

        timeout is in seconds. None waits for as long as it takes. Otherwise
        TimeoutError is raised if the capture has not completed in that time,
        and the transfer is left as it is: nothing is aborted here.
        """
        if not interrupt:
            deadline = None if timeout is None else time.time() + timeout
            while not self.axis2mm.complete:
                if deadline is not None and time.time() > deadline:
                    raise TimeoutError(f'Capture did not complete in {timeout:.2f} s')
                time.sleep(duration / 5000)
        else:
            _, e = ThreadedPLInterruptManager.get_monitor(self.axis2mm._interrupts['o_int']['fullpath'], id='capheir')
            if not e.wait(timeout) and timeout is not None:
                raise TimeoutError(f'Capture did not complete in {timeout:.2f} s')
            # self.axis2mm.abort()
            # e.clear()

    def capture_phase_pairs(self, n, groups='all', duration=False, tap_location='filtphase',
                            wait: (bool, dict) = True, decode=False):
        """Capture the paired TH2/D2 phase tap (filter_phase 0.6).

        The tap carries both phase planes ahead of the matched filters. Each
        kept 16-channel group leaves filter_phase as two 32-byte words per
        frame, 64 bytes, holding eight chunks of four int16
        [TH2(ch), TH2(ch+1), D2(ch), D2(ch+1)] with ch = 16*group + 2*chunk.
        See mkidgen3.recordfmt for the format and its sources.

        decode=False (default) is the long-standing raw behaviour, unchanged:
        ``n`` counts 32-byte units per group, so the capture is n * 32 *
        n_groups bytes and the returned buffer is shaped (n, 4*n_groups, 4)
        int16. That sizing dates from filter_phase 0.5, which emitted one
        word per group; on 0.6 it is HALF a frame per unit, so n units hold
        n/2 frames and the shape's middle axis is not a channel axis. A
        caller that wants n frames this way asks for 2*n and decodes the flat
        span, for instance with recordfmt.decode_phase_pairs(buffer,
        n_groups). The buffer is the caller's to free.

        decode=True sizes and decodes for 0.6: ``n`` is frames (samples per
        channel, 500 kHz), the capture is n * 64 * n_groups bytes, and the
        return value is ``(th2, d2, channels)``: two int16 ndarrays of shape
        (n, 16*n_groups) copied out of PL DDR, and the channel number of
        each column (the kept groups in ascending order; an odd group count
        is padded by the keep setter, so read the channels from here). The
        capture buffer is released before returning. Needs a waited capture.

        Group semantics are those of FilterPhase.keep.
        """
        if not getattr(self, 'has_pl_ddr', True):
            raise CaptureNotSupported(
                'Bulk PS-DDR phase capture is disabled on NODDR/ETH_100G overlays; '
                'use select_100g_tap("filtphase") with eth_100g.eth_capture_pkt_0.')
        if self.filter_phase.get(tap_location, None) is None:
            raise CaptureNotSupported(
                f'no phase capture tap {tap_location!r}; available: '
                f'{sorted(self.PHASE_MAP)}')
        if decode and not wait:
            raise ValueError('decode=True needs a waited capture')

        if duration:
            # raw units arrive at 1e6 per second per group (two per 2 us
            # frame); decoded frames at 500e3
            n = int(np.floor(n * 1e-3 * (500e3 if decode else 1e6)))

        if n <= 0:
            raise ValueError('Must request at least 1 sample')

        if groups is not None:
            self.filter_phase[tap_location].keep = groups
        kept = self.filter_phase[tap_location].keep
        n_groups = len(kept)

        unit_bytes = PHASE_PAIR_GROUP_BYTES if decode else PHASE_PAIR_GROUP_BYTES // 2
        capture_bytes = n * unit_bytes * n_groups

        # The copy out of PL DDR and the two decoded planes are in PS memory
        # together: twice the capture.
        if decode and not ps_ram_sane(2 * capture_bytes):
            raise RuntimeError('Not enough RAM to copy the decoded capture out of PL DDR; '
                               'capture raw and decode in pieces')

        try:
            buffer = self._allocate((n, n_groups * unit_bytes // 8, 4), 'i2',
                                    cacheable=self.USE_CACHEABLE_BUFFERS if wait else False)
        except RuntimeError:
            getLogger(__name__).warning(f'Insufficient space for requested samples.')
            raise RuntimeError('Insufficient free space')
        addr = buffer.device_address

        datavolume_mb = capture_bytes / 1024 ** 2
        # 64 bytes per kept group per 2 us frame. Only the wait-duration
        # estimate; completion is polled.
        datarate_mbps = PHASE_PAIR_GROUP_BYTES * n_groups * 500e3 / 1024 ** 2
        captime = datavolume_mb / datarate_mbps

        getLogger(__name__).debug(
            f"Capturing ~{datavolume_mb:.2f} MB of paired TH2/D2 data @ "
            f"{datarate_mbps:.1f} MBps. ETA {captime * 1000:.0f} ms")

        self._capture(tap_location, capture_bytes, addr)

        if wait:
            if isinstance(wait, bool):
                wait = {}
            if 'duration' not in wait:
                wait['duration'] = captime
            self.wait(**wait)
            self._raise_capture_errors('paired phase capture', buffer)

        buffer.invalidate()

        if not decode:
            return buffer

        # One sequential copy out of PL DDR, then decode from PS memory.
        # Decoding in place read the capture with a stride, twice, through
        # the uncached PL DDR mapping: 29.8 s for a 118 MB capture on board A
        # (2026-12-09) against about 1.4 s for a copy and a host decode.
        # The transfer completed, so nothing is writing: plain release, in a
        # finally so nothing after this point can leave the span reserved.
        try:
            host = np.array(buffer)
        finally:
            self._release(buffer, False, 'paired phase capture')
        th2, d2 = decode_phase_pairs(host, n_groups)
        return th2, d2, phase_pair_channels(kept)

    def ddc_compare_cap(self, n_points=1024):
        """A helper function to capture data just after bin2res and after the ddc"""
        x = self.capture_iq(n_points, 'all', tap_location='rawiq')
        riq = np.array(x)
        del x
        x = self.capture_iq(n_points, 'all', tap_location='ddciq')
        iq = np.array(x)
        del x
        riq = riq[..., 0] + riq[..., 1] * 1j
        iq = iq[..., 0] + iq[..., 1] * 1j
        return riq, iq


class _AXIS2MM:
    @property
    def cmd_ctrl_reg(self):
        reg = self.read(0)
        names = ('r_busy', 'r_err', 'r_complete', 'r_continuous', 'r_increment_n',
                 'r_tlast_syncd_n', 'decode_error', 'slave_error', 'overflow_error',
                 'aborting', 'fifo_len', 'abort')
        bits = (31, 30, 29, 28, 27, 26, 25, 24, 23, 22, (20, 16), (15, 8))

        def cvrt(x, bits):
            if isinstance(bits, int):
                return bool(1 & (reg >> bits))
            else:
                return (reg >> bits[1]) & (2 ** (bits[0] - bits[1] + 1) - 1)

        return {k: cvrt(reg, v) for k, v in zip(names, bits)}

    @property
    def addr(self):
        """5 bytes"""
        return self.read(0x10) | ((self.read(0x14) & 0xffff) << 32)

    @addr.setter
    def addr(self, x):
        #         x&=(2**35-1)
        #         self.write(0x10, x&0xffffffff)
        #         self.write(0x14, (x>>32)&0xffffffff)
        self.write(0x10, x.to_bytes(8, 'little'))

    @property
    def len(self):
        return self.read(0x18)

    @len.setter
    def len(self, x):
        """A number of bytes, not beats!"""
        self.write(0x18, x)

    @property
    def ready(self):
        stat = self.cmd_ctrl_reg
        return not stat['r_busy'] and not stat['r_err'] and not stat['aborting']

    @property
    def complete(self):
        return True if ((self.read(0) >> 29) & 1) else False

    @property
    def tlast_syncd(self):
        """True if the last beat the DMA took ended a packet (TLAST).

        axis2mm is built with OPT_TLAST_SYNC=1 and OPT_TREADY_WHILE_IDLE=1.
        While idle it takes and discards its input, and this flag follows
        that stream beat by beat: True right after a beat with TLAST, False
        after any other. So on a tap that runs all the time (adc, rawiq,
        ddciq, filtphase) the flag read after a capture describes the live
        stream at the moment of the read, not the capture that just ended,
        and it says nothing about how that capture was framed.

        What it does decide is the next arm. A DMA armed while the flag is
        False discards beats until one with TLAST has passed and starts with
        the beat after it. On a running tap that only delays the start to
        the next packet boundary. On the sweep route, which is silent except
        for the result burst, the only TLAST is the end of the burst, so the
        whole burst is discarded (see CaptureHierarchy._frame_sweep_stream,
        which is why the flag is checked before a sweep is armed). A route
        change cuts the old stream wherever it is, usually inside a packet,
        and leaves the flag False.
        """
        return not self.cmd_ctrl_reg['r_tlast_syncd_n']

    def abort(self):
        #         self.write(0, (self.read(0)^0xff00)|0x2600)
        self.write(0, 0x26000000)

    def clear_error(self):
        self.write(0, 0x40000000)

    def errors(self):
        """Return a dictionary of errors if there are errors else None"""
        x = self.cmd_ctrl_reg
        if x['r_err']:
            return {k:x[k] for k in ('r_err', 'decode_error', 'slave_error', 'overflow_error')}
        else:
            return None

    def start(self, continuous=False, increment=True, armed=None):
        if not self.ready:
            raise IOError('Not ready, need to abort and/or clear errors')
        x = 0x80000000  # start and do not clear error
        x |= continuous << 28
        x |= (not increment) << 27
        # Mark before the start-register write. A spurious mark when that
        # write fails costs one abort/settle; marking after it leaves an
        # interrupt window in which a live DMA buffer can be freed.
        if armed is not None:
            armed[0] = True
        self.write(0, x)


class AXIS2MMIP(DefaultIP, _AXIS2MM):
    bindto = ['xilinx.com:module_ref:axis2mm:1.0']

    def __init__(self, description):
        super().__init__(description=description)

