"""
Driver for the amaranth photon trigger subsystem.

This targets the module-reference IP ``xilinx.com:module_ref:trigger_subsystem:1.0``
(rtl/mkidaranth in the gateware tree) as built into the BxBChan stage-2 W12
D2-15 firmware: two lanes, 2 us visits, photon record version 3. The driver
for the older HLS trigger IPs and their 64-bit ``(time, id, phase)`` record is
gone from this branch; ``mkidgen3.mkidpynq.unpack_photons`` still decodes
that record from data on disk.

Photon event record v2 (one little-endian 128-bit word per photon). The
four-lane, 1 us build that emitted it is no longer driven; the layout is
documented and ``unpack_photons_v2`` kept because v2 captures are on disk::

    phase   [15:0]    int16  peak phase
    baseline[31:16]   int16  channel baseline at trigger time (same units as
                             phase; corrected pulse height = phase - baseline)
    cycle   [75:32]   uint44 ABSOLUTE visit count, 1 us units (~204 d rollover)
    bin     [86:76]   uint11 resonator channel
    read    [88:87]   uint2  chunk read tag (drop detection only)
    x       [100:89]  uint12 beammap x (reserved, reads 0)
    y       [112:101] uint12 beammap y (reserved, reads 0)
    pad     [127:113] zero

Photon event record v3, what the supported firmware emits (128-bit word,
little-endian)::

    phase   [15:0]    int16  parabola-corrected peak of the COMBINED
                             (TH2 + D2) matched-filtered stream
    baseline[31:16]   int16
    cycle   [75:32]   uint44 ABSOLUTE visit count, 2 us units
    bin     [86:76]   uint11 channel, bin = beat*2 + lane, lane = r % 2
    read    [88:87]   uint2
    x       [100:89]  uint12 reserved, reads 0
    y       [112:101] uint12 reserved, reads 0
    dt      [120:113] int8   sub-visit peak offset, LSB 1/256 visit = 7.8125 ns
    pileup  [121]     uint1  an unresolved sub-threshold crossing occurred in
                             the dead time immediately before this record.
                             Sets on roughly every second record BY DESIGN --
                             a pulse tail falling below threshold while the
                             channel is HOLDING is exactly the condition. Not
                             a fault until characterised on real pulses.
    pad     [127:122] zero

Photon time on v3 = cycle * 2 us + dt * 7.8125 ns, which is late by a
constant. ``cycle`` is the visit on which the event finalized. That is one
visit after the peak sample, because the estimator needs the sample after the
peak, and ``dt`` is measured from the peak sample. So the peak is at
(cycle - 1) * 2 us + dt * 7.8125 ns in the trigger's own time, and the filters
ahead of the trigger add a further fixed delay. Differences between photon
times are exact. photon_times_ns does not subtract the visit.

Chunks: the trigger DMA writes fixed-size chunks of packed events to buffers
whose physical addresses software pushes into an address FIFO. Reading the
chunk header CSR returns the PPS timestamp and absolute cycle sampled at the
read, plus sticky dropped/fault/empty flags, AND (side effect) clears those
latches and advances the 2-bit read tag. Wall-clock time for every photon
follows from one affine map per capture::

    t_ns(photon) = header_time_ns + (photon.cycle - header.cycle) * cycle_ns(version)
                   + photon.dt * 7.8125

The register map is generated from the amaranth CSR decoder
(rtl/mkidaranth/integration.v.json in the gateware tree). Word offsets on
``s_axi_ctrl``: Trigger bank at 0, TriggerDMA at 4096, PostageDMA at 4352.

Operational notes:

* ``capture_photons``/``capture_postage`` do not use the DMAControl flush
  bit. They were written when it was not connected and handle a timeout
  losslessly without it: buffers are sentinel-prefilled, whatever landed is
  recovered, and buffers whose addresses are still queued are parked on the
  driver and resumed by the next capture call (see ``CaptureTimeout``). The
  supported gateware does implement flush (``_HuskyDMA.flush``), but the
  parking behaviour is deliberately unchanged: gen3d runs the production
  photon drain itself and takes over the parked buffers with
  ``adopt_parked`` and returns them with ``park``.
* ``capture_postage`` drives the per-lane postage engines; stamps are raw
  unlabeled IQ snippets (the RTL's stamp metadata never reaches memory).
* Trigger holdoff counts visit cycles of 2 us. ``us_to_holdoff(us)``
  converts.
"""
import logging
import math
import time
from fractions import Fraction

import numpy as np

try:
    from pynq import DefaultIP, allocate
    _PYNQ = True
except Exception:  # pragma: no cover - allows import (and unpacker tests) off-board
    DefaultIP = object
    allocate = None
    _PYNQ = False

from mkidgen3.recordfmt import (LIVE_RECORD_VERSION, RECORD_VERSION_OFFSET,
                                decode_postage_geometry,
                                STAGE2_RECORD_VERSION, TRIGGER_LANES,
                                check_version, cycle_ns,
                                decode_record_version, holdoff_cycle_us,
                                record_info, trigger_lane)

_logger = logging.getLogger(__name__)

# The live build visits every channel every 2 us. The decoders below still
# take a record version because v2 data (1 us visits) is on disk; the time
# base per version lives in mkidgen3.recordfmt.

# Capture buffers are prefilled with this before being queued. Real records
# have zero pad bits -- [127:113] on v2, [127:122] on v3 -- so an all-ones hi
# word is one the gateware can never write, in either format, and marks
# not-yet-DMA'd space.
SENTINEL_U64 = np.uint64(0xffff_ffff_ffff_ffff)

# Postage stamps: raw IQ snippets, one 32-bit word per sample (real[15:0],
# imag[31:16]), 128 samples per stamp at the 2 us visit rate (a 256 us
# window). One stamp = exactly one 512-byte DMA burst.
#
# POSTAGE_PRETRIGGER is the lead in of builds before rev1209, which made it 64
# and readable (TriggerSubsystemV2.postage_geometry). It is counted from the
# trigger's decision, not from the
# pulse: a stamp starts 8 visits before the visit on which the trigger
# flagged the channel, and it flags when the event is finalized, one visit
# after the peak of the matched filter output. That is later than the pulse
# edge in the IQ stream the stamp is cut from, by the delay of the phase
# halfband (8.5 visits), the delay of the programmed matched filter, and
# two or three visits to pass the peak. With the unity bank that is about
# 11 visits, so the stamp starts about 3 visits AFTER the edge that fired the
# trigger, and the edge itself is not in the stamp. A longer filter delay
# moves the start later still.
#
# Board B, 2026-12-09: a comb with a 20 visit notch every 64 visits showed
# the notch start 41.0 visits into the stamp. That is the NEXT notch, not
# the one that triggered: the channels triggered on the notch end, the next
# notch starts 44 visits later, and 44 - 11 + 8 = 41. A channel that
# triggered on the notch start showed the next one at 64 - 11 + 8 = 61.
# (An earlier version of this comment read the 41 as lead in ahead of the
# pulse. That cannot be: the stamp would have to start before the trigger
# knew of the pulse by more than its 8 visits.) NOTE (gateware limitation): the per-stamp metadata (bin/cycle/read)
# is generated in the RTL but never routed to memory, so stamps in a capture
# carry no channel labels.
POSTAGE_SAMPLES = 128
POSTAGE_PRETRIGGER = 8
POSTAGE_STAMP_BYTES = POSTAGE_SAMPLES * 4
POSTAGE_MAX_PER_LANE = 4

PHOTON_V2_PACKED_DTYPE = np.dtype([('lo', '<u8'), ('hi', '<u8')])
PHOTON_PACKED_DTYPE = PHOTON_V2_PACKED_DTYPE   # the packing is version-free
PHOTON_V2_DTYPE = np.dtype([('cycle', '<u8'), ('phase', '<i2'), ('baseline', '<i2'),
                            ('id', '<u2'), ('read', 'u1'), ('x', '<u2'), ('y', '<u2')])
PHOTON_V3_DTYPE = np.dtype([('cycle', '<u8'), ('phase', '<i2'), ('baseline', '<i2'),
                            ('id', '<u2'), ('read', 'u1'), ('x', '<u2'), ('y', '<u2'),
                            ('dt', 'i1'), ('pileup', '?')])


def unpack_photons_v2(packed, out=None, n=0):
    """Unpack v2 128-bit photon records.

    packed: array of PHOTON_V2_PACKED_DTYPE, or a uint64 array of even length
    (lo, hi interleaved), or raw bytes. Returns a PHOTON_V2_DTYPE array,
    optionally accumulating into ``out`` at offset ``n`` (mirroring
    mkidpynq.unpack_photons).
    """
    x = np.asarray(packed)
    if x.dtype != PHOTON_V2_PACKED_DTYPE:
        x = np.frombuffer(x.tobytes(), dtype=PHOTON_V2_PACKED_DTYPE)
    lo, hi = x['lo'], x['hi']

    if out is None:
        n = 0
        ret = np.zeros(x.shape[0], dtype=PHOTON_V2_DTYPE)
    else:
        if x.shape[0] + n > out.shape[0]:
            raise IndexError('Output array is too small')
        ret = out
    sl = slice(n, n + x.shape[0])
    ret['phase'][sl] = (lo & 0xffff).astype(np.uint16).view(np.int16)
    ret['baseline'][sl] = ((lo >> 16) & 0xffff).astype(np.uint16).view(np.int16)
    ret['cycle'][sl] = (lo >> 32) | ((hi & 0xfff) << 32)
    ret['id'][sl] = (hi >> 12) & 0x7ff
    ret['read'][sl] = (hi >> 23) & 0x3
    ret['x'][sl] = (hi >> 25) & 0xfff
    ret['y'][sl] = (hi >> 37) & 0xfff
    return ret


def pack_photons_v2(photons, out=None):
    """Inverse of unpack_photons_v2 (testing / simulation)."""
    p = photons
    ret = np.zeros(p.shape[0], dtype=PHOTON_V2_PACKED_DTYPE) if out is None else out
    cycle = p['cycle'].astype(np.uint64)
    ret['lo'] = (p['phase'].astype(np.int64).view(np.uint64) & 0xffff) \
        | ((p['baseline'].astype(np.int64).view(np.uint64) & 0xffff) << 16) \
        | ((cycle & 0xffffffff) << 32)
    ret['hi'] = ((cycle >> 32) & 0xfff) \
        | ((p['id'].astype(np.uint64) & 0x7ff) << 12) \
        | ((p['read'].astype(np.uint64) & 0x3) << 23) \
        | ((p['x'].astype(np.uint64) & 0xfff) << 25) \
        | ((p['y'].astype(np.uint64) & 0xfff) << 37)
    return ret


def unpack_photons_v3(packed, out=None, n=0):
    """Unpack v3 128-bit photon records.

    Same inputs as unpack_photons_v2. v3 adds ``dt`` (signed 8, bits
    [120:113], LSB 1/256 visit = 7.8125 ns) and ``pileup`` (bit [121]); the
    other fields sit exactly where v2 puts them.
    """
    x = np.asarray(packed)
    if x.dtype != PHOTON_PACKED_DTYPE:
        x = np.frombuffer(x.tobytes(), dtype=PHOTON_PACKED_DTYPE)
    lo, hi = x['lo'], x['hi']

    if out is None:
        n = 0
        ret = np.zeros(x.shape[0], dtype=PHOTON_V3_DTYPE)
    else:
        if x.shape[0] + n > out.shape[0]:
            raise IndexError('Output array is too small')
        ret = out
    sl = slice(n, n + x.shape[0])
    ret['phase'][sl] = (lo & 0xffff).astype(np.uint16).view(np.int16)
    ret['baseline'][sl] = ((lo >> 16) & 0xffff).astype(np.uint16).view(np.int16)
    ret['cycle'][sl] = (lo >> 32) | ((hi & 0xfff) << 32)
    ret['id'][sl] = (hi >> 12) & 0x7ff
    ret['read'][sl] = (hi >> 23) & 0x3
    ret['x'][sl] = (hi >> 25) & 0xfff
    ret['y'][sl] = (hi >> 37) & 0xfff
    ret['dt'][sl] = ((hi >> 49) & 0xff).astype(np.uint8).view(np.int8)
    ret['pileup'][sl] = ((hi >> 57) & 1).astype(bool)
    return ret


def pack_photons_v3(photons, out=None):
    """Inverse of unpack_photons_v3 (testing / simulation)."""
    p = photons
    ret = np.zeros(p.shape[0], dtype=PHOTON_PACKED_DTYPE) if out is None else out
    cycle = p['cycle'].astype(np.uint64)
    ret['lo'] = (p['phase'].astype(np.int64).view(np.uint64) & 0xffff) \
        | ((p['baseline'].astype(np.int64).view(np.uint64) & 0xffff) << 16) \
        | ((cycle & 0xffffffff) << 32)
    ret['hi'] = ((cycle >> 32) & 0xfff) \
        | ((p['id'].astype(np.uint64) & 0x7ff) << 12) \
        | ((p['read'].astype(np.uint64) & 0x3) << 23) \
        | ((p['x'].astype(np.uint64) & 0xfff) << 25) \
        | ((p['y'].astype(np.uint64) & 0xfff) << 37) \
        | ((p['dt'].astype(np.int64).view(np.uint64) & 0xff) << 49) \
        | ((p['pileup'].astype(np.uint64) & 1) << 57)
    return ret


_PHOTON_DTYPES = {2: PHOTON_V2_DTYPE, 3: PHOTON_V3_DTYPE}
_UNPACKERS = {2: unpack_photons_v2, 3: unpack_photons_v3}
_PACKERS = {2: pack_photons_v2, 3: pack_photons_v3}


def photon_dtype(version):
    """Unpacked record dtype for a record version (2 or 3)."""
    return _PHOTON_DTYPES[check_version(version)]


def unpack_photons(packed, version, out=None, n=0):
    """Unpack photon records of the given version (2 or 3).

    The live firmware emits v3; v2 is accepted so stored captures decode.
    """
    return _UNPACKERS[check_version(version)](packed, out=out, n=n)


def pack_photons(photons, version, out=None):
    """Inverse of unpack_photons (testing / simulation)."""
    return _PACKERS[check_version(version)](photons, out=out)


def photon_times_ns(photons, header, version):
    """Absolute time in ns for each unpacked photon, given a chunk header.

    ``version`` is the record version (2 or 3): one ``cycle`` count is 1 us
    on v2 and 2 us on v3. V3 additionally applies the signed ``dt`` field at
    1/256 visit = 7.8125 ns per count.

    The result is an object array of exact :class:`fractions.Fraction`
    nanoseconds. Absolute Unix epochs are already large enough that float64
    spacing is hundreds of nanoseconds, so adding ``dt`` to a float timestamp
    would silently erase the sub-visit correction this function exists to
    preserve.
    """
    version = check_version(version)
    if 'secs' in header and 'ns' in header:
        # The chunk sampler publishes an exact 1/256 ns remainder. Work in
        # those integer ticks so the large absolute epoch never enters a
        # floating-point value.
        header_ticks = ((int(header['secs']) * 1_000_000_000
                         + int(header['ns'])) * 256
                        + int(header.get('subns', 0)))
    else:
        # Bench/tests may supply only time_ns. Fraction keeps integer and
        # decimal callers exact; round only if the value is not on the
        # hardware's 1/256 ns grid.
        header_ticks = round(Fraction(str(header['time_ns'])) * 256)
    times = (header_ticks
             + (photons['cycle'].astype(object) - int(header['cycle']))
             * cycle_ns(version) * 256)
    if version == 3:
        # dt is signed int8 and measured in 1/256 of the visit, hence exactly
        # cycle_ns(version) ticks on this 1/256 ns integer grid.
        times = times + photons['dt'].astype(object) * cycle_ns(version)
    return np.fromiter((Fraction(int(tick), 256) for tick in times),
                       dtype=object, count=photons.shape[0])


def valid_photon_prefix(packed):
    """Number of leading records in ``packed`` that are real events.

    ``packed`` is a (possibly partial) capture buffer that was prefilled with
    ``SENTINEL_U64``; events are DMA'd strictly in order, so the valid events
    are exactly the prefix before the first sentinel record.
    """
    x = np.asarray(packed)
    if x.dtype != PHOTON_V2_PACKED_DTYPE:
        x = np.frombuffer(x.tobytes(), dtype=PHOTON_V2_PACKED_DTYPE)
    s = x['hi'] == SENTINEL_U64
    return int(np.argmax(s)) if s.any() else x.shape[0]


def unpack_postage(raw, n_stamps=None):
    """Unpack raw postage DMA memory into a complex64 array (n, 128).

    raw: uint32 array or bytes of packed IQ words (real[15:0], imag[31:16],
    int16 each). Any trailing partial stamp is dropped; ``n_stamps`` clips
    the result.
    """
    x = np.asarray(raw)
    if x.dtype != np.uint32:
        x = np.frombuffer(x.tobytes(), dtype=np.uint32)
    n = x.size // POSTAGE_SAMPLES
    if n_stamps is not None:
        n = min(n, int(n_stamps))
    w = x[:n * POSTAGE_SAMPLES]
    real = (w & 0xffff).astype(np.uint16).view(np.int16).astype(np.float32)
    imag = (w >> 16).astype(np.uint16).view(np.int16).astype(np.float32)
    return (real + 1j * imag).astype(np.complex64).reshape(n, POSTAGE_SAMPLES)


def us_to_holdoff(us, version=LIVE_RECORD_VERSION):
    """Convert a trigger holdoff in microseconds to visit cycles.

    One cycle is one 2 us visit. Rounds up (the holdoff is never shorter
    than requested) and clips to the 8-bit field. ``version`` is accepted
    for older callers and must be 3.
    """
    return int(min(255, max(0, math.ceil(us / holdoff_cycle_us(version)))))


class CaptureTimeout(TimeoutError):
    """A capture did not complete in time.

    Whatever DID land is attached (``photons``/``headers`` for photon
    captures, ``stamps`` for postage). Nothing is lost: buffers whose DMA
    addresses remain queued in the gateware are parked on the driver and
    resume as the start of the next capture call. (These capture methods
    do not use the DMAControl flush bit, so they neither force a partial
    chunk to complete nor retire a queued address.)
    """

    def __init__(self, msg, photons=None, headers=None, stamps=None):
        super().__init__(msg)
        self.photons = photons
        self.headers = headers
        self.stamps = stamps


class TriggerRegisters:
    """Word offsets (into the s_axi_ctrl bank) from the amaranth CSR map.

    32-bit words; multiply by 4 for the byte offset read()/write() take.
    Generated map: rtl/mkidaranth/integration.v.json in the gateware tree.
    ``_Reg`` is the older, private name for this class and stays as an alias.
    """
    CHUNK_SAMPLER = 0        # 4 words: chunk_header, 121 bits, READ HAS SIDE EFFECTS
    TRIGGER_CONTROL = 4      # 2 words: input_gate[0], config[37:1]
    POSTAGE_CONTROL = 6      # 2 words
    VALVE_CONTROL = 8        # trigger[1:0], cuber[3:2], stamper[5:4]
    VALVE_STATUS = 9
    INTERRUPT_STATUS = 10    # dropped, dropped_postage, fault, fault_postage, halfchunk, fullchunk
    INTERRUPT_ENABLE = 11
    BASELINE_CONTROL = 12    # enable[0], shift[4:1]
    BASELINE_HOLDOFF = 13    # n[15:0], visit-count units
    BASELINE_READ = 14       # bin[10:0]
    BASELINE_VALUE = 15      # baseline[15:0], RO, <=2us stale
    RECORD_VERSION = 16      # byte offset 0x40: version[7:0], lanes[11:8],
                             # beat_bits[15:12]. Appended after every other
                             # trigger CSR, so no earlier offset moved.
    # Present from the eventq64 gateware on; the words read 0 before that.
    DROP_COUNTERS = 20       # 4 words: queue lane0, queue lane1, output lane0, output lane1
    QUEUE_STATUS = 24        # depth[7:0], high_water lane0[15:8], lane1[23:16], READ RESTARTS THE MARKS
    TRIG_DMA = 4096
    POSTAGE_DMA = 4352
    # HuskyDMA bank layout (relative to bank base)
    DMA_ADDRESS_FIFO = 0     # 4 words: address[47:0], depth[55:48], count[63:56], lowmark[71:64]
    DMA_CONTROL = 4          # buffer_size[23:0], flush[24], fault[25]
    DMA_INPUT_FIFO = 6       # 2 words
    DMA_DEBUG = 8            # 2 words


_Reg = TriggerRegisters


class ValvePosition:
    OPEN = 0b00
    CLOSED = 0b01
    DUMP = 0b10


class _HuskyDMA:
    """One chunked DMA engine (TriggerDMA or PostageDMA bank)."""

    def __init__(self, parent, base_word):
        self._p = parent
        self._b = base_word

    def _rd_multi(self, word, n):
        v = 0
        for i in range(n):
            v |= self._p.read((self._b + word + i) * 4) << (32 * i)
        return v

    @property
    def buffer_size(self):
        return self._rd_multi(_Reg.DMA_CONTROL, 1) & 0xffffff

    @property
    def fault(self):
        return bool(self._rd_multi(_Reg.DMA_CONTROL, 1) >> 25 & 1)

    @property
    def fifo_count(self):
        v = self._rd_multi(_Reg.DMA_ADDRESS_FIFO, 4)
        return (v >> 56) & 0xff

    @property
    def fifo_depth(self):
        v = self._rd_multi(_Reg.DMA_ADDRESS_FIFO, 4)
        return (v >> 48) & 0xff

    def fifo_ready(self):
        v = self._rd_multi(_Reg.DMA_ADDRESS_FIFO, 4)
        return ((v >> 56) & 0xff) < ((v >> 48) & 0xff)

    def completed(self):
        """True when no queued buffer remains and the engine is idle at a wait state.

        `data_wait_mid` (bit 17) counts as a wait state: an engine parked
        mid-chunk waiting for input is drained-and-idle from the driver's
        point of view, and excluding it made a parked engine read
        completed=False forever and spuriously trip the buffer-size drain
        guard (gateware analysis 2026-08-11).
        """
        if self.fifo_count != 0:
            return False
        dbg = self._rd_multi(_Reg.DMA_DEBUG, 2)
        address_wait = (dbg >> 14) & 1
        data_wait = (dbg >> 13) & 1
        data_wait_mid = (dbg >> 17) & 1
        return bool(address_wait or data_wait or data_wait_mid)

    @property
    def tx_threshold(self):
        """Input-FIFO occupancy needed before a burst starts (low 16 bits).

        Powers on at 0: a burst then starts on the first event and trickles
        beat-by-beat, holding the single-issuance SASD crossbar — which
        locks out the other HP0 masters (postage, sweeps) for up to a full
        burst time, and a mid-burst input cut wedges all three permanently.
        128 (one full burst of events) makes bursts atomic.

        Two-read protocol (amaranth-soc multi-word register): the 48-bit
        InputFIFO register snapshots on the read of word 0, and a read of
        word 1 alone returns a stale shadow — 0 forever if word 0 was never
        read. Word 0 is {count[31:16], depth[15:0]}, word 1 the threshold.
        """
        self._rd_multi(_Reg.DMA_INPUT_FIFO, 1)  # snapshot
        return self._rd_multi(_Reg.DMA_INPUT_FIFO + 1, 1) & 0xffff

    @property
    def input_fifo_count(self):
        """Events waiting in the input FIFO (word 0 bits [31:16])."""
        return (self._rd_multi(_Reg.DMA_INPUT_FIFO, 1) >> 16) & 0xffff

    @tx_threshold.setter
    def tx_threshold(self, value):
        # Absolute write, never read-modify-write: reads of this word do not
        # return the threshold (readback gives 0 right after a write), so an
        # RMW folds whatever the read DID return into the high bits — the
        # third register on this build to punish RMW against unverified read
        # semantics (VALVE_CONTROL and the tap-gate GPIO were the others).
        self._p.write((self._b + _Reg.DMA_INPUT_FIFO + 1) * 4,
                      int(value) & 0xffff)

    @property
    def burst_count(self):
        """Free-running 16-bit count of completed DMA bursts (Debug reg).

        One burst is 2048 bytes (128 events) on the trigger engine and
        512 bytes (one postage stamp) on the postage engine. Take deltas
        modulo 2**16 to count data landed in memory.
        """
        return (self._rd_multi(_Reg.DMA_DEBUG, 2) >> 21) & 0xffff

    def push_buffer(self, buf, timeout=1.0):
        """Queue a pynq buffer (its full nbytes = one chunk) for DMA fill.

        Changing chunk size while buffers are in flight waits for the engine
        to drain first, mirroring the verified simulation harness sequence.
        """
        if buf.nbytes != self.buffer_size:
            t0 = time.time()
            while not self.completed():
                if time.time() - t0 > timeout:
                    raise TimeoutError('DMA engine did not drain before buffer_size change')
        self._p.write((self._b + _Reg.DMA_CONTROL) * 4, buf.nbytes & 0xffffff)
        t0 = time.time()
        while not self.fifo_ready():
            if time.time() - t0 > timeout:
                raise TimeoutError('DMA address FIFO full')
        addr = int(buf.physical_address) | (1 << 64)  # lowmark=1 in bits [71:64]
        for i in range(4):
            self._p.write((self._b + _Reg.DMA_ADDRESS_FIFO + i) * 4,
                          (addr >> (32 * i)) & 0xffffffff)

    def flush(self):
        """Set the DMAControl flush bit.

        Implemented in gateware from the trigfix build (Gen3builds 85d4087)
        on: everything buffered is written out, the last burst is completed
        with all-ones pad records (the buffer sentinel), the buffer in use is
        retired so later data goes to the next queued address, and the bit
        clears itself. From the flushack build (8aa855b) the bit clears only
        after the memory has acknowledged every burst, so the buffer can be
        read as soon as the bit reads 0. With data buffered and no address
        queued the bit stays set until one is pushed.

        Nothing in this class calls it: the capture methods park buffers
        instead of flushing, and gen3d's photon drain depends on that.
        """
        self._p.write((self._b + _Reg.DMA_CONTROL) * 4,
                      (self.buffer_size & 0xffffff) | (1 << 24))

    @property
    def flush_pending(self):
        """True while a flush has been asked for and is not yet complete.

        The bit clears itself when the flush is done, and done means every
        burst written so far has been acknowledged by the memory, so the
        buffers can be read once this is False. What a flush does depends on
        what the DMA holds when it is set:

          * records waiting, a buffer in use or queued: they are written,
            the burst is completed with all-ones records, the buffer is
            retired, and the bit clears when the last burst is acknowledged;
          * nothing waiting and no buffer in use: no address is taken and
            nothing is written. The bit clears as soon as the bursts of the
            previous buffer are acknowledged, at once if none is outstanding;
          * records waiting and no address queued: the bit stays set until
            an address is pushed.
        """
        return bool(self._rd_multi(_Reg.DMA_CONTROL, 1) >> 24 & 1)


class TriggerSubsystemV2(DefaultIP):
    """Control-bank driver for the amaranth trigger subsystem.

    pynq instantiates one object per mapped slave interface; the full driver
    surface is only meaningful on the ``s_axi_ctrl`` segment (trigger CSRs +
    both DMA engines). The cuber banks (``s_axi_ctrl_slow``/``s_axi_cube``)
    get a thin instance you can poke with read()/write() directly.
    """

    bindto = [
        'xilinx.com:module_ref:trigger_subsystem:1.0',
        'xilinx.com:module_ref:trigger_subsystem_100g:1.0',
    ]

    N_CHANNELS = 2048
    EVENT_BYTES = 16

    def __init__(self, description):
        super().__init__(description=description)
        ip_type = str((description or {}).get('type', '')) if isinstance(description, dict) else ''
        self._is_eth_100g = 'trigger_subsystem_100g' in ip_type
        self._init_state()

    @property
    def is_eth_100g(self):
        """True on ETH_100G=1 overlays where photons and postage stream over 100GbE."""
        return bool(getattr(self, '_is_eth_100g', False))

    def _init_state(self):
        """Driver-side state, separated from DefaultIP construction."""
        if self.is_eth_100g:
            self.trigger_dma = None
            self.postage_dma = None
        else:
            self.trigger_dma = _HuskyDMA(self, _Reg.TRIG_DMA)
            self.postage_dma = _HuskyDMA(self, _Reg.POSTAGE_DMA)
        # Buffers whose DMA addresses are still queued in the gateware after
        # a timed-out capture (the capture methods do not flush, so they are
        # not retired). Oldest first; entries are (pynq_buffer,
        # n_already_taken). The next capture resumes them as its first
        # chunks/stamps. gen3d reads and writes this list.
        self._inflight = []
        self._postage_inflight = None
        self._postage_100g_active = {}
        self._postage_100g_lanes = set()
        self._postage_100g_prev_stamper = None
        self._in_postage_100g_update = False
        # Shadow of the last programmed per-channel trigger config, so
        # capture_postage / enable_postage_100g can toggle postage without
        # losing prior threshold/holdoff/enable or allowing stray postage bins.
        self._thr_shadow = np.zeros(self.N_CHANNELS, np.int32)
        self._hold_shadow = np.zeros(self.N_CHANNELS, np.int32)
        self._en_shadow = np.zeros(self.N_CHANNELS, bool)
        self._postage_shadow = np.zeros(self.N_CHANNELS, bool)
        self._shadow_valid = np.zeros(self.N_CHANNELS, bool)
        # The config field (bits [37:1] of TriggerControl) of the last
        # channel this object programmed, or None before the first. The
        # input_gate setter needs it: see there.
        self._last_config_word = None
        self._warned_blind_gate = False
        # {version, lanes, beat_bits} once probed or declared. The version
        # in force is 3 either way; probing checks the bitstream agrees.
        self._record_version_info = None

    # ---------- record version ----------
    @property
    def record_version(self):
        """Photon record version in force: always 3 on this branch."""
        return LIVE_RECORD_VERSION

    @property
    def record_version_info(self):
        """{version, lanes, beat_bits} once known, else None."""
        return self._record_version_info

    def probe_record_version(self):
        """Read the RecordVersion CSR (byte offset 0x40) and cache it.

        Raises RuntimeError unless the word decodes to exactly what the
        supported build reports (version 3, 2 lanes, 10 beat bits): this
        driver programs no other geometry, so a bitstream that says anything
        else must not be driven with it.
        """
        word = self.read(RECORD_VERSION_OFFSET)
        info = decode_record_version(word)
        if info != STAGE2_RECORD_VERSION:
            raise RuntimeError(
                f'RecordVersion CSR reads {word:#010x} -> record version '
                f'{info["version"]}, lanes {info["lanes"]}, beat_bits '
                f'{info["beat_bits"]}; this driver supports only '
                f'{STAGE2_RECORD_VERSION}')
        self._record_version_info = info
        return info

    @property
    def postage_geometry(self):
        """{leadin, length} of this build's postage stamps, read from the CSR.

        ``leadin`` samples of a stamp come before the visit on which the
        trigger flagged the event. 64 from the rev1209 build on, 8 before it
        (see recordfmt.decode_postage_geometry, and POSTAGE_PRETRIGGER for
        why 8 left the pulse out of its own stamp).
        """
        return decode_postage_geometry(self.read(RECORD_VERSION_OFFSET))

    def set_record_version(self, version):
        """Declare the record version without touching the bus.

        The geometry comes from mkidgen3.recordfmt and is never restated
        here: a second copy of {lanes, beat_bits} could drift out of step
        with trigger_lane() and nothing would notice. Raises ValueError for
        any version but 3, the only one this branch drives.
        """
        self._record_version_info = record_info(version)

    @property
    def photon_dtype(self):
        """Unpacked record dtype for the format this overlay emits."""
        return photon_dtype(self.record_version)

    def unpack(self, packed, out=None, n=0):
        """Unpack captured records in this overlay's format."""
        return unpack_photons(packed, self.record_version, out=out, n=n)

    # ---------- chunk header ----------
    def read_chunk_header(self):
        """Read (and CLEAR - this advances the read tag and clears the sticky
        dropped/fault/empty latches) the chunk sampler.

        Returns a dict with secs/ns/subns (PPS time), time_ns, absolute
        cycle, next read tag, and the dropped/fault/empty flags accumulated
        since the previous header read.
        """
        w = [self.read((_Reg.CHUNK_SAMPLER + i) * 4) for i in range(4)]
        v = w[0] | (w[1] << 32) | (w[2] << 64) | (w[3] << 96)
        secs = v & 0xffffffff
        ns = (v >> 32) & 0xffffffff
        subns = (v >> 64) & 0xff
        cycle = (v >> 72) & ((1 << 44) - 1)
        read = (v >> 116) & 0x3
        return dict(secs=secs, ns=ns, subns=subns,
                    time_ns=secs * 1_000_000_000 + ns + subns / 256,
                    cycle=cycle, read=read,
                    dropped=bool((v >> 118) & 1),
                    fault=bool((v >> 119) & 1),
                    empty=bool((v >> 120) & 1))

    # ---------- trigger configuration ----------
    def configure_channel(self, bin, threshold, holdoff, postage=False, enabled=True):
        """Program one channel. threshold is a raw signed 16-bit phase,
        holdoff in visit cycles (0-255). A visit is 2 us; use
        us_to_holdoff(us) to convert."""
        b = int(bin) & 0x7ff
        if not hasattr(self, '_postage_shadow'):
            self._postage_shadow = np.zeros(self.N_CHANNELS, bool)
        if (self.is_eth_100g and getattr(self, '_postage_100g_active', None)
                and not getattr(self, '_in_postage_100g_update', False)
                and bool(postage) != bool(self._postage_shadow[b])):
            raise RuntimeError(
                f'Cannot mutate postage flag on bin {b} while 100GbE postage is active; '
                'call disable_postage_100g() or enable_postage_100g() to change postage membership.'
            )
        self._thr_shadow[b] = int(threshold)
        self._hold_shadow[b] = int(holdoff)
        self._en_shadow[b] = bool(enabled)
        self._postage_shadow[b] = bool(postage)
        self._shadow_valid[b] = True
        cw = (int(bin) & 0x7ff) \
            | ((int(threshold) & 0xffff) << 11) \
            | ((int(holdoff) & 0xff) << 27) \
            | ((1 << 35) if postage else 0) \
            | ((1 << 36) if enabled else 0)
        self._write_trigger_control(self.input_gate, cw)
        self._last_config_word = cw

    def _write_trigger_control(self, gate, config_word, gate_only=False):
        """Commit TriggerControl: input_gate[0], config[37:1], gate_only[38].

        Both words, low first. amaranth-soc holds word 0 in a shadow and
        commits the whole register on the write of its last word, and that
        commit strobes every field at once: the gate takes ``gate`` and the
        config RAM row of the bin named in ``config_word`` is rewritten.

        ``gate_only`` sets bit 38, which gateware from the rev1208 build on
        (the first released build with the drop counters) takes to mean
        "commit the gate and ignore the config field". Older gateware has no
        such bit and ignores it, so ``config_word`` must still be harmless.
        """
        val = (int(gate) & 1) | (int(config_word) << 1) | ((1 << 38) if gate_only else 0)
        self.write(_Reg.TRIGGER_CONTROL * 4, val & 0xffffffff)
        self.write((_Reg.TRIGGER_CONTROL + 1) * 4, (val >> 32) & 0xffffffff)

    def configure(self, thresholds, holdoffs, enabled=True, postage_channels=()):
        """Program all 2048 channels. thresholds: raw int16 array; holdoffs:
        cycles array; enabled: bool or per-channel bool array."""
        thresholds = np.asarray(thresholds).astype(int)
        holdoffs = np.asarray(holdoffs).astype(int)
        if thresholds.size != self.N_CHANNELS or holdoffs.size != self.N_CHANNELS:
            raise ValueError(f'need {self.N_CHANNELS} thresholds and holdoffs')
        en = np.broadcast_to(np.asarray(enabled, dtype=bool), (self.N_CHANNELS,))
        pset = set(int(p) for p in postage_channels)
        if (self.is_eth_100g and getattr(self, '_postage_100g_active', None)
                and not getattr(self, '_in_postage_100g_update', False)):
            if not hasattr(self, '_postage_shadow'):
                self._postage_shadow = np.zeros(self.N_CHANNELS, bool)
            cur_pset = set(int(c) for c in np.flatnonzero(self._postage_shadow))
            if pset != cur_pset:
                raise RuntimeError(
                    'Cannot mutate postage channel membership in configure() while 100GbE postage is active; '
                    'call disable_postage_100g() or enable_postage_100g() first.'
                )
        for b in range(self.N_CHANNELS):
            self.configure_channel(b, thresholds[b], holdoffs[b],
                                   postage=b in pset, enabled=bool(en[b]))

    @property
    def input_gate(self):
        return self.read(_Reg.TRIGGER_CONTROL * 4) & 1

    @input_gate.setter
    def input_gate(self, value):
        """Set the input gate without changing any channel's configuration.

        The gate shares its register with the write-only per-channel config
        field, and the register has a single write strobe (TriggerControl in
        rtl/mkidaranth trigger_peripheral.py): every commit that can change
        the gate also writes one row of the config RAM, taking the bin and
        the row from the same write. There is no gate-only write. Writing
        zeros in the config field, as this setter used to, programmed bin 0
        with threshold 0, holdoff 0 and enabled = 0 each time the gate moved.

        So the commit carries the config word this object wrote last, which
        rewrites that one channel with what it already holds. It also sets
        the gate_only bit, which newer gateware honours by not writing the
        config row at all (see _write_trigger_control).

        Before this object has programmed any channel it knows no row to
        repeat, and the config RAM cannot be read back. A request that does
        not change the gate then writes nothing. One that does writes a zero
        config word. On gateware with gate_only (detected through
        has_drop_counters, which arrived in the same build) that is ignored.
        On older gateware it writes bin 0 as all zeros, which is the power-on
        content of the RAM and so a no-op on a freshly loaded bitstream; if
        an earlier driver object had configured bin 0, that channel is
        disabled until it is programmed again, and a warning says so.
        """
        gate = 1 if value else 0
        word = getattr(self, '_last_config_word', None)
        if word is None:
            if (self.input_gate & 1) == gate:
                return
            if (not self.has_drop_counters
                    and not getattr(self, '_warned_blind_gate', False)):
                self._warned_blind_gate = True
                _logger.warning(
                    'input_gate set to %d before this driver object programmed '
                    'any channel: the same register write also programs one '
                    'config row, and with none known it writes bin 0 as '
                    'disabled. That matches a freshly loaded bitstream; if '
                    'bin 0 was configured earlier, program it again.', gate)
            word = 0
        self._write_trigger_control(gate, word, gate_only=True)

    # ---------- valves ----------
    @property
    def valve_status(self):
        v = self.read(_Reg.VALVE_STATUS * 4)
        return dict(trigger=v & 3, cuber=(v >> 2) & 3, stamper=(v >> 4) & 3)

    def set_valves(self, trigger=None, cuber=None, stamper=None):
        """Move valves via a software shadow, never a hardware read-back.

        VALVE_CONTROL's read semantics are unverified; a read-modify-write
        against a register that reads garbage (or aliases VALVE_STATUS)
        writes that garbage into the reserved bits [31:6] and can leave a
        field in a position nobody asked for. The shadow starts at the
        power-on value (all fields OPEN = 0), so the first write is exact.
        """
        cur = getattr(self, '_valve_shadow', 0)
        for shift, val in ((0, trigger), (2, cuber), (4, stamper)):
            if val is not None:
                cur = (cur & ~(3 << shift)) | ((val & 3) << shift)
        self._valve_shadow = cur & 0x3f
        self.write(_Reg.VALVE_CONTROL * 4, self._valve_shadow)

    # ---------- interrupts ----------
    @property
    def interrupt_status(self):
        v = self.read(_Reg.INTERRUPT_STATUS * 4)
        keys = ('dropped', 'dropped_postage', 'fault', 'fault_postage', 'halfchunk', 'fullchunk')
        return {k: bool((v >> i) & 1) for i, k in enumerate(keys)}

    def enable_interrupts(self, **kw):
        keys = ('dropped', 'dropped_postage', 'fault', 'fault_postage', 'halfchunk', 'fullchunk')
        v = self.read(_Reg.INTERRUPT_ENABLE * 4)
        for i, k in enumerate(keys):
            if k in kw:
                v = (v & ~(1 << i)) | (int(bool(kw[k])) << i)
        self.write(_Reg.INTERRUPT_ENABLE * 4, v)

    # ---------- baseline filter ----------
    @property
    def baseline_enabled(self):
        return bool(self.read(_Reg.BASELINE_CONTROL * 4) & 1)

    def configure_baseline(self, enable=True, shift=10, holdoff_us=0):
        """Enable the per-channel baseline tracker.

        shift: IIR pole, alpha = 2**-shift at the 500 kHz visit rate
        (shift=10 is about 78 Hz). holdoff_us: extra post-pulse gating beyond
        the trigger holdoff, for qp recombination tails. The API is in
        microseconds; the CSR stores 2 us visit counts, rounded up.
        """
        holdoff_visits = math.ceil(float(holdoff_us) / holdoff_cycle_us())
        self.write(_Reg.BASELINE_HOLDOFF * 4,
                   min(0xffff, max(0, holdoff_visits)))
        self.write(_Reg.BASELINE_CONTROL * 4,
                   (1 if enable else 0) | ((int(shift) & 0xf) << 1))

    def baseline(self, bin):
        """Spot-read one channel's current baseline (<= 2 us stale)."""
        self.write(_Reg.BASELINE_READ * 4, int(bin) & 0x7ff)
        v = self.read(_Reg.BASELINE_VALUE * 4) & 0xffff
        return int(np.int16(v))

    # ---------- loss accounting (eventq64 gateware and later) ----------
    @property
    def has_drop_counters(self):
        """True if this bitstream has the DropCounters and QueueStatus
        registers (a per-lane event queue ahead of the peak estimator).

        Detected once per driver instance from QueueStatus.depth, which is
        nonzero only when the queue exists. The read is safe on every
        bitstream that binds this driver: the trigger subsystem's AXI bridge
        answers any word in the s_axi_ctrl bank after a fixed three clocks,
        and words that hold no register read 0. The detection read restarts
        the queue high-water marks once.
        """
        cached = getattr(self, '_has_drop_counters', None)
        if cached is None:
            cached = (int(self.read(_Reg.QUEUE_STATUS * 4)) & 0xff) != 0
            self._has_drop_counters = cached
        return cached

    @property
    def drop_counters(self):
        """Events lost in the trigger core, by cause and lane (lane =
        bin & 1), or None on a bitstream without the registers.

        Returns dict(queue=(lane0, lane1), output=(lane0, lane1)). Each value
        is a free-running 32-bit count that wraps and is never cleared, so
        take differences modulo 2**32. The four come from the same clock:
        reading the first word latches the other three, so the words are read
        in ascending order.

        queue:  the event finalized while the lane's event queue was full.
        output: the record was ready while the previous one had not been
                accepted (back-pressure from the DMA or cuber path).

        The chunk header ``dropped`` flag is set by either cause.
        """
        if not self.has_drop_counters:
            return None
        w = [int(self.read((_Reg.DROP_COUNTERS + i) * 4)) & 0xffffffff for i in range(4)]
        return dict(queue=(w[0], w[1]), output=(w[2], w[3]))

    @property
    def queue_status(self):
        """Event queue depth and per-lane high-water marks, or None on a
        bitstream without the registers.

        Returns dict(depth=int, high_water=(lane0, lane1)). A mark is the
        most entries the lane's queue has held, 0 to depth + 1, since this
        register was last read. READING RESTARTS THE MARKS from the present
        level, so give the register a single reader while a stream is live.
        """
        if not self.has_drop_counters:
            return None
        v = int(self.read(_Reg.QUEUE_STATUS * 4))
        return dict(depth=v & 0xff, high_water=((v >> 8) & 0xff, (v >> 16) & 0xff))

    # ---------- photon capture ----------
    @property
    def parked_chunks(self):
        """Number of chunk buffers parked by a previous timed-out capture."""
        return len(self._inflight)

    def adopt_parked(self):
        """Take over the parked photon buffers and leave none parked.

        Returns a list of (buffer, taken), oldest first. Each buffer's
        address is still queued in the trigger DMA: the gateware has started
        writing it or will write it next, and it cannot be taken back out of
        the queue. ``taken`` is the number of records of that buffer a
        previous reader has already returned, so the next reader starts
        there.

        The caller now owns the buffers. It must either drain them (and free
        each one once the DMA has moved past it) or hand them back with
        park(). Dropping them would leave the DMA writing into memory nobody
        holds.
        """
        entries, self._inflight = self._inflight, []
        return entries

    def park(self, entries):
        """Hand photon buffers whose addresses are still queued to the driver.

        ``entries`` is a list of (buffer, taken) as adopt_parked returns,
        oldest first. They go behind any buffers already parked, which is
        the order their addresses were queued in. The next capture_photons
        or adopt_parked resumes them.

        Park only buffers whose address the DMA still holds. A buffer the DMA
        has finished with belongs to its reader and should be freed.
        """
        for buffer, taken in entries:
            self._inflight.append((buffer, int(taken)))

    def capture_photons(self, n_chunks=8, events_per_chunk=4096, timeout=10.0,
                        with_headers=False, partial='raise'):
        """Synchronous double-buffered capture of n_chunks chunks.

        Returns a photon array of self.photon_dtype (v3), and the list
        of chunk-header dicts if with_headers. The trigger valve must be OPEN
        and channels configured. events_per_chunk must be a multiple of 128 (one DMA
        burst); a chunk only completes when the gateware has written that
        many events into it.

        Low count rate / timeout behavior: a chunk that never fills cannot
        be force-completed here (this method does not flush), but nothing
        is lost. Buffers are sentinel-prefilled, so on timeout the events
        that already landed in the current chunk are recovered, and buffers
        whose DMA addresses are still queued in the gateware are parked on
        the driver (see parked_chunks) - the next capture_photons call
        resumes them as its first chunks, deduplicating anything already
        recovered. With partial='raise' (default) a CaptureTimeout (a
        TimeoutError subclass) carries the recovered .photons/.headers;
        with partial='return' they are returned normally and a warning is
        logged. On timeout the last header in headers is read at recovery
        time and timestamps the partial chunk.
        """
        if self.is_eth_100g:
            raise RuntimeError(
                'This overlay uses trigger_subsystem_100g (no PS trigger DMA); '
                'configure channels/valves here and receive photons via 100GbE UDP.')
        if not _PYNQ:
            raise RuntimeError('pynq not available')
        if partial not in ('raise', 'return'):
            raise ValueError("partial must be 'raise' or 'return'")
        if (events_per_chunk * self.EVENT_BYTES) % 2048 or events_per_chunk <= 0 \
                or events_per_chunk * self.EVENT_BYTES >= (1 << 24):
            raise ValueError('events_per_chunk must be a positive multiple of 128 '
                             'with chunk size under 16 MB')
        queued = list(self._inflight)   # [(buf, events_already_taken)]
        self._inflight = []
        if queued and queued[0][0].shape[0] != events_per_chunk:
            events_per_chunk = queued[0][0].shape[0]
            _logger.warning('resuming %d parked chunk buffer(s): events_per_chunk '
                            'coerced to %d', len(queued), events_per_chunk)
        resumed = [b for b, _ in queued]   # allocated by an earlier call
        fresh = []   # buffers allocated by this call
        free = []    # completed buffers available for requeue
        out, headers = [], []

        def _queue_target():
            b = free.pop() if free else None
            if b is None:
                b = allocate(shape=(events_per_chunk, 2), dtype=np.uint64)
                fresh.append(b)
            b[:] = SENTINEL_U64
            b.flush()
            self.trigger_dma.push_buffer(b)
            queued.append((b, 0))

        try:
            try:
                self.read_chunk_header()  # clear latches, learn starting read tag
                for i in range(n_chunks):
                    while len(queued) < min(2, n_chunks - i):
                        _queue_target()
                    cur, skip = queued[0]
                    t0 = time.time()
                    while self.trigger_dma.fifo_count > len(queued) - 1 \
                            or not (self.interrupt_status['fullchunk']
                                    or self.trigger_dma.completed()):
                        if time.time() - t0 > timeout:
                            raise CaptureTimeout(
                                f'chunk {i} did not complete '
                                f'(status={self.interrupt_status})')
                        time.sleep(0.001)
                    queued.pop(0)
                    cur.invalidate()
                    hdr = self.read_chunk_header()
                    headers.append(hdr)
                    if hdr['fault']:
                        _logger.warning('trigger DMA fault flagged in chunk %d', i)
                    if hdr['dropped']:
                        _logger.warning('events dropped in chunk %d', i)
                    out.append(self.unpack(np.array(cur))[skip:])
                    free.append(cur)
            except TimeoutError as e:
                # Recover events that already landed in the head buffer; the
                # buffers stay queued in the gateware and are parked in the
                # finally block below.
                n_partial = 0
                if queued:
                    cur, skip = queued[0]
                    cur.invalidate()
                    k = valid_photon_prefix(np.array(cur))
                    if k > skip:
                        out.append(self.unpack(np.array(cur)[:k])[skip:])
                        n_partial = k - skip
                        queued[0] = (cur, k)
                    headers.append(self.read_chunk_header())
                photons = (np.concatenate(out) if out
                           else np.zeros(0, dtype=self.photon_dtype))
                _logger.warning(
                    'capture timed out after %d/%d chunks; recovered %d events '
                    'from the partial chunk; %d buffer(s) parked for the next '
                    'capture', len(out) - (1 if n_partial else 0), n_chunks,
                    n_partial, len(queued))
                if partial == 'return':
                    return (photons, headers) if with_headers else photons
                raise CaptureTimeout(str(e), photons=photons,
                                     headers=headers) from None
            photons = np.concatenate(out) if out else np.zeros(0, dtype=self.photon_dtype)
            return (photons, headers) if with_headers else photons
        finally:
            # Park buffers whose addresses the gateware still holds; free the
            # rest. Parked buffers must outlive this call - the DMA will
            # eventually write to them.
            self._inflight = queued
            parked = set(id(b) for b, _ in queued)
            for b in fresh + resumed:
                if id(b) not in parked:
                    b.freebuffer()

    # ---------- postage capture ----------
    def _postage_control_write(self, lane_counts):
        """Write PostageControl.count (3 bits per lane; the register keeps
        four slots, of which lanes 0 and 1 are wired). Both CSR words must be
        written: amaranth-soc commits a multi-word register on the write of
        its last word."""
        w = 0
        for lane, n in lane_counts.items():
            w |= (int(n) & 0x7) << (3 * int(lane))
        self.write(_Reg.POSTAGE_CONTROL * 4, w)
        self.write((_Reg.POSTAGE_CONTROL + 1) * 4, 0)

    def _postage_status(self):
        """Read PostageControl status bits.

        NOTE: reading word 0 latches the register shadow and clears the
        per-lane dropped bits (read side effect in the gateware).
        """
        w0 = self.read(_Reg.POSTAGE_CONTROL * 4)
        w1 = self.read((_Reg.POSTAGE_CONTROL + 1) * 4)
        v = (w0 & 0xffffffff) | ((w1 & 0xffffffff) << 32)
        counts = tuple((w0 >> (3 * i)) & 0x7 for i in range(4))
        return dict(counts=counts, dropped=(v >> 12) & 0xffff, fault=(v >> 28) & 0xffff,
                    flushed=(v >> 44) & 0xf)

    def capture_postage(self, bins, n_stamps=16, timeout=10.0,
                        threshold=None, holdoff=None, partial='raise'):
        """Capture postage stamps (raw IQ waveform snippets) around triggers.

        Each stamp is 128 complex samples of one channel at the 2 us visit
        rate (a 256 us window), captured whenever that channel's trigger
        fires. Returns a complex64 array of shape (n_captured, 128).

        The stamp starts ``postage_geometry['leadin']`` visits before the
        visit on which the trigger flagged the channel: 64 from the rev1209
        build on, 8 before it. The trigger flags later than the pulse edge
        appears in the IQ stream, by about 11 visits with the unity bank and
        more with a longer matched filter. With a lead in of 64 the edge is
        between about sample 24 and sample 53. With 8 the stamp starts a few
        visits AFTER the edge that fired it and does not contain that edge
        (see the note at POSTAGE_PRETRIGGER).

        bins: a channel number or a sequence of them, at most 4 per lane
        (lane = bin % 2). GATEWARE
        LIMITATION: stamps carry no channel or
        cycle metadata in memory (the RTL generates it but never routes it
        to the DMA), so with more than one bin enabled stamps cannot be
        attributed to channels - use one bin at a time unless attribution
        does not matter. The pre-trigger samples of the very first stamp
        per lane may contain stale data from before the engines started.

        threshold/holdoff: scalar or per-bin sequences; default to the
        values last programmed via configure_channel()/configure(). The
        channels are temporarily forced enabled with the postage flag set,
        and restored afterward.

        Timeout: mirrors capture_photons - stamps already landed are
        recovered; with partial='raise' (default) they ride on a
        CaptureTimeout as .stamps, with partial='return' they are returned.
        A partially filled buffer stays queued in the gateware (this method
        does not flush) and resumes on the next capture_postage call.
        """
        if self.is_eth_100g:
            raise RuntimeError(
                'This overlay uses trigger_subsystem_100g (no PS postage DMA); '
                'use enable_postage_100g() and receive labeled stamps via 100GbE UDP.')
        if not _PYNQ:
            raise RuntimeError('pynq not available')
        if partial not in ('raise', 'return'):
            raise ValueError("partial must be 'raise' or 'return'")
        bins = [int(bins)] if np.isscalar(bins) else [int(b) for b in bins]
        if not bins or len(set(bins)) != len(bins):
            raise ValueError('bins must be a non-empty set of distinct channels')
        lanes = {}
        for b in bins:
            if not 0 <= b < self.N_CHANNELS:
                raise ValueError(f'bin {b} out of range')
            lanes.setdefault(trigger_lane(b), []).append(b)
        if any(len(v) > POSTAGE_MAX_PER_LANE for v in lanes.values()):
            raise ValueError(f'at most {POSTAGE_MAX_PER_LANE} postage bins '
                             f'per lane (lane = bin % {TRIGGER_LANES})')
        if len(bins) > 1:
            _logger.warning('multiple postage bins enabled: stamps carry no '
                            'channel metadata and cannot be attributed')
        n_stamps = int(n_stamps)
        if not 0 < n_stamps < (1 << 24) // POSTAGE_STAMP_BYTES:
            raise ValueError('n_stamps must be in [1, 32767]')

        def _per_bin(val, name, shadow):
            if val is None:
                missing = [b for b in bins if not self._shadow_valid[b]]
                if missing:
                    raise ValueError(f'{name} not given and channel(s) '
                                     f'{missing} were never configured')
                return {b: int(shadow[b]) for b in bins}
            if np.isscalar(val):
                return {b: int(val) for b in bins}
            val = [int(v) for v in val]
            if len(val) != len(bins):
                raise ValueError(f'{name} must be scalar or one per bin')
            return dict(zip(bins, val))

        thr = _per_bin(threshold, 'threshold', self._thr_shadow)
        hold = _per_bin(holdoff, 'holdoff', self._hold_shadow)
        orig_en = {b: bool(self._en_shadow[b]) if self._shadow_valid[b] else True
                   for b in bins}

        if self._postage_inflight is not None:
            buf, done = self._postage_inflight
            self._postage_inflight = None
            pushed = True   # its address is still queued in the gateware
            capacity = buf.size // POSTAGE_SAMPLES
            if n_stamps > capacity - done:
                _logger.warning('resuming parked postage buffer: n_stamps '
                                'clipped to %d', capacity - done)
                n_stamps = capacity - done
        else:
            buf = allocate(shape=(n_stamps * POSTAGE_SAMPLES,), dtype=np.uint32)
            done = 0
            pushed = False
        capacity = buf.size // POSTAGE_SAMPLES
        prev_stamper = self.valve_status['stamper']
        b0 = self.postage_dma.burst_count
        timed_out = False
        status = {}
        try:
            if not pushed:
                try:
                    self.postage_dma.push_buffer(buf)
                except TimeoutError:
                    buf.freebuffer()
                    raise
            self.set_valves(stamper=ValvePosition.OPEN)
            for b in bins:
                self.configure_channel(b, thr[b], hold[b], postage=True,
                                       enabled=True)
            self._postage_control_write({l: len(v) for l, v in lanes.items()})
            t0 = time.time()
            while ((self.postage_dma.burst_count - b0) & 0xffff) < capacity - done:
                if time.time() - t0 > timeout:
                    timed_out = True
                    break
                time.sleep(0.005)
        finally:
            # Stop the engines; they finish writing any whole stamps still
            # buffered, then assert their flushed bits.
            self._postage_control_write({})
            mask = 0
            for lane in lanes:
                mask |= 1 << lane
            t0 = time.time()
            status = self._postage_status()
            while (status['flushed'] & mask) != mask and time.time() - t0 < 1.0:
                time.sleep(0.001)
                status = self._postage_status()
            for b in bins:
                self.configure_channel(b, thr[b], hold[b], postage=False,
                                       enabled=orig_en[b])
            self.set_valves(stamper=prev_stamper)
        if (status['flushed'] & mask) != mask:
            _logger.warning('postage engines did not flush cleanly '
                            '(flushed=%#x, expected mask %#x)',
                            status['flushed'], mask)
        if status.get('dropped') or status.get('fault'):
            _logger.warning('postage dropped/fault flagged: %s', status)
        landed = min((self.postage_dma.burst_count - b0) & 0xffff,
                     capacity - done)
        buf.invalidate()
        stamps = unpack_postage(np.array(buf))[done:done + landed]
        if done + landed < capacity:
            # Buffer not full: its DMA address is still queued and is not
            # retired here; park it (keeping it allocated) for the next capture.
            self._postage_inflight = (buf, done + landed)
        else:
            buf.freebuffer()
        if timed_out:
            _logger.warning('postage capture timed out: %d/%d stamps landed; '
                            'buffer parked', landed, n_stamps)
            if partial == 'raise':
                raise CaptureTimeout(
                    f'postage capture: {landed}/{n_stamps} stamps landed',
                    stamps=stamps)
        return stamps

    def enable_postage_100g(self, bins, threshold=None, holdoff=None):
        """Enable labeled postage stamp streaming over 100GbE (ETH_100G=1).

        Up to 4 channels per lane (8 total across lanes 0 and 1) can stream
        simultaneously because ``trigger_subsystem_100g`` + ``eth_postage_pkt``
        embed each stamp's ``bin``, ``cycle``, and ``read`` tag in the UDP header.
        Any previously active 100GbE postage selection is stopped and flushed
        first so lane counts and channel flags cannot mix across selections.
        """
        if not self.is_eth_100g:
            raise RuntimeError(
                'enable_postage_100g() requires a trigger_subsystem_100g overlay; '
                'use capture_postage() on legacy DMA overlays.')
        bins = [int(bins)] if np.isscalar(bins) else [int(b) for b in bins]
        if not bins or len(set(bins)) != len(bins):
            raise ValueError('bins must be a non-empty set of distinct channels')
        lanes = {}
        for b in bins:
            if not 0 <= b < self.N_CHANNELS:
                raise ValueError(f'bin {b} out of range')
            lanes.setdefault(trigger_lane(b), []).append(b)
        if any(len(v) > POSTAGE_MAX_PER_LANE for v in lanes.values()):
            raise ValueError(f'at most {POSTAGE_MAX_PER_LANE} postage bins '
                             f'per lane (lane = bin % {TRIGGER_LANES})')

        if not hasattr(self, '_postage_shadow'):
            self._postage_shadow = np.zeros(self.N_CHANNELS, bool)

        if getattr(self, '_postage_100g_active', None):
            self.disable_postage_100g()

        # Stop and flush any already-running hardware lane or previously timed-out
        # pending flush unconditionally before reconfiguring postage channels or
        # programming new lane counts (H13). On a fresh board (counts==0 and no
        # pending flushes), running_lanes is empty so no wait occurs.
        pre_status = self._postage_status()
        running_lanes = {
            lane for lane in range(TRIGGER_LANES)
            if pre_status['counts'][lane] > 0
        } | set(getattr(self, '_postage_100g_flushing_lanes', ()))
        if running_lanes:
            self._postage_control_write({})
            self._postage_100g_flushing_lanes = set(running_lanes)
            mask = 0
            for lane in running_lanes:
                mask |= 1 << lane
            deadline = time.monotonic() + 1.0
            status = self._postage_status()
            while (status['flushed'] & mask) != mask and time.monotonic() < deadline:
                time.sleep(0.001)
                status = self._postage_status()
            if (status['flushed'] & mask) != mask:
                raise RuntimeError(
                    f'100GbE postage engines did not flush before enabling postage '
                    f'(flushed={status["flushed"]:#x}, expected mask {mask:#x})')
            self._postage_100g_flushing_lanes = set()

        # Reconcile any stray channels programmed with postage=True through
        # configure_channel()/configure() so hardware lane counts strictly match
        # the channels emitting postage visits (H4).
        stray_bins = [int(c) for c in np.flatnonzero(self._postage_shadow) if int(c) not in bins]
        if stray_bins:
            self._in_postage_100g_update = True
            try:
                for c in stray_bins:
                    self.configure_channel(
                        c, int(self._thr_shadow[c]), int(self._hold_shadow[c]),
                        postage=False, enabled=bool(self._en_shadow[c]),
                    )
            finally:
                self._in_postage_100g_update = False

        def _per_bin(val, name, shadow):
            if val is None:
                missing = [b for b in bins if not self._shadow_valid[b]]
                if missing:
                    raise ValueError(f'{name} not given and channel(s) '
                                     f'{missing} were never configured')
                return {b: int(shadow[b]) for b in bins}
            if np.isscalar(val):
                return {b: int(val) for b in bins}
            val = [int(v) for v in val]
            if len(val) != len(bins):
                raise ValueError(f'{name} must be scalar or one per bin')
            return dict(zip(bins, val))

        thr = _per_bin(threshold, 'threshold', self._thr_shadow)
        hold = _per_bin(holdoff, 'holdoff', self._hold_shadow)
        # Snapshot complete per-channel state before applying overrides; unconfigured
        # channels use the gateware config-RAM reset defaults (0, 0, False) (M6).
        orig_cfg = {}
        for b in bins:
            if self._shadow_valid[b]:
                orig_cfg[b] = (
                    int(self._thr_shadow[b]),
                    int(self._hold_shadow[b]),
                    bool(self._en_shadow[b]),
                    True,
                )
            else:
                orig_cfg[b] = (0, 0, False, False)

        self._postage_100g_prev_stamper = self.valve_status['stamper']
        self._postage_100g_active = orig_cfg
        self._postage_100g_lanes = set(lanes.keys())

        self.set_valves(stamper=ValvePosition.OPEN)
        self._in_postage_100g_update = True
        try:
            for b in bins:
                self.configure_channel(b, thr[b], hold[b], postage=True, enabled=True)
        finally:
            self._in_postage_100g_update = False
        self._postage_control_write({l: len(v) for l, v in lanes.items()})
        return {l: list(v) for l, v in lanes.items()}

    def disable_postage_100g(self, bins=None, timeout=1.0):
        """Stop 100GbE postage stamp engines, wait for lane flush, and restore channel flags.

        If ``bins`` is a subset of currently active postage bins, stops and
        flushes active lanes, restores the specified bins, and reprograms the
        hardware lane counts for the remaining active bins so channel assignment
        stays consistent. Raises ``RuntimeError`` if active lanes fail to flush.
        """
        if not self.is_eth_100g:
            raise RuntimeError(
                'disable_postage_100g() requires a trigger_subsystem_100g overlay.')
        pre_status = self._postage_status()
        self._postage_control_write({})
        hw_running = {
            lane for lane in range(TRIGGER_LANES)
            if pre_status['counts'][lane] > 0
        }
        # Preserve any lanes whose previous stop timed out awaiting `flushed` so
        # retrying disable_postage_100g() after CSR count reads 0 still enforces flush (H13).
        active_lanes = (
            set(getattr(self, '_postage_100g_lanes', ()))
            | set(getattr(self, '_postage_100g_flushing_lanes', ()))
            | hw_running
        )
        if active_lanes:
            self._postage_100g_flushing_lanes = set(active_lanes)
            mask = 0
            for lane in active_lanes:
                mask |= 1 << lane
            deadline = time.monotonic() + float(timeout)
            status = self._postage_status()
            while (status['flushed'] & mask) != mask and time.monotonic() < deadline:
                time.sleep(0.001)
                status = self._postage_status()
            if (status['flushed'] & mask) != mask:
                raise RuntimeError(
                    f'100GbE postage engines did not flush within {timeout:.2f} s '
                    f'(flushed={status["flushed"]:#x}, expected mask {mask:#x})')
            self._postage_100g_flushing_lanes = set()

        active_map = dict(getattr(self, '_postage_100g_active', {}))
        restore_bins = list(active_map.keys()) if bins is None else (
            [int(bins)] if np.isscalar(bins) else [int(b) for b in bins]
        )
        self._in_postage_100g_update = True
        try:
            for b in restore_bins:
                if b in active_map:
                    orig_thr, orig_hold, orig_en, orig_valid = active_map[b]
                    self.configure_channel(
                        b, orig_thr, orig_hold, postage=False, enabled=orig_en,
                    )
                    self._shadow_valid[b] = orig_valid
                elif self._shadow_valid[b]:
                    self.configure_channel(
                        b, int(self._thr_shadow[b]), int(self._hold_shadow[b]),
                        postage=False, enabled=bool(self._en_shadow[b]),
                    )
                active_map.pop(b, None)
        finally:
            self._in_postage_100g_update = False

        if active_map:
            rem_lanes = {}
            for b in active_map:
                rem_lanes.setdefault(trigger_lane(b), []).append(b)
            self._postage_100g_active = active_map
            self._postage_100g_lanes = set(rem_lanes.keys())
            self._postage_control_write({l: len(v) for l, v in rem_lanes.items()})
        else:
            if getattr(self, '_postage_100g_prev_stamper', None) is not None:
                self.set_valves(stamper=self._postage_100g_prev_stamper)
            self._postage_100g_active = {}
            self._postage_100g_lanes = set()
            self._postage_100g_prev_stamper = None
