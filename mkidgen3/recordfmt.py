"""Record formats and filter geometry of the firmware this branch drives.

The branch supports one build generation live: BxBChan stage-2 W12 D2-15.

* Photon record **version 3**: every channel is visited every 2 us (500
  kHz), the trigger and the matched filters run on two lanes downstream of
  the phase halfband (``lane = r % 2``), a frame is 1024 beats, the holdoff
  CSR counts 2 us visits, and records carry ``dt`` and ``pileup``.
* Two phase planes, TH2 and D2, each with its own pair of matched filter
  banks: 1024 coefficient sets per lane, 30 taps for TH2 and 15 for D2,
  signed 12-bit Q11 coefficients.

Functions that program the board keep the ``version`` argument they have
always had and accept only 3 (see check_live_version). What stays version
keyed is decoding: v2 records (1 us visits, no ``dt``) are still on disk, so
the time base and the unpackers in mkidgen3.drivers.triggerv2 accept 2 and 3
(see check_version).

This module is numpy-only and imports without pynq, so all of it is
unit-testable off-board.

NOTE the transform peripheral (mkidgen3.drivers.iqtransform) keeps its OWN
4-lane convention: it sits upstream of the halfband on the 4-lane 1 MHz
stream, so its constant table is indexed with ``lane = r % 4`` and
``row = r // 4``, which the fabric derives from the flat index itself.
Nothing in this module applies to it.
"""
from pathlib import Path
from xml.etree import ElementTree

import numpy as np

# --- record version CSR (trigger subsystem, byte offset 0x40) --------------
RECORD_VERSION_OFFSET = 0x40
# The one record version this branch drives on live firmware, and what the
# RecordVersion CSR reads on it.
LIVE_RECORD_VERSION = 3
DEFAULT_RECORD_VERSION = LIVE_RECORD_VERSION
SUPPORTED_RECORD_VERSIONS = (LIVE_RECORD_VERSION,)
STAGE2_RECORD_VERSION = dict(version=3, lanes=2, beat_bits=10)
# Versions whose records can still be decoded from data already on disk.
DECODABLE_RECORD_VERSIONS = (2, 3)


def decode_record_version(word):
    """{version[7:0], lanes[11:8], beat_bits[15:12]} from the CSR word."""
    w = int(word)
    return dict(version=w & 0xff, lanes=(w >> 8) & 0xf,
                beat_bits=(w >> 12) & 0xf)


# Postage stamp geometry of the builds from before the RecordVersion CSR
# reported it: 8 samples ahead of the flagged visit, 128 samples in a stamp.
LEGACY_POSTAGE_LEADIN = 8
LEGACY_POSTAGE_LENGTH = 128


def decode_postage_geometry(word):
    """{leadin, length} of a postage stamp from the RecordVersion CSR word.

    ``leadin`` is the number of samples in the stamp ahead of the visit on
    which the trigger flagged the event (bits [23:16]) and ``length`` the
    number of samples in a stamp (bits [31:24]). Builds from before these
    fields read 0 in both, and had 8 and 128.

    The flag is not the pulse. It comes later than the pulse edge reaches the
    stamp, by about 11 visits with the unity matched filter bank and up to
    about 40 with a filter that peaks late, so the edge sits at about
    ``leadin`` - 11 or earlier. With the old lead in of 8 that is before the
    stamp starts: those stamps do not contain the pulse that fired them.
    """
    w = int(word)
    leadin = (w >> 16) & 0xff
    length = (w >> 24) & 0xff
    if leadin == 0 and length == 0:
        return dict(leadin=LEGACY_POSTAGE_LEADIN, length=LEGACY_POSTAGE_LENGTH)
    return dict(leadin=leadin, length=length)


def check_version(version):
    """Vet a record version for DECODING (unpack, dtype, time base)."""
    v = int(version)
    if v not in DECODABLE_RECORD_VERSIONS:
        raise ValueError(f'unsupported record version {v}; this library '
                         f'decodes {DECODABLE_RECORD_VERSIONS}')
    return v


def check_live_version(version):
    """Vet a record version for anything that programs or reads the board.

    Only the BxBChan stage-2 build is supported live, and it emits v3. Older
    versions stay decodable (see check_version) but are refused here, so a
    driver can never be put into another build's geometry.
    """
    v = int(version)
    if v not in SUPPORTED_RECORD_VERSIONS:
        raise ValueError(f'unsupported record version {v} for live firmware; '
                         f'this driver supports {SUPPORTED_RECORD_VERSIONS}')
    return v


# --- time base of a stored record (decoding: v2 and v3) --------------------
CYCLE_NS_BY_VERSION = {2: 1000, 3: 2000}


def cycle_ns(version):
    """ns per unit of the record's ``cycle`` field (= one visit)."""
    return CYCLE_NS_BY_VERSION[check_version(version)]


# --- trigger geometry of the live build ------------------------------------
HOLDOFF_CYCLE_US = 2        # one count of a holdoff field = one 2 us visit
TRIGGER_LANES = 2
FRAME_BEATS = 1024


def holdoff_cycle_us(version=LIVE_RECORD_VERSION):
    """Microseconds per count of the 8-bit trigger holdoff field."""
    check_live_version(version)
    return HOLDOFF_CYCLE_US


def trigger_lane(bin, version=LIVE_RECORD_VERSION):
    """Lane a channel's records and postage engine live on."""
    check_live_version(version)
    return int(bin) % TRIGGER_LANES


def record_info(version=LIVE_RECORD_VERSION):
    """The canonical {version, lanes, beat_bits} of the live build.

    Derived from the constants above rather than restated, so a driver that
    declares the version instead of reading the CSR cannot end up holding a
    ``lanes`` that disagrees with :func:`trigger_lane`. A frame is
    ``2**beat_bits`` beats, which is what ties beat_bits to FRAME_BEATS.

    Compare with :func:`decode_record_version`, which reports what the
    gateware says it is; the two agreeing is the check that this driver
    matches the bitstream.
    """
    v = check_live_version(version)
    return dict(version=v, lanes=TRIGGER_LANES,
                beat_bits=FRAME_BEATS.bit_length() - 1)


# --- matched filter bank geometry -----------------------------------------
# Four matched-filter banks, 1024 coefficient sets each, two reload slots each,
# routed by TDEST through the reload switch behind the FIFO at 0x800E_0000:
#
#   TDEST 0 = TH2 lane 0    TDEST 2 = D2 lane 0
#   TDEST 1 = TH2 lane 1    TDEST 3 = D2 lane 1    TDEST 4 = config broadcast
#
# lane = r % 2, set = r // 2, and both planes of a channel must be reloaded
# together and committed by the same config packet or they briefly carry
# templates from different loads. The TH2 filters have 30 taps and the D2
# filters 15 on the supported build; C_NUM_TAPS of each FIR core in the HWH is
# the authority for a loaded overlay, and FIR_TAPS is only the TH2 default.
FIR_TAPS = 30
N_RES = 2048
FIR_LANES = 2
FIR_SETS = 1024
FIR_QUADRATURES = ('th2', 'd2')
FIR_CONFIG_TDEST = 4

# Coefficient words on the W12 build are signed 12 bits (FIR Compiler
# Coefficient_Width 12, Coefficient_Fractional_Bits 0), and the scale stage
# behind each FIR brings every lane to out = sat16(floor(acc / 2**11)): the
# taps are Q11. The reload stream carries them in 16-bit words, of which the
# core keeps the low 12, so a word outside this range is not refused by the
# hardware -- it is truncated into a different coefficient. -32768, the
# "unity" this module used to load, has zero low 12 bits: an all-zero filter.
FIR_COEFF_BITS = 12
FIR_COEFF_FRAC_BITS = 11
FIR_COEFF_MIN = -(1 << (FIR_COEFF_BITS - 1))        # -2048
FIR_COEFF_MAX = (1 << (FIR_COEFF_BITS - 1)) - 1     # +2047

# Single-tap unity. True unity would be +2048, which 12 signed bits cannot
# hold, so unity is +2047: the stream passes through NON-inverted, scaled by
# 2047/2048. This is the value the control application's own unity bank
# quantizes to, and "unity" has to mean the same bank everywhere.
UNITY_TAP = FIR_COEFF_MAX


def check_fir_coefficients(coefficients, label='coefficients'):
    """Vet coefficient WORDS and return them as an int64 array.

    Every word must be an integer in [FIR_COEFF_MIN, FIR_COEFF_MAX]. Anything
    else raises ValueError naming the first offender, so nothing out of range
    can reach a reload packet. Floats are refused even when integral: a
    fractional template has to go through quantize_fir_coefficients first,
    and guessing which was meant is how a Q15 bank ends up in a Q11 filter.
    """
    a = np.asarray(coefficients)
    if a.dtype.kind not in 'iu':
        raise ValueError(
            f'{label} must be integer coefficient words, got dtype {a.dtype}; '
            'quantize fractional values with quantize_fir_coefficients')
    # Compare before any cast: uint64 does not fit int64, and a wrapping cast
    # would turn a huge word into a legal-looking negative one.
    bad = a > FIR_COEFF_MAX
    if a.dtype.kind == 'i':
        bad |= a < FIR_COEFF_MIN
    if bad.any():
        first = int(np.flatnonzero(bad.ravel())[0])
        index = [int(i) for i in np.unravel_index(first, a.shape)]
        raise ValueError(
            f'{label}{index} = {int(a.ravel()[first])} is outside the '
            f'{FIR_COEFF_BITS}-bit coefficient range '
            f'[{FIR_COEFF_MIN}, {FIR_COEFF_MAX}]')
    return a.astype(np.int64)


def quantize_fir_coefficients(values):
    """Fractional taps in [-1, 1] -> Q11 coefficient words (int16).

    Round to nearest, ties toward +infinity, saturating: +1.0 becomes +2047
    (the unity tap) and -1.0 becomes -2048.
    """
    v = np.asarray(values, dtype=np.float64)
    if v.size and np.abs(v).max() > 1:
        raise ValueError('fractional coefficients must lie in [-1, 1]')
    q = np.floor(v * (1 << FIR_COEFF_FRAC_BITS) + 0.5)
    return np.clip(q, FIR_COEFF_MIN, FIR_COEFF_MAX).astype(np.int16)


def fir_lane(res_id, version=LIVE_RECORD_VERSION):
    """Filter lane a resonator channel's taps live on."""
    check_live_version(version)
    return int(res_id) % FIR_LANES


def fir_set(res_id, version=LIVE_RECORD_VERSION):
    """Coefficient set index within that lane's bank."""
    check_live_version(version)
    return int(res_id) // FIR_LANES


def fir_tdest(res_id, version=LIVE_RECORD_VERSION, quadrature='th2'):
    """Reload TDEST for one channel's bank in one plane ('th2' or 'd2')."""
    check_live_version(version)
    if quadrature not in FIR_QUADRATURES:
        raise ValueError(f'unknown quadrature {quadrature!r}; the filter '
                         f'planes are {FIR_QUADRATURES}')
    return FIR_QUADRATURES.index(quadrature) * FIR_LANES + fir_lane(res_id)


def pack16_to_32(data):
    """Pack a uint16 sequence into uint32 words, two per word, low half first.

    Widen before shifting: under numpy >= 2 the weak-promotion rules make
    ``np.uint16(y) << 16`` evaluate to 0, which would silently drop the high
    half of every word. An odd-length input leaves its last value alone in
    the low half of a final word (that is what the FIR reload packet, 31
    uint16, relies on, together with last_bytes=2 on the transfer).
    """
    d = np.asarray(data, dtype=np.uint16).astype(np.uint32)
    n_pairs = d.size // 2
    out = np.zeros(n_pairs + (d.size % 2), dtype=np.uint32)
    if n_pairs:
        out[:n_pairs] = d[0:2 * n_pairs:2] | (d[1:2 * n_pairs:2] << 16)
    if d.size % 2:
        out[-1] = d[-1]
    return out


def fir_config_packet(version=LIVE_RECORD_VERSION):
    """The channel-sequence packet that commits pending reloads (TDEST 4)."""
    check_live_version(version)
    return pack16_to_32(np.arange(FIR_SETS, dtype=np.uint16))


def fir_taps_from_description(description):
    """Return ``C_NUM_TAPS`` for reload TDEST 0..3.

    PYNQ omits the four FIR Compiler instances from a hierarchy description
    because they have no addressable control interface.  The HWH paired with
    the overlay bitfile still carries each direct instance and its
    ``C_NUM_TAPS`` parameter, so that XML is the live-overlay authority.  A
    populated direct ``ip`` mapping is retained for metadata fakes and older
    PYNQ parsers, but a partial mapping is an error rather than a reason to
    silently switch sources.

    The parameter is read from every ``matched_filter_512x0`` through
    ``matched_filter_512x3`` core rather than assumed: the supported build has
    30-tap TH2 and 15-tap D2 filters, and the HWH is what says so.

    Missing or partial metadata is a refusal. Falling back to ``FIR_TAPS``
    here would make a 15-tap destination receive a 31-word reload packet,
    overflowing its per-channel reload FIFO and desynchronizing every packet
    after it.
    """
    if not isinstance(description, dict):
        raise ValueError('phasematch hierarchy description is not a mapping')
    ips = description.get('ip', {})
    if not isinstance(ips, dict):
        raise ValueError('phasematch hierarchy IP metadata is not a mapping')

    counts = {}
    prefix = 'matched_filter_512x'
    for name, core in ips.items():
        leaf = str(name).rsplit('/', 1)[-1]
        if not leaf.startswith(prefix):
            continue
        suffix = leaf[len(prefix):]
        if suffix not in ('0', '1', '2', '3'):
            continue
        tdest = int(suffix)
        try:
            taps = int(core['parameters']['C_NUM_TAPS'])
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(
                f'FIR reload TDEST {tdest} has no valid C_NUM_TAPS metadata'
            ) from error
        if taps <= 0:
            raise ValueError(
                f'FIR reload TDEST {tdest} reports invalid C_NUM_TAPS={taps}'
            )
        counts[tdest] = taps

    if not counts:
        counts = _fir_taps_from_hwh(description, prefix)

    missing = [tdest for tdest in range(4) if tdest not in counts]
    if missing:
        raise ValueError(
            'phasematch hierarchy is missing C_NUM_TAPS for reload TDEST '
            + ', '.join(str(tdest) for tdest in missing)
        )
    return tuple(counts[tdest] for tdest in range(4))


def _fir_taps_from_hwh(description, prefix):
    """Read the non-addressable FIR cores from this hierarchy's HWH."""
    overlay = description.get('overlay')
    bitfile = getattr(overlay, 'bitfile_name', None)
    fullpath = description.get('fullpath')
    if not bitfile or not isinstance(fullpath, str) or not fullpath.strip('/'):
        raise ValueError(
            'phasematch hierarchy description has neither direct FIR IP '
            'metadata nor an overlay bitfile/fullpath for HWH lookup'
        )

    hwh = Path(bitfile).with_suffix('.hwh')
    try:
        root = ElementTree.parse(hwh).getroot()
    except (OSError, ElementTree.ParseError) as error:
        raise ValueError(
            f'cannot read phasematch FIR geometry from {hwh}: {error}'
        ) from error

    hierarchy = '/' + fullpath.strip('/') + '/'
    expected = {
        hierarchy + prefix + str(tdest): tdest for tdest in range(4)
    }
    counts = {}
    for core in root.iter():
        if core.tag.rsplit('}', 1)[-1] != 'MODULE':
            continue
        fullname = core.attrib.get('FULLNAME')
        tdest = expected.get(fullname)
        if tdest is None:
            continue
        parameters = {
            parameter.attrib.get('NAME'): parameter.attrib.get('VALUE')
            for parameter in core.iter()
            if parameter.tag.rsplit('}', 1)[-1] == 'PARAMETER'
        }
        try:
            taps = int(parameters['C_NUM_TAPS'])
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(
                f'FIR reload TDEST {tdest} has no valid C_NUM_TAPS metadata'
            ) from error
        if taps <= 0:
            raise ValueError(
                f'FIR reload TDEST {tdest} reports invalid C_NUM_TAPS={taps}'
            )
        counts[tdest] = taps
    return counts


def fir_taps_by_quadrature(taps_by_tdest, version=LIVE_RECORD_VERSION):
    """Collapse per-destination widths after proving each plane rectangular."""
    check_live_version(version)
    taps_by_tdest = tuple(int(taps) for taps in taps_by_tdest)
    if len(taps_by_tdest) != 4 or any(taps <= 0 for taps in taps_by_tdest):
        raise ValueError(
            f'need four positive FIR tap counts, got {taps_by_tdest}'
        )
    result = {}
    for plane, quadrature in enumerate(FIR_QUADRATURES):
        destinations = range(plane * FIR_LANES, (plane + 1) * FIR_LANES)
        widths = {taps_by_tdest[tdest] for tdest in destinations}
        if len(widths) != 1:
            details = ', '.join(
                f'TDEST {tdest}={taps_by_tdest[tdest]}'
                for tdest in destinations
            )
            raise ValueError(
                f'{quadrature.upper()} FIR lanes have unequal tap counts: '
                f'{details}'
            )
        result[quadrature] = widths.pop()
    return result


def fir_reload_last_bytes(n_taps):
    """Valid bytes in the final u32 of a set-word-plus-taps packet."""
    n_taps = int(n_taps)
    if n_taps <= 0:
        raise ValueError(f'FIR tap count must be positive, got {n_taps}')
    return 2 if (n_taps + 1) % 2 else 4


def fir_reload_packet(res_id, taps, version=LIVE_RECORD_VERSION,
                      expected_taps=FIR_TAPS, tdest=None):
    """Build one reload packet: set number, then destination taps reversed.

    ``taps`` are coefficient words: signed integers in [FIR_COEFF_MIN,
    FIR_COEFF_MAX] (the FIRs are configured with Coefficient_Fractional_Bits
    0, so the IP does no rescaling). Every packet the driver sends is built
    here, and a word outside that range raises ValueError rather than being
    truncated by the core into a different coefficient. ``taps[0]`` is the
    newest sample (lag 0); it goes out last. Use
    :func:`fir_reload_last_bytes` for the FIFO transfer's final-word byte
    count.
    """
    check_live_version(version)
    t = np.asarray(taps)
    expected_taps = int(expected_taps)
    destination = '' if tdest is None else f' for TDEST {int(tdest)}'
    if t.ndim != 1 or t.size != expected_taps:
        raise ValueError(
            f'FIR reload{destination} expected {expected_taps} taps '
            f'({expected_taps + 1} words), got {t.size} taps '
            f'({t.size + 1} words)'
        )
    t = check_fir_coefficients(
        t, f'FIR reload{destination} channel {int(res_id)} taps')
    words = np.zeros(expected_taps + 1, dtype=np.uint16)
    words[0] = fir_set(res_id)
    words[1:] = (t[::-1] & 0xffff).astype(np.uint16)
    return pack16_to_32(words)


def unity_coefficient_sets(n, version=LIVE_RECORD_VERSION, n_res=N_RES,
                           n_taps=FIR_TAPS):
    """Rectangular int16 bank: unity on the first ``n`` channels, else zero.

    The unity tap is index 0, which is lag 0 (the newest sample) in both the
    30-tap TH2 and the 15-tap D2 filters, so the two planes stay aligned.
    """
    check_live_version(version)
    n_taps = int(n_taps)
    if n_taps <= 0:
        raise ValueError(f'FIR tap count must be positive, got {n_taps}')
    c = np.zeros((int(n_res), n_taps), dtype=np.int16)
    c[:int(n), 0] = UNITY_TAP
    return c


# --- paired TH2/D2 phase tap (filter_phase 0.6) ----------------------------
# The 'filtphase' capture tap carries the two phase planes ahead of the
# matched filters. One tap beat is 64 bits, four little-endian int16:
#
#     [TH2(2b), TH2(2b+1), D2(2b), D2(2b+1)]      b = beat, 0..1023
#
# so a beat is both lanes of both planes for channels 2b and 2b+1, and a frame
# (one 2 us visit of all 2048 channels) is 1024 beats. filter_phase packs four
# beats into a 256-bit word and keeps or drops whole groups of eight beats
# (group = b // 8 = channel // 16): each kept group leaves as TWO 32-byte
# words, 64 bytes, per frame. Version 0.5 of the block kept only the first
# word of each group, and code sized for it gets half the frames it asked for.
# Source: blocks/iq-capture/src/filter.cpp (filter_phase) and the TH2D2AXIS
# tap in bd/gen3_top.tcl, both in the gateware tree.
PHASE_GROUP_CHANNELS = 16
PHASE_PAIR_BEAT_BYTES = 8
PHASE_PAIR_GROUP_BYTES = 64


def phase_pair_channels(groups):
    """Channel number of each column decode_phase_pairs returns.

    ``groups`` are the kept 16-channel groups; they leave the tap in
    ascending order whatever order they were asked for in.
    """
    kept = np.array(sorted(set(int(g) for g in groups)), dtype=np.int64)
    return (kept[:, None] * PHASE_GROUP_CHANNELS
            + np.arange(PHASE_GROUP_CHANNELS)).reshape(-1)


def decode_phase_pairs(raw, n_groups):
    """Split a raw paired phase capture into its TH2 and D2 planes.

    ``raw`` is the captured memory: an array of any shape and integer dtype,
    or bytes. It is read in place as a flat run of little-endian int16, so
    the only copies made are the two planes returned. ``n_groups`` is how
    many groups were kept. Returns ``(th2, d2)``, each a new int16 array of
    shape (n_frames, 16 * n_groups) whose columns follow phase_pair_channels.

    The span must begin on a frame boundary and hold a whole number of
    frames. axis2mm starts a capture on the beat after a TLAST and
    filter_phase raises TLAST on the last word of the last kept group, which
    is what puts the first byte of a capture at the first kept group of a
    frame; this function cannot check that from the data.
    """
    n_groups = int(n_groups)
    if n_groups <= 0:
        raise ValueError(f'n_groups must be positive, got {n_groups}')
    if isinstance(raw, (bytes, bytearray, memoryview)):
        flat = np.frombuffer(raw, dtype='<i2')
    else:
        flat = np.ascontiguousarray(np.asarray(raw)).reshape(-1).view('<i2')
    per_frame = n_groups * PHASE_PAIR_GROUP_BYTES // 2
    if flat.size == 0 or flat.size % per_frame:
        raise ValueError(
            f'{flat.size * 2} bytes is not a whole number of '
            f'{n_groups * PHASE_PAIR_GROUP_BYTES}-byte frames '
            f'({n_groups} groups of {PHASE_PAIR_GROUP_BYTES} bytes)')
    n_frames = flat.size // per_frame
    beats_per_group = PHASE_PAIR_GROUP_BYTES // PHASE_PAIR_BEAT_BYTES
    # frame, group, beat within the group, plane (TH2, D2), lane
    beats = flat.reshape(n_frames, n_groups, beats_per_group, 2, 2)
    columns = n_groups * PHASE_GROUP_CHANNELS
    th2 = beats[:, :, :, 0, :].reshape(n_frames, columns).copy()
    d2 = beats[:, :, :, 1, :].reshape(n_frames, columns).copy()
    return th2, d2
