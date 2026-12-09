import logging
from logging import getLogger

import numpy as np

import mkidgen3.opfb as dsp
from mkidgen3.fixedpoint import fp_factory
from mkidgen3.opfb import opfb_bin_number, opfb_bin_center, quantize_frequencies


def tone_increments(freq, quantize=True, **kwargs):
    """
    Compute the DDS tone increment for each frequency (in Hz),
    assumes channel will use OPFB bin returned by mkidgen3.drivers.bintores.opfb_bin_number
    when computing central frequency

    If quantize, the tone increment frequencies will be quantized via dsp.quantize_frequencies
    """
    centers = opfb_bin_center(opfb_bin_number(freq, ssr_raw_order=True), ssr_order=True)
    # This must be 2MHz NOT 2.048MHz, the sign matters! Use 1MHz as that corresponds to ±Pi
    x = (freq - centers)
    if quantize:
        x = quantize_frequencies(x, **kwargs)
    return x / 1e6


class ThreepartDDC:
    """The resonator DDC control table behind photon_pipe/reschan/axi_bram_ctrl_0.

    pynq sees the AXI BRAM controller as a memory, not an IP, so this class
    is not bound by VLNV: mkidgen3.quirks.Overlay.do_threepart_ddc builds it
    around the memory's mmio and attaches it as ``reschan.ddccontrol_0``.

    The table is 256 rows of sixteen 32-bit words, one row per group of
    eight resonator channels. Words 0-7 of a row are the 256-bit tone word:
    eight 11-bit phase increments in the low 88 bits (channel 0 lowest) and,
    above them, eight 21-bit phase offsets. Words 8-15 are the eight loop
    centers, each a 32-bit {Q[31:16], I[15:0]} pair of signed Q15 values.
    Everything is least significant bit and byte first.
    """
    TONE_FORMAT = (1, 10, 'signed')  # ap_fixed<11,1>
    PHASE0_FORMAT = (1, 20, 'signed')  # ap_fixed<21,1>
    CENTER_FORMAT = (1, 15, 'signed')  # ap_fixed<16,1>

    def __init__(self, bram_controller_mmio):
        self.mmio = bram_controller_mmio

    def pack_group(self, increments, phases, raw=False):
        """Pack eight tone increments and eight phase offsets into the eight
        uint32 words of one row's tone word."""

        if len(increments) != 8 or len(phases) != 8:
            raise ValueError('len(group)!=8')

        tone_fmt = (lambda x: x) if raw else fp_factory(*self.TONE_FORMAT, include_index=True)
        phase_fmt = (lambda x: x) if raw else fp_factory(*self.PHASE0_FORMAT, include_index=True)

        t_bits = sum(self.TONE_FORMAT[:2])
        p_bits = sum(self.PHASE0_FORMAT[:2])

        inc = 0
        for i, v in enumerate(map(tone_fmt, increments)):
            inc |= v << (t_bits * i)

        pha = 0
        for i, v in enumerate(map(phase_fmt, phases)):
            pha |= v << (p_bits * i)

        d = (pha << 88) | inc
        data = d.to_bytes(32, 'little', signed=False)
        data = np.frombuffer(data, dtype=np.uint32)
        return data

    def configure(self, tones=None, phase_offset=None, loop_center=None, center_relative=False, quantize=True):
        """
        Configure the DDC to down-convert resonator channels containing the specified tones.

        Optionally phase offsets may be specified for each channel. Phase offsets are in [-pi,pi] radians. Values outside
        are clipped.

        Optionally loop centers may be specified (complex nominally [-1,1) though values will be clipped when converted
        from floating to fix point).

        Center relative means specify the frequency relative to the bin center.

        Only the first 2048 frequencies/offsets will be used. DDC tones are assigned in the order frequencies are
        specified. Channels beyond the frequencies given are written with a zero increment, phase and center.
        """
        data = np.zeros((2, 2048))
        freq = np.asarray(tones)

        if freq.size > 2048:
            getLogger(__name__).warning(f'Using first 2048 of {freq.size} provided frequencies')

        if center_relative:
            freq = dsp.quantize_frequencies(freq) if quantize else freq
            data[0, :min(freq.size, 2048)] = freq[:2048] / 1e6
        else:
            data[0, :min(freq.size, 2048)] = tone_increments(freq[:2048], quantize=quantize)

        if phase_offset is not None:
            phase_offset = np.asarray(phase_offset)
            if freq.size != phase_offset.size:
                raise ValueError('If provided, phase_offsets must match frequencies')
            phase_offset = phase_offset / np.pi
            if (np.abs(phase_offset) > 1).any():
                getLogger(__name__).warning('Phase offsets outside [-pi, pi] were clipped')
            phase_offset = phase_offset.clip(-1, 1)
            data[1, :min(freq.size, 2048)] = phase_offset[:2048]

        centers = np.zeros(2048, dtype=np.complex64)
        if loop_center is not None:
            loop_center = np.asarray(loop_center)
            if freq.size != loop_center.size:
                raise ValueError('If provided, loop_center must match frequencies')
            centers[:loop_center[:2048].size] = loop_center[:2048]
            if (np.abs(centers) > 1).any():
                getLogger(__name__).warning(f'Loop centers exist outside of the unit circle')

        self._configure(data, centers)

    def _configure(self, tones, centers):
        """ Centers is an array of 2048 complex loop centers [1,1] """
        if centers.shape != (2048,):
            raise ValueError('centers.shape != (2048,)')
        if np.abs(centers.real).max() > 1 or np.abs(centers.imag).max() > 1:
            raise ValueError('Centers must be in [-1,1)')
        if np.abs(centers).max() > 1:
            logging.getLogger(__name__).warning('Centers contains magnitudes outside of the unit circle')

        if tones.shape != (2, 2048):
            raise ValueError('tones.shape !=(2,2048)')
        if tones.min() < -1 or tones.max() >= 1:
            raise ValueError('Tones must be in [-1,1)')

        center_fmt = fp_factory(*self.CENTER_FORMAT, frombits=False, include_index=True)

        data2 = np.zeros((2048, 2), dtype=np.uint16)
        data2[:, 0] = [center_fmt(x.real) for x in centers]
        data2[:, 1] = [center_fmt(x.imag) for x in centers]

        data1 = np.zeros((256, 8), dtype=np.uint32)
        for i in range(256):
            data1[i, :] = self.pack_group(*(-tones[:, i * 8:i * 8 + 8]))

        data = np.zeros((256, 2, 8), dtype=np.uint32)
        data[:, 0, :] = data1
        data[:, 1, :] = np.frombuffer(data2, dtype=np.uint32).reshape((256, 8))
        u32d = np.frombuffer(data, dtype=np.uint32)
        self.mmio.array[:u32d.size] = u32d
