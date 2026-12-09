import numpy as np
from mkidgen3.system_parameters import ADC_DAC_INTERFACE_WORD_LENGTH, DAC_RESOLUTION, DAC_LUT_SIZE, N_CHANNELS, \
    SYSTEM_BANDWIDTH, IF_ATTN_STEP, ADC_MAX_V, PHASE_FRACTIONAL_BITS
from typing import Iterable
from mkidgen3.util import ensure_array_or_scalar
import numpy.typing as nt



def convert_adc_raw_to_mv(raw_data: np.ndarray,
                          adc_interface_word_length=ADC_DAC_INTERFACE_WORD_LENGTH,
                          adc_max_v=ADC_MAX_V):
    """
    Args:
        raw_data: integer data
        adc_interface_word_length: max adc int word length
        adc_max_v: max adc v at the SMA input

    Returns:

    """
    return adc_max_v * (raw_data / (2 ** (adc_interface_word_length - 1) - 1)) * 1e6


def raw_iq_to_unit(raw_data: np.ndarray, word_length=ADC_DAC_INTERFACE_WORD_LENGTH):
    """
    Args:
        raw_data: integer data
        word_length: max int word length

    Returns:
        complex iq data on the IQ unit circle
    """
    return raw_data / (2 ** (word_length - 1) - 1)


def raw_phase_to_radian(raw_data: np.ndarray, phase_fractional_bits=PHASE_FRACTIONAL_BITS, scaled=True):
    """
    Args:
        raw_data: integer data fixed point
        phase_fractional_bits: fractional bits in the phase data

    Returns:
        phase data in radians or scaled radians (±pi, not 0 to 2pi)
    """
    x = raw_data.astype(float)
    x[:] /= (2 ** phase_fractional_bits - 1)
    if not scaled:
        x[:] *= np.pi
    return x


def postage_buffer_to_data(buffer: np.ndarray, complex=True, scaled=True):
    """
    convert postage stamp capture data into rids and associated complex values,
    by default omit the first, garbage stamp
    """
    buffer = np.asarray(buffer)  # ensures pulled out of pynqbuffer via copy

    if complex:
        events = buffer[:, 1:, 0] + buffer[:, 1:, 1] * 1j
    else:
        events = buffer[:, 1:]
    if scaled:
        events /= 2 ** 14

    ids = buffer[:, 0, 0].astype(np.uint16)
    return ids, events


def db2lin(values, mode='voltage'):
    """ Convert a value or values in dB to linear units.
    inputs:
    - values: float
        values in dB to be converted to linear units
    -mode: str
        'power': returns dB value in same power units as reference power
        'voltage': returns dB value proportional to RMS voltage
    Example: if 1 dBm is input (that is 1 dB referenced to 1 milliWatt), 'power'
    will return 1.26 mW.
    """
    values = np.asarray(values)
    if mode == 'power':
        return 10 ** (values / 10)
    if mode == 'voltage':
        return 10 ** (values / 20)


def find_relative_amplitudes(if_attenuations):
    """
    Computes the relative amplitudes of the MKID frequencies based on the if_attenuation they looked best at.
    This is used as a helper function to generate the readout waveform with appropriately scaled powers.
    inputs:
    - mkid_frequencies: list of floats
        a list of mkid resonant frequencies
    - if_attenutation: list of floats
        a list of total if_attenuations, one corresponding to each provided mkid frequency in dB
        VALUES ARE ASSUMED TO BE POSITIVE!!
    returns:
    - relative_amplitudes: list of amplitudes between 0 and 1, one for each MKID in linear units.
    """
    return db2lin(-if_attenuations) / db2lin(-if_attenuations).max()


def quantize_frequencies(freqs: Iterable[float | int], rate: float = 4.096e9, n_samples: int = DAC_LUT_SIZE) -> \
        Iterable[float]:
    """
    Quantize frequencies to nearest available value give the sample rate and number of samples.
    Args:
        freqs: frequencies to be quantized
        rate: samples per second [Hz]
        n_samples: number of samples (in the DAC LUT)

    Returns: Quantized frequencies
    """
    freqs = ensure_array_or_scalar(freqs)
    freq_res = rate / n_samples
    return np.asarray(np.round(freqs / freq_res) * freq_res)


def predict_quantization_error(resolution: int = DAC_RESOLUTION, signed: bool = True):
    """
    Predict max quantization error when quantizing to an integer with resolution bits of precision.
    This is effectively the smallest step size allowed by the resolution.
    Args:
        resolution: number of integer bits with which to quantize
        signed: bool

    Returns: Theoretical quantization error assuming values to be quantized have been scaled to maximize dynamic range
             i.e. max value is 2**(resolution-signed) - 1
    Note: It's assumed the quantization step size is small relative to the variation in the signal being quantized.
    """
    max_val = 2 ** (resolution - signed) - 1
    min_val = -2 ** (resolution - signed)
    return (max_val - min_val) / 2 ** resolution


def quantize_to_int(x: Iterable[float | int] | int, resolution: int = DAC_RESOLUTION, signed: bool = True,
                    word_length: bool = ADC_DAC_INTERFACE_WORD_LENGTH,
                    dyn_range: float = 1.0, return_error: bool = True) -> nt.NDArray[int | np.complex64]:
    """
    Scale and quantize values to integers.
    Args:
        x: input value(s)
        resolution: number of bits of precision to quantize with
        signed: whether output values are signed or not
        word_length: n bits in output values, used to compute max allowed value
        dyn_range: what fraction of the DAC dynamic range to use. 1.0 is all
        return_error: return quantization error

    Returns: Quantized value(s)

    """
    assert 0 <= dyn_range <= 1, "dyn_range must be between 0 and 1"
    x = np.asarray(x)
    max_allowed = np.round(dyn_range * (2 ** (resolution - signed) - 1)).astype(int)
    min_allowed = np.round(-dyn_range * (2 ** (resolution - signed))).astype(int)

    if np.iscomplex(x).any():
        max_abs_val = max(x.real.max(), x.imag.max(), np.abs(x.real.min()), np.abs(x.imag.min()))
        y = max_allowed * (x / max_abs_val)  # scale to max allowed int value
        quant_real = np.round(y.real).astype(int)
        quant_imag = np.round(y.imag).astype(int)  # round to int
        quant_real.clip(min_allowed, max_allowed, out=quant_real)
        quant_imag.clip(min_allowed, max_allowed, out=quant_imag)
        error = max((y.real - quant_real).max(), (y.imag - quant_imag).max())
        quant = (quant_real << (word_length - resolution)) + 1j * (quant_imag << (word_length - resolution))

    else:
        max_abs_val = max(x.max(), np.abs(x.min()))
        y = max_allowed * (x / max_abs_val)  # scale to max allowed int value
        quant = np.round(y).astype(int)  # round to int
        quant.clip(min_allowed, max_allowed, out=quant)
        error = (y - quant).max()
        quant <<= (word_length - resolution)
    if return_error:
        return quant, error
    else:
        return quant


def complex_scale(z, max_val):
    """
    Returns complex array rescaled so the maximum real or imaginary value is max_val

    inputs:
    - z: list or array of complex number
        input complex array or list
    - max_val: float
        new maximum real or imaginary value
    """
    ensure_array_or_scalar(z)
    input_max = max(z.real.max(), z.imag.max())
    return max_val * z / input_max


def uniform_freqs(n_channels: int = N_CHANNELS, bandwidth:float | int = SYSTEM_BANDWIDTH, offset: float | int = 0.5e6) -> np.ndarray:
    """
    Returns a list of frequencies corresponding to one per DDC channel, evenly spaced in the bandwidth.
    Args:
        n_channels: Number of channels in the DDC
        bandwidth: Full channelizer bandwidth (ADC Nyquist bandwidth) in Hz
        offset: move tones this far from a bin cetner in Hz

    Returns: See above.
    """
    return np.linspace(-n_channels / 2, n_channels / 2 - 1, n_channels) * (bandwidth / n_channels)+offset


def est_loop_centers(iq):
    """
    Finds the (I,Q) centers of the loops via percentile math
    iq - np.complex array[n_loops, n_samples]
    returns centers[iq.shape[0]]

    see mkidgen2.roach2controls.fitLoopCenters for history
    """
    ictr = (np.percentile(iq.real, 95, axis=1) + np.percentile(iq.real, 5, axis=1)) / 2
    qctr = (np.percentile(iq.imag, 95, axis=1) + np.percentile(iq.imag, 5, axis=1)) / 2

    return ictr + qctr * 1j

