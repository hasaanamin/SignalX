"""Recover a bounded standalone symbol stream and its bit decisions."""

from dataclasses import asdict, dataclass, field, replace
from math import isqrt

import numpy as np
from scipy.special import logsumexp

from .ota_features import COHERENT_SAMPLES
from .waveform_features import SymbolPreview, symbol_preview


@dataclass(frozen=True)
class DecodedPacket:
    protocol: str
    payload_hex: str
    crc_valid: bool


@dataclass(frozen=True)
class StandaloneDemodulation:
    symbol_rate_baud: float
    carrier_offset_hz: float
    symbol_count: int
    bits_per_symbol: int
    packed_bits_hex: str
    bit_count: int
    bit_mapping: str
    phase_ambiguity: int
    clock_source: str = "blind"
    packets: tuple[DecodedPacket, ...] = ()
    symbols: np.ndarray | None = field(default=None, repr=False, compare=False)
    first_symbol_sample: float | None = field(default=None, repr=False, compare=False)
    tone_spacing_hz: float | None = field(default=None, repr=False, compare=False)

    def to_dict(self, *, soft_bits=False):
        result = asdict(replace(self, symbols=None))
        del result["symbols"]
        del result["first_symbol_sample"]
        if result["tone_spacing_hz"] is None:
            del result["tone_spacing_hz"]
        likelihood = self._soft_likelihood() if soft_bits and self.symbol_count else None
        if likelihood is not None:
            units_per_llr = 4
            quantized = np.clip(np.rint(units_per_llr * likelihood), -127, 127).astype(np.int8)
            result["soft_bits"] = dict(format="int8_hex", positive_bit=0, units_per_llr=units_per_llr,
                                       data=quantized.tobytes().hex())
        return result

    def _soft_likelihood(self):
        if self.symbols is None:
            return None
        if self.bit_mapping == "phase_gray_msb_first":
            if self.phase_ambiguity == 2:
                return _bpsk_likelihood(self.symbols)
            return _psk_likelihood(self.symbols, self.phase_ambiguity)
        if self.bit_mapping == "iq_gray_msb_first":
            return _qam_likelihood(self.symbols, self.bits_per_symbol)
        return None


def pack_decisions(values, width, baud, carrier, mapping, ambiguity, packets=(), *, symbols=None, clock_source="blind"):
    values = np.asarray(values, dtype=np.uint8)
    bits = ((values[:, None] >> np.arange(width - 1, -1, -1, dtype=np.uint8)) & 1).ravel()
    if symbols is not None:
        symbols = np.array(symbols, dtype=np.complex64, copy=True)
        symbols.setflags(write=False)
    return StandaloneDemodulation(float(baud), float(carrier), len(values), width,
                                  np.packbits(bits, bitorder="big").tobytes().hex(), len(bits),
                                  mapping, ambiguity, clock_source, packets, symbols)


_PSK_ORDER = {"bpsk": 2, "qpsk": 4, "8psk": 8}
_QAM_ORDER = {"16qam": 16, "64qam": 64}


def _bpsk_likelihood(symbols):
    """Estimate log(P(bit=0)/P(bit=1)) from the carrier-aligned IQ."""
    groups = np.array_split(symbols, max(1, len(symbols) // 256))
    lengths = np.array([len(group) for group in groups])
    centers = np.cumsum(lengths) - lengths / 2
    in_phase = np.array([np.mean(group.real**2) for group in groups])
    quadrature = np.array([np.mean(group.imag**2) for group in groups])
    amplitude = np.sqrt(np.maximum(0, in_phase - quadrature))
    variance = np.maximum(quadrature, .01 * (in_phase + quadrature) + 1e-12)
    return symbols.real * np.interp(np.arange(len(symbols)), centers, 2 * amplitude / variance)


def _linear_gain_and_noise(symbols, constellation_fourth_moment):
    """Estimate symbol gain and complex noise variance from radial moments."""
    powers = np.abs(symbols)**2
    groups = np.array_split(powers, max(1, len(powers) // 1024))
    lengths = np.array([len(group) for group in groups])
    centers = np.cumsum(lengths) - (lengths + 1) / 2
    second = np.array([group.mean(dtype=np.float64) for group in groups])
    fourth = np.array([(group**2).mean(dtype=np.float64) for group in groups])
    # For circular Gaussian noise, this cumulant depends only on the signal.
    gain_squared = np.sqrt(np.maximum(2 * second**2 - fourth, 0.) / (2 - constellation_fourth_moment))
    variance = np.maximum(second - gain_squared, .02 * second + 1e-12)
    index = np.arange(len(symbols))
    return np.interp(index, centers, np.sqrt(gain_squared)), np.interp(index, centers, variance)


def _gray_log_likelihood(metrics):
    order = metrics.shape[1]
    indices = np.arange(order)
    gray = indices ^ (indices >> 1)
    likelihood = []
    for shift in range(order.bit_length() - 2, -1, -1):
        one = ((gray >> shift) & 1).astype(bool)
        likelihood.append(logsumexp(metrics[:, ~one], axis=1) - logsumexp(metrics[:, one], axis=1))
    return np.column_stack(likelihood)


def _psk_likelihood(symbols, order):
    gain, noise = _linear_gain_and_noise(symbols, 1.)
    if order == 4:
        scale = 2 * np.sqrt(2.) * gain / noise
        return (scale[:, None] * np.column_stack((symbols.imag, symbols.real))).ravel()
    points = np.exp(2j * np.pi * np.arange(order) / order)
    metrics = 2 * (symbols[:, None] * points.conj()).real * (gain / noise)[:, None]
    return _gray_log_likelihood(metrics).ravel()


def _qam_likelihood(symbols, bits_per_symbol):
    side = 1 << (bits_per_symbol // 2)
    points = (2 * np.arange(side) - side + 1) / np.sqrt(2 * (side * side - 1) / 3)
    fourth_moment = 2 * np.mean(points**4) + .5
    gain, noise = _linear_gain_and_noise(symbols, fourth_moment)
    levels = gain[:, None] * points
    real = _gray_log_likelihood(-((symbols.real[:, None] - levels)**2) / noise[:, None])
    imag = _gray_log_likelihood(-((symbols.imag[:, None] - levels)**2) / noise[:, None])
    return np.concatenate((real, imag), axis=1).ravel()


def pack_psk(preview, modulation, *, clock_source="blind"):
    order = _PSK_ORDER[modulation]
    phase_reference = np.pi / 4 if order == 4 else 0.
    labels = np.rint((np.angle(preview.symbols) - phase_reference) * order / (2 * np.pi)).astype(int) % order
    gray = labels ^ (labels >> 1)
    demodulation = pack_decisions(gray, order.bit_length() - 1, preview.symbol_rate_baud,
                                  preview.carrier_offset_hz, "phase_gray_msb_first", order,
                                  symbols=preview.symbols, clock_source=clock_source)
    return replace(demodulation, first_symbol_sample=preview.first_symbol_sample)


def pack_qam(preview, modulation, *, clock_source="blind"):
    order = _QAM_ORDER[modulation]
    side = isqrt(order)
    scale = np.sqrt(2 * (side * side - 1) / 3)
    re_im = np.stack((preview.symbols.real, preview.symbols.imag))
    labels = np.clip(np.rint((re_im * scale + side - 1) / 2), 0, side - 1).astype(np.uint8)
    gray = labels ^ (labels >> 1)
    values = gray[0] * side + gray[1]
    demodulation = pack_decisions(values, order.bit_length() - 1, preview.symbol_rate_baud,
                                  preview.carrier_offset_hz, "iq_gray_msb_first", 4,
                                  symbols=preview.symbols, clock_source=clock_source)
    return replace(demodulation, first_symbol_sample=preview.first_symbol_sample)


def recover_carrier_aided_bpsk(iq, rate):
    from .bpsk_acquisition import recover_weak_bpsk

    preview = recover_weak_bpsk(iq, rate)
    return pack_psk(preview, "bpsk", clock_source="carrier_aided") if preview is not None else None


def recover_linear(iq, rate, modulation):
    """Return hard decisions with the unresolved rotational ambiguity recorded."""
    if modulation in _PSK_ORDER:
        preview = symbol_preview(iq, rate, modulation, prefer_native=True)
        if preview is not None:
            return pack_psk(preview, modulation)
        return recover_carrier_aided_bpsk(iq, rate) if modulation == "bpsk" else None

    if modulation not in _QAM_ORDER:
        return None
    order = _QAM_ORDER[modulation]
    qam = None
    if len(iq) >= COHERENT_SAMPLES:
        from .qam_likelihood import recover_qam

        qam = recover_qam(iq[:COHERENT_SAMPLES], check_halves=True, candidate_order=order, include_timing=True)
    if qam is not None:
        evidence, symbols, baud, carrier, first_sample = qam
        # The fits use unit received power. Remove the estimated noise power
        # before slicing against the unit-power transmitter lattice.
        scale = np.sqrt(max(.1, 1 - 2 * evidence.variance))
        preview = SymbolPreview(symbols / scale, carrier * rate, baud * rate, first_sample)
    else:
        preview = symbol_preview(iq, rate, modulation, prefer_native=True)
    if preview is None:
        return None
    return pack_qam(preview, modulation)
