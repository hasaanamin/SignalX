"""Blind clock and carrier recovery for square-QAM order verification."""

from dataclasses import dataclass

import numpy as np
from scipy.fft import fft, ifft, rfft
from scipy.ndimage import uniform_filter1d
from scipy.signal import find_peaks
from scipy.special import logsumexp

from .ota_features import COHERENT_SAMPLES, _axes, _unit_power
from .waveform_features import _peak_refinement


@dataclass(frozen=True)
class QAMEvidence:
    order: int
    margin: float
    variance: float
    clock_strength: float
    carrier_strength: float
    circularity: float
    fourth_moment: float


def _square_likelihood(samples, side, *, multistart=False):
    # With circular Gaussian noise a square constellation factors into two
    # independent real mixtures. A histogram keeps the fit bounded on long IQ.
    counts, edges = np.histogram(np.clip(samples, -3.49, 3.49), bins=384, range=(-3.5, 3.5))
    active = counts > 0
    counts = counts[active]
    values = ((edges[1:] + edges[:-1]) / 2)[active, None]
    levels = (2 * np.arange(side) - side + 1) / np.sqrt((side * side - 1) / 3)
    fits = []
    for start in ((.004, .027, .12) if multistart else (.12,)):
        gain, variance = (np.sqrt(.5 - start) if multistart else .65), start
        for _ in range(15):
            distance = values - gain * levels
            log_weight = -np.square(distance) / (2 * variance)
            probability = np.exp(log_weight - logsumexp(log_weight, axis=1, keepdims=True))
            weighted = counts[:, None] * probability
            gain = max(.025, float(np.sum(weighted * values * levels) / np.sum(weighted * levels**2)))
            variance = max(.0001, float(np.sum(weighted * np.square(values - gain * levels)) / counts.sum()))
        log_density = (logsumexp(-np.square(values - gain * levels) / (2 * variance), axis=1)
                       - np.log(side * np.sqrt(2 * np.pi * variance)))
        fits.append((float(np.average(log_density, weights=counts)), variance))
    return max(fits)


def qpsk_lattice_supported(symbols):
    """Check whether a noisy diagonal constellation fits QPSK over higher-order QAM."""
    samples = np.r_[symbols.real, symbols.imag]
    qpsk, _ = _square_likelihood(samples, 2, multistart=True)
    return all(qpsk >= _square_likelihood(samples, side, multistart=True)[0] for side in (4, 8))


def qam_evidence(iq, *, check_halves=False):
    """Fit QPSK and square 16-, 64- and 256-QAM to a contiguous burst."""
    measured = recover_qam(iq, check_halves=check_halves)
    return measured[0] if measured is not None else None


def recover_qam(iq, *, check_halves, candidate_order=None, include_timing=False):
    """Return lattice evidence, symbols, normalized rates and optional first sample."""
    size = COHERENT_SAMPLES
    if iq.shape != (size,) or not np.iscomplexobj(iq):
        raise ValueError(f"Expected {size} complex IQ samples")
    scale = max(np.abs(iq.real).max(), np.abs(iq.imag).max())
    if scale <= 0:
        return None
    baseband = _unit_power((iq / scale).astype(np.complex64)[None, :])[0]
    taper, frequency, time = _axes(size)
    spectral_power = np.square(np.abs(fft(baseband * taper)))
    smooth = uniform_filter1d(spectral_power, 257, mode="wrap")
    excess = np.maximum(smooth - 1.4 * np.quantile(smooth, .20), 0)
    center = np.angle(excess @ np.exp(2j * np.pi * frequency)) / (2 * np.pi)
    baseband *= np.exp(-2j * np.pi * center * time).astype(np.complex64)

    envelope = np.square(np.abs(baseband))
    clock = (envelope - envelope.mean()) * taper
    clock_line = np.abs(rfft(clock, n=2 * size))
    first, last = int(.035 * 2 * size), int(.40 * 2 * size)
    tick = first + int(clock_line[first:last].argmax())
    clock_strength = float(clock_line[tick] / max(np.linalg.norm(clock) * np.sqrt(size), 1e-12))
    if clock_strength < .035:
        return None
    baud = (tick + _peak_refinement(clock_line, tick)) / (2 * size)
    response = np.cos(.5 * np.pi * np.clip((np.abs(frequency) / baud - .325) / .35, 0, 1))
    filtered = ifft(fft(baseband) * response)
    filtered /= np.sqrt(max(np.mean(np.square(np.abs(filtered))), 1e-12))

    fourth_harmonic = (filtered / np.maximum(np.abs(filtered), .25))**4
    carrier_line = np.abs(fft(fourth_harmonic * taper, n=2 * size))
    phase = -np.angle(clock @ np.exp(-2j * np.pi * baud * time)) / (2 * np.pi)
    periods = np.arange(10, int(size * baud) - 10)
    points = (periods + phase + np.arange(8)[:, None] / 8) / baud
    strongest = int(carrier_line.argmax())
    peaks = [strongest]
    if candidate_order is not None:
        ranked = find_peaks(carrier_line, distance=8)[0]
        peaks.extend(int(peak) for peak in ranked[np.argsort(carrier_line[ranked])[-6:][::-1]] if peak != strongest)
    strength_scale = max(np.linalg.norm(fourth_harmonic) * np.linalg.norm(taper), 1e-12)
    best = None
    for peak in peaks:
        carrier_strength = float(carrier_line[peak] / strength_scale)
        if carrier_strength < (.016 if candidate_order else .022):
            continue
        offset = ((peak + _peak_refinement(carrier_line, peak) + size) % (2 * size) - size) / (8 * size)
        if candidate_order:
            # At symbol times, offsets a quarter baud apart differ by a
            # per-symbol quadrant rotation. Use the one nearest the RF center.
            alias_spacing = baud / 4
            offset = (offset + alias_spacing/2) % alias_spacing - alias_spacing/2
        corrected = filtered * np.exp(-2j * np.pi * offset * time)
        symbols = np.interp(points.ravel(), time, corrected).reshape(points.shape)
        result = _fit_qam_candidate(symbols, points[:, 0], baud, center + offset,
                                    clock_strength, carrier_strength, check_halves)
        if result is None:
            continue
        if candidate_order is None:
            return result if include_timing else result[:4]
        evidence = result[0]
        minimum_margin = .003 if candidate_order == 64 else .012
        if evidence.order == candidate_order and evidence.margin >= minimum_margin and evidence.variance <= .065:
            if best is None or evidence.margin > best[0].margin:
                best = result
    return best if include_timing or best is None else best[:4]


def _fit_qam_candidate(symbols, first_samples, baud, carrier, clock_strength, carrier_strength, check_halves):
    symbols /= np.sqrt(np.maximum(np.mean(np.abs(symbols)**2, axis=1, keepdims=True), 1e-12))
    moment = np.mean(symbols**4, axis=1)
    best_phase = int(np.abs(moment).argmax())
    constellation = symbols[best_phase] * np.exp(-.25j * (np.angle(moment[best_phase]) - np.pi))
    circularity = float(abs(np.mean(constellation**2)))
    fourth_moment = float(np.mean(np.abs(constellation)**4))
    if circularity > .30 or fourth_moment < 1.12:
        return None
    groups = np.array_split(constellation, 2) if check_halves else (constellation,)
    candidates = []
    for group in groups:
        samples = np.r_[group.real, group.imag]
        scores = sorted(((*_square_likelihood(samples, side, multistart=check_halves), side**2)
                         for side in (2, 4, 8, 16)), reverse=True)
        likelihood, variance, order = scores[0]
        candidates.append((order, likelihood - scores[1][0], variance))
    if len({row[0] for row in candidates}) != 1:
        return None
    order = candidates[0][0]
    margin = min(row[1] for row in candidates)
    variance = max(row[2] for row in candidates)
    evidence = QAMEvidence(order, margin, variance, clock_strength, carrier_strength, circularity, fourth_moment)
    return evidence, constellation, float(baud), float(carrier), float(first_samples[best_phase])


def match_qam_order(evidence, gates):
    if evidence is None:
        return None
    label = f"{evidence.order}qam"
    limits = gates.get(label)
    if (limits and evidence.margin >= limits["margin"] and evidence.variance <= limits["variance"]
            and evidence.clock_strength >= limits["clock"]
            and evidence.fourth_moment >= limits.get("fourth_min", 0.)
            and limits.get("carrier_min", 0.) <= evidence.carrier_strength <= limits.get("carrier_max", 1.)):
        return label
    return None
