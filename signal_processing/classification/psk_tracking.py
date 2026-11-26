"""Continuous clock and carrier tracking after blind linear symbol acquisition."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import firwin2, oaconvolve, welch

from .standalone_demod import StandaloneDemodulation, pack_psk, pack_qam
from .waveform_features import SymbolPreview


def _power_spectrum(iq):
    frequency, power = welch(iq, fs=1., nperseg=1024, return_onesided=False, average="median")
    return np.fft.fftshift(frequency), gaussian_filter1d(np.fft.fftshift(power), 4, mode="wrap")


def quiet_noise_spectrum(iq):
    """Measure the noise spectrum from quiet IQ at the same receiver gain and rate."""
    iq = np.asarray(iq)
    if iq.ndim != 1 or len(iq) < 8192 or not np.iscomplexobj(iq):
        return None
    iq = iq[:1_048_576].astype(np.complex64, copy=False)
    if not np.isfinite(iq).all():
        return None
    frequency, power = _power_spectrum(iq)
    return (frequency, power) if np.isfinite(power).all() and power.max() > 0 else None


def _noise_matched_response(iq, quiet, period, carrier):
    frequency, observed = _power_spectrum(iq)
    noise = np.interp(frequency + carrier, *quiet, period=1.)
    observed = np.interp(frequency + carrier, frequency, observed, period=1.)
    baud_frequency = np.abs(frequency) * period
    guard = (baud_frequency > .8) & (baud_frequency < 1.4)
    occupied = baud_frequency < .62
    if guard.sum() < 12 or occupied.sum() < 12:
        return None
    gain = np.median(observed[guard] / np.maximum(noise[guard], np.finfo(np.float32).tiny))
    if not .75 <= gain <= 1.25:
        return None
    noise *= gain
    low, high = np.quantile(noise[occupied], (.2, .8))
    noise_total = noise[occupied].sum()
    if noise_total <= 0 or high < 1.7 * low:
        return None
    snr = (observed[occupied].sum() - noise_total) / noise_total
    # Use the noise-matched response when noise dominates timing decisions.
    # The nominal pulse filter limits ISI once the constellation is clean.
    if not .1 <= snr <= 4.:
        return None
    signal = np.maximum(observed - noise, 0.)
    grid = np.linspace(0., .5, 257)
    signal = (np.interp(grid, frequency, signal, period=1.)
              + np.interp(-grid, frequency, signal, period=1.)) / 2
    noise = (np.interp(grid, frequency, noise, period=1.)
             + np.interp(-grid, frequency, noise, period=1.)) / 2
    noise = np.maximum(noise, .10 * noise.max())
    weight = np.sqrt(signal) / noise
    weight *= np.cos(np.pi / 2 * np.clip((grid * period - .60) / .12, 0, 1))
    return grid, weight / weight.max()


class _LinearTracker:
    """Maintain the same symbol grid and constellation rotation across IQ blocks."""

    def __init__(self, iq, sample_rate, modulation, acquisition, first_sample, quiet_spectrum=None):
        self.sample_rate = sample_rate
        self.modulation = modulation
        self.carrier_aided = acquisition.clock_source == "carrier_aided"
        self.order = acquisition.phase_ambiguity
        self.reference = np.pi / 4 if self.order == 4 else 0.0
        self.rate = acquisition.carrier_offset_hz / sample_rate
        self.phase = 0.0
        self.period = sample_rate / acquisition.symbol_rate_baud
        self.nominal_period = self.period
        delay = min(128, int(np.ceil(8 * self.period)))
        self.delay = delay
        calibrated = (_noise_matched_response(iq, quiet_spectrum, self.period, self.rate)
                      if quiet_spectrum is not None and modulation == "qpsk" else None)
        if calibrated is None:
            lo, hi = self.transition_baud
            transition = np.linspace(lo / self.period, min(.49, hi / self.period), 17)
            center = np.cos(np.linspace(0, np.pi / 2, len(transition)))
            frequency, response = np.r_[0, transition, .5], np.r_[1, center, 0]
        else:
            frequency, response = calibrated
        self.taps = firwin2(2 * delay + 1, frequency, response, fs=1).astype(np.float32)
        self.filter_history = np.zeros(len(self.taps) - 1, dtype=np.complex64)
        self.consumed = len(iq)
        self.tail_size = int(np.ceil(24 * self.period)) + delay
        filtered = self._filter(iq)

        # Tie the tracking rotation to the verified acquisition.
        symbols = acquisition.symbols
        positions = first_sample + np.arange(len(symbols)) * self.period + delay
        valid = (positions >= 2 * delay) & (positions < len(filtered) - 1)
        at_ticks = np.interp(positions[valid], np.arange(len(filtered)), filtered)
        anchor = symbols[valid]
        if self.carrier_aided:
            anchor, at_ticks = anchor[-128:], at_ticks[-128:]
        self.rotation = float(np.angle(np.vdot(anchor, at_ticks)))
        self.next_symbol = first_sample + len(symbols) * self.period
        self.tail = filtered[-self.tail_size:]

    @classmethod
    def from_acquisition(
        cls, iq: np.ndarray, sample_rate: float, modulation: str, acquisition: StandaloneDemodulation,
        quiet_spectrum=None,
    ) -> _LinearTracker | None:
        first_sample = acquisition.first_symbol_sample
        if (modulation not in cls.modulations or first_sample is None
                or acquisition.symbols is None or len(acquisition.symbols) < 256):
            return None
        return cls(iq, sample_rate, modulation, acquisition, first_sample, quiet_spectrum)

    def _filter(self, iq):
        oscillator = self.phase + 2 * np.pi * self.rate * np.arange(len(iq))
        mixed = (iq - iq.mean()) * np.exp((-1j * oscillator).astype(np.complex64))
        self.phase = (self.phase + 2 * np.pi * self.rate * len(iq)) % (2 * np.pi)
        samples = np.concatenate((self.filter_history, mixed))
        self.filter_history = samples[-(len(self.taps) - 1):].copy()
        return oaconvolve(samples, self.taps, mode="valid")

    @staticmethod
    def _interpolate(samples, positions):
        lower = positions.astype(np.intp)
        fraction = (positions - lower).astype(np.float32)
        upper = np.minimum(lower + 1, len(samples) - 1)
        return samples[lower] + fraction * (samples[upper] - samples[lower])

    def _phase_observations(self, filtered, ticks, *, allow_weak_tail=False):
        symbols = self._interpolate(filtered, ticks)
        amplitude = float(np.sqrt(np.mean(np.abs(symbols)**2)))
        if amplitude <= 1e-12:
            return None
        symbols /= amplitude
        unit = symbols / np.maximum(np.abs(symbols), .20)
        harmonic = unit * unit
        for _ in range(self.order.bit_length() - 2):
            harmonic *= harmonic
        group_size = 1024 if self.order == 4 else 512
        if self.carrier_aided:
            group_size = 128
        groups = np.array_split(harmonic, max(1, len(symbols) // group_size))
        moments = np.array([group.mean() for group in groups])
        coherence = np.abs(moments)
        floor = {2: .22, 4: .06, 8: .13}[self.order]
        good = coherence >= floor
        lengths = np.array([len(group) for group in groups])
        if allow_weak_tail and np.count_nonzero(good) >= 3:
            # A fade at EOF should not discard the verified prefix of the
            # final window. Bridge at most one missing phase observation.
            loss = np.flatnonzero(~(good[:-1] | good[1:]))
            if len(loss):
                reliable = np.flatnonzero(good[:loss[0]])
                if len(reliable) < 3:
                    return None
                stop = reliable[-1] + 1
                lengths = lengths[:stop]
                good, coherence, moments = good[:stop], coherence[:stop], moments[:stop]
                symbols = symbols[:lengths.sum()]
        # The grid is already acquired. Isolated weak groups can be bridged
        # by the surrounding carrier observations without resetting the clock.
        required_fraction = .5 if allow_weak_tail or self.modulation == "qpsk" else .75
        if np.mean(good) < required_fraction or np.median(coherence) < floor:
            return None
        centers = (np.cumsum(lengths) - .5 * lengths)[good]
        return symbols, amplitude, centers, moments[good], np.median(coherence)

    def recover(self, iq: np.ndarray, *, final=False) -> StandaloneDemodulation | None:
        if not np.isfinite(iq).all():
            return None
        filtered = np.concatenate((self.tail, self._filter(iq)))
        start = self.consumed - len(self.tail)
        self.consumed += len(iq)
        self.tail = filtered[-self.tail_size:]
        first = self.next_symbol + self.delay - start
        lookahead = self.period / 4
        span = len(filtered) - 1 - lookahead - first
        ticks = first + self.period * np.arange(max(0, int(np.ceil(span / self.period))))
        if len(ticks) < 16:
            return None
        allow_weak_tail = final and self.carrier_aided
        observations = self._phase_observations(filtered, ticks, allow_weak_tail=allow_weak_tail)
        if observations is None:
            # Look for the same symbol grid nearby before falling back to a
            # new blind acquisition with an independent phase ambiguity.
            limits = (lookahead - ticks[0], len(filtered) - 1 - lookahead - ticks[-1])
            offsets = np.clip(self.period * np.array([-.25, -.125, .125, .25]), *limits)
            best_offset = 0.
            for offset in np.unique(offsets):
                if abs(offset) < .01 * self.period:
                    continue
                trial = self._phase_observations(filtered, ticks + offset, allow_weak_tail=allow_weak_tail)
                if trial is not None and (observations is None or trial[-1] > observations[-1]):
                    observations, best_offset = trial, offset
            if observations is None:
                return None
            ticks += best_offset
        symbols, amplitude, centers, moments, _ = observations
        ticks = ticks[:len(symbols)]
        # Tie the carrier correction to the previous phase ambiguity.
        phase = np.unwrap(np.r_[self.order * self.rotation, np.angle(moments) - self.order * self.reference])
        phase /= self.order
        residual = np.interp(np.arange(len(symbols)), np.r_[0, centers], phase)
        corrected = symbols * np.exp((-1j * residual).astype(np.complex64))
        self.rotation = float(phase[-1] % (2 * np.pi))
        if len(centers) >= 3:
            drift = (phase[-1] - phase[1]) / ((centers[-1] - centers[0]) * self.period)
            self.rate += .20 * drift / (2 * np.pi)

        # Early/late energy gives a small clock correction around the already
        # acquired grid. The bounded integrator tracks sample-clock drift.
        early = self._interpolate(filtered, ticks - lookahead)
        late = self._interpolate(filtered, ticks + lookahead)
        error = np.clip(np.mean(np.abs(late)**2 - np.abs(early)**2) / amplitude**2, -.2, .2)
        self.next_symbol = start + ticks[-1] - self.delay + self.period + .35 * self.period * error
        self.period = float(np.clip(self.period + .02 * self.period * error / len(ticks),
                                    .998 * self.nominal_period, 1.002 * self.nominal_period))
        preview = SymbolPreview(corrected, self.rate * self.sample_rate, self.sample_rate / self.period,
                                start + ticks[0] - self.delay - (self.consumed - len(iq)))
        return self._pack(preview)


class PskTracker(_LinearTracker):
    modulations = ("bpsk", "qpsk", "8psk")
    transition_baud = (.35, .68)

    def _pack(self, preview):
        return pack_psk(preview, self.modulation, clock_source="tracked")


class QamTracker(_LinearTracker):
    modulations = ("16qam", "64qam")
    transition_baud = (.325, .675)

    def __init__(self, iq, sample_rate, modulation, acquisition, first_sample, quiet_spectrum=None):
        super().__init__(iq, sample_rate, modulation, acquisition, first_sample, quiet_spectrum)
        # Preserve the noise-corrected constellation gain from acquisition.
        self.lattice_gain = float(np.sqrt(np.mean(np.abs(acquisition.symbols)**2)))

    def _pack(self, preview):
        preview = replace(preview, symbols=preview.symbols * self.lattice_gain)
        return pack_qam(preview, self.modulation, clock_source="tracked")
