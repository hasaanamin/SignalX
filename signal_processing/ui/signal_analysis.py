"""IQ recall, adaptive spectrograms, and measurements for the analysis tabs."""

from dataclasses import dataclass
from math import ceil
from pathlib import Path

import numpy as np
from scipy.fft import fft, fftfreq, fftshift, ifft
from scipy.ndimage import uniform_filter1d

from signal_processing.capture.iq_recording import map_cf32, open_sigmf
from signal_processing.core import IQBlock, StreamInfo
from signal_processing.transforms.frequency import compute_instantaneous_frequency
from signal_processing.transforms.phase import compute_phase
from signal_processing.transforms.power import compute_power
from signal_processing.ui.wideband_data import Capture

MAX_ANALYSIS_SAMPLES = 2_000_000
DEMO_RATE_HZ = 1_000_000
PULSE_DEMO_RECORDING = Path(__file__).resolve().parents[2] / "data/demo/pulse_chirps.sigmf-meta"
MIN_FFT = 32
MAX_FFT = 8192


@dataclass(frozen=True)
class WaterfallView:
    frequencies_hz: np.ndarray
    power_db: np.ndarray
    spectrum_db: np.ndarray
    start_s: float
    stop_s: float
    bin_hz: float
    fft_size: int


@dataclass(frozen=True)
class SelectionAnalysis:
    capture: Capture
    frequencies_hz: np.ndarray
    spectrum_db: np.ndarray
    power_db: np.ndarray
    time_s: np.ndarray
    baseband_iq: np.ndarray
    mean_dbfs: float


@dataclass(frozen=True)
class Pulse:
    start: int
    stop: int
    peak_dbfs: float
    rise_s: float | None
    fall_s: float | None
    pri_s: float | None
    truncated: bool


@dataclass(frozen=True)
class PulseAnalysis:
    capture: Capture
    envelope_db: np.ndarray
    threshold_dbfs: float
    pulses: tuple[Pulse, ...]
    count: int


@dataclass(frozen=True)
class PulseTraces:
    time_s: np.ndarray
    power_db: np.ndarray
    phase_rad: np.ndarray
    frequency_hz: np.ndarray
    spectrum_hz: np.ndarray
    spectrum_db: np.ndarray


def open_capture(path: Path, rate_hz=None):
    if path.suffix.lower() == ".sigmf-meta":
        iq, rate_hz, origin, center = open_sigmf(path)
        return Capture(path.stem, rate_hz, iq, origin, center)
    if not rate_hz or rate_hz < 0:
        raise ValueError("Enter the complex sample rate for this IQ file.")
    if path.suffix.lower() == ".cf32":
        iq = map_cf32(path)
    elif path.suffix.lower() == ".npy":
        iq = np.load(path, mmap_mode="r", allow_pickle=False)
        if iq.ndim != 1 or not np.iscomplexobj(iq):
            raise ValueError("Choose a one-dimensional NumPy file containing complex IQ samples.")
    else:
        raise ValueError("Open a SigMF metadata file, .cf32, or complex .npy recording.")
    return Capture(path.name, rate_hz, iq)


def pulse_demo():
    """A repeatable train of shaped linear chirps and a weaker adjacent tone."""
    rng = np.random.default_rng(248)
    count = 60_000
    iq = (.002 * (rng.standard_normal(count) + 1j * rng.standard_normal(count))).astype(np.complex64)
    time = np.arange(count) / DEMO_RATE_HZ
    iq += .007 * np.exp(-2j * np.pi * 240_000 * time)
    local = np.arange(1400) / DEMO_RATE_HZ
    phase = 2 * np.pi * (55_000 * local + 45_000 * local**2 / local[-1])
    ramp = np.sin(np.linspace(0, np.pi / 2, 100)) ** 2
    envelope = np.r_[ramp, np.ones(len(local) - 2 * len(ramp)), ramp[::-1]]
    for start in range(2200, 58_000, 5000):
        iq[start:start + len(local)] += .42 * envelope * np.exp(1j * phase)
    return Capture("Pulsed chirp demo", DEMO_RATE_HZ, iq)


def stream_pulse_demo(recorder):
    """Feed a timed demo through the same positioned-block recorder as Pluto."""
    capture = pulse_demo()
    stream = StreamInfo("pulse-demo", "synthetic", capture.rate_hz)
    start = sequence = 0
    try:
        while not recorder.input_done.is_set():
            index = start % len(capture.iq)
            samples = capture.iq[index:index + 8192]
            recorder.offer(IQBlock(stream, sequence, start, None, samples))
            start += len(samples)
            sequence += 1
            recorder.input_done.wait(len(samples) / capture.rate_hz)
    except Exception as exc:
        recorder.finish(str(exc))


def _db(power):
    return 10 * np.log10(np.maximum(power, 1e-20))


def _sample_bounds(capture, start_s, stop_s):
    rate = capture.rate_hz
    start = max(0, min(len(capture.iq), round(start_s * rate)))
    stop = max(start, min(len(capture.iq), round(stop_s * rate)))
    return start, stop


def _power_of_two_at_most(value):
    return 1 << (int(value).bit_length() - 1)


def _frame_psd(iq, rate, size, starts):
    window = np.hanning(size).astype(np.float32)
    windows = np.lib.stride_tricks.sliding_window_view(iq, size)
    density = np.empty((len(starts), size), dtype=np.float64)
    normalization = rate * np.square(window).sum()
    for begin in range(0, len(starts), 16):
        chosen = windows[starts[begin:begin + 16]].astype(np.complex128, copy=False)
        bins = fftshift(fft(chosen * window, axis=-1), axes=-1)
        density[begin:begin + len(bins)] = np.square(np.abs(bins)) / normalization
    if not np.isfinite(density).all():
        raise ValueError("The selected IQ contains samples outside the numeric range of the spectrum.")
    return density


def waterfall_view(capture: Capture, start_s, stop_s, lower_hz, upper_hz):
    rate = capture.rate_hz
    start, stop = _sample_bounds(capture, start_s, stop_s)
    count = stop - start
    if len(capture.iq) < MIN_FFT or count < 1:
        raise ValueError(f"The waterfall requires at least {MIN_FFT} IQ samples in the recording.")
    span = max(1, upper_hz - lower_hz)
    requested = min(MAX_FFT, max(512, ceil(1024 * rate / span)))
    size = _power_of_two_at_most(min(len(capture.iq), requested, max(MIN_FFT, count // 6)))
    rows = min(220, max(1, ceil(count / max(1, size // 4))))
    centers = start + (np.arange(rows) + .5) * count / rows
    starts = np.clip(np.rint(centers - size / 2).astype(int), 0, len(capture.iq) - size)
    all_power = _frame_psd(capture.iq, rate, size, starts)
    frequencies = fftshift(fftfreq(size, 1 / rate))
    bin_hz = rate / size
    keep = (frequencies + bin_hz / 2 >= lower_hz) & (frequencies - bin_hz / 2 <= upper_hz)
    if not keep.any():
        keep[np.argmin(np.abs(frequencies - (lower_hz + upper_hz) / 2))] = True
    visible_power = all_power[:, keep]
    return WaterfallView(frequencies[keep], _db(visible_power), _db(visible_power.mean(axis=0)),
                         start / rate, stop / rate, bin_hz, size)


def spectrum_trace(iq, rate):
    size = _power_of_two_at_most(min(4096, len(iq)))
    if size < 4:
        return np.empty(0), np.empty(0)
    frame_count = min(64, max(1, len(iq) // size * 2 - 1))
    starts = np.linspace(0, len(iq) - size, frame_count, dtype=int)
    density = _frame_psd(iq, rate, size, starts).mean(axis=0)
    return fftshift(fftfreq(size, 1 / rate)), _db(density)


def analyze_selection(capture: Capture, start_s, stop_s, lower_hz, upper_hz):
    start, stop = _sample_bounds(capture, start_s, stop_s)
    count = stop - start
    if count < MIN_FFT:
        raise ValueError(f"Select a time interval containing at least {MIN_FFT} IQ samples.")
    if count > MAX_ANALYSIS_SAMPLES:
        raise ValueError(f"Select a shorter time interval for the waveform graphs ({MAX_ANALYSIS_SAMPLES:,} samples max).")

    rate = capture.rate_hz
    lower_hz, upper_hz = max(-rate / 2, lower_hz), min(rate / 2, upper_hz)
    if lower_hz >= upper_hz:
        raise ValueError("Select a band with positive width inside the recording.")
    if lower_hz == -rate / 2 and upper_hz == rate / 2:
        samples = capture.iq[start:stop]
    else:
        padding = min(4096, count // 4)
        begin, end = max(0, start - padding), min(len(capture.iq), stop + padding)
        transformed = fft(capture.iq[begin:end].astype(np.complex128, copy=False))
        frequencies = fftfreq(len(transformed), 1 / rate)
        mask = (frequencies >= lower_hz) & (frequencies < upper_hz)
        if not mask.any():
            raise ValueError("Select a wider band or a longer time interval for this frequency resolution.")
        transformed[~mask] = 0
        samples = ifft(transformed)[start - begin:stop - begin]
    power = compute_power(samples)
    frequency, density = spectrum_trace(samples, rate)
    points = np.arange(0, count, max(1, ceil(count / 3000)))
    scatter = samples[points] * np.exp(-1j * np.pi * (lower_hz + upper_hz) * (start + points) / rate)
    gated = Capture(capture.name, rate, samples, capture.start_sample + start, capture.center_hz)
    return SelectionAnalysis(gated, frequency, density, _db(power), (start + np.arange(count)) / rate,
                             scatter, float(_db(power.mean())))


def _crossing(values, level, rising):
    before, after = values[:-1], values[1:]
    candidates = np.flatnonzero((before < level) & (after >= level) if rising
                                else (before >= level) & (after < level))
    if not len(candidates):
        return None
    index = candidates[-1 if rising else 0]
    return index + (level - before[index]) / (after[index] - before[index])


def _edge_time(values, baseline, top, rising, rate):
    if top <= baseline:
        return None
    low = _crossing(values, baseline + .1 * (top - baseline), rising)
    high = _crossing(values, baseline + .9 * (top - baseline), rising)
    return abs(high - low) / rate if low is not None and high is not None else None


def analyze_pulses(capture: Capture, min_width_us, threshold_dbfs=None):
    rate = capture.rate_hz
    power = compute_power(capture.iq[:MAX_ANALYSIS_SAMPLES])
    minimum_samples = max(2, ceil(min_width_us * rate / 1e6))
    automatic = threshold_dbfs is None
    integration = max(64, minimum_samples // 2) if automatic else round(2e-6 * rate)
    smooth = max(1, min(integration, len(power)))
    envelope = uniform_filter1d(power, size=smooth, mode="nearest")
    baseline = max(0, float(np.percentile(envelope, 20)))
    if automatic:
        from signal_processing.detection.pulse_metrics import pulse_edges

        # Estimate the quiet distribution from the lower tail so on-time and
        # high-power transients have limited influence on the trigger.
        low, high = np.quantile(np.log(np.maximum(envelope, 1e-20)), [.05, .20])
        spread = (high - low) / .8032
        quiet_center = high + .8416 * spread
        baseline = float(np.exp(quiet_center))
        threshold = max(1e-20, float(np.exp(quiet_center + max(4.8 * spread, np.log(1.10)))))
        threshold_dbfs = float(10 * np.log10(threshold))
    active = envelope >= 10 ** (threshold_dbfs / 10)
    spans = np.flatnonzero(np.diff(active, prepend=False, append=False)).reshape(-1, 2)
    if automatic:
        refined = []
        for start, stop in spans:
            if stop - start < max(2, smooth // 8):
                continue
            left, right = max(0, start - smooth), min(len(envelope), stop + smooth)
            rise, fall = pulse_edges(envelope[left:right], baseline, start - left, stop - left)
            start = start if rise is None else int(round(left + rise))
            stop = stop if fall is None else int(round(left + fall))
            if refined and start <= refined[-1][1]:
                refined[-1][1] = max(stop, refined[-1][1])
            else:
                refined.append([start, stop])
        spans = np.asarray(refined, dtype=int).reshape(-1, 2)
    spans = spans[(spans[:, 1] - spans[:, 0]) >= minimum_samples]
    amplitude = np.sqrt(np.maximum(envelope, 0))
    base_amplitude = np.sqrt(baseline)
    pulses = []
    for index, (start, stop) in enumerate(spans[:400]):
        padding = max(4 * smooth, (stop - start) // 4)
        previous = spans[index - 1, 1] if index else 0
        following = spans[index + 1, 0] if index + 1 < len(spans) else len(power)
        left, right = max(previous, start - padding), min(following, stop + padding)
        pulse = amplitude[start:stop]
        top = np.percentile(pulse, 90)
        peak = start + int(np.argmax(pulse))
        rise = _edge_time(amplitude[left:peak + 1], base_amplitude, top, True, rate)
        fall = _edge_time(amplitude[peak:right], base_amplitude, top, False, rate)
        pri = (following - start) / rate if index + 1 < len(spans) else None
        pulses.append(Pulse(int(start), int(stop), float(_db(envelope[start:stop].max())),
                            rise, fall, pri, start == 0 or stop == len(power)))
    return PulseAnalysis(capture, _db(envelope), threshold_dbfs, tuple(pulses), len(spans))


def pulse_traces(analysis: PulseAnalysis, pulse: Pulse):
    capture = analysis.capture
    iq = capture.iq[pulse.start:pulse.stop]
    power = _db(compute_power(iq))
    phase = compute_phase(iq)
    frequency = compute_instantaneous_frequency(phase, capture.rate_hz, allow_gaps=True)
    bins, spectrum = spectrum_trace(iq, capture.rate_hz)
    time_s = np.arange(len(iq)) / capture.rate_hz
    relative_phase = np.where(phase.valid_mask, phase.unwrapped_rad - phase.unwrapped_rad[0], np.nan)
    return PulseTraces(time_s, power, relative_phase, frequency, bins, spectrum)
