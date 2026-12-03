"""IQ sources, spectrum snapshots and selected-channel analysis for the RF workspace."""

from collections import deque
from dataclasses import dataclass
from functools import cached_property
from threading import Event, Lock, Thread

import numpy as np
from scipy.fft import fft, fftfreq, fftshift
from scipy.signal import firwin2, resample_poly, upfirdn

from signal_processing.channelization import isolate_band
from signal_processing.classification.receiver import (
    LTE_MIN_MS,
    LTE_WINDOW_MS,
    Classification,
    WaveformClassifier,
)
from signal_processing.classification.waveform_features import SAMPLE_RATE, WINDOW
from signal_processing.core import StreamInfo
from signal_processing.lte.synth import waveform
from signal_processing.sources.pluto_source import PlutoSourceFactory
from signal_processing.sources.streaming import SourceCancelled
from signal_processing.ui.demo_data import WAVEFORMS, _read_iq

CAPTURE_RATES = (1_000_000, 1_920_000, 2_000_000, 2_400_000, 3_840_000, 4_000_000,
                 5_000_000, 7_680_000, 8_000_000, 10_000_000, 12_000_000, 15_360_000, 20_000_000)
LIVE_RATES = tuple(rate for rate in CAPTURE_RATES if rate >= 1_920_000)
CHANNEL_LTE_RATE = 1_920_000
AMC_WIDTH = (220_000, 500_000)
LTE_WIDTH = (1_200_000, 1_800_000)
FFT_SIZE = 1024


@dataclass(frozen=True)
class Capture:
    name: str
    rate_hz: int
    iq: np.ndarray
    start_sample: int = 0
    center_hz: int | None = None
    rf_bandwidth_hz: int | None = None


@dataclass(frozen=True)
class Spectrum:
    frequency_hz: np.ndarray
    row_times_ms: np.ndarray
    power_db: np.ndarray


@dataclass(frozen=True)
class ChannelAnalysis:
    rate_hz: int
    source_time_ms: float
    decision: Classification


def preview(capture):
    frame_count = len(capture.iq) // FFT_SIZE
    if frame_count < 1:
        raise ValueError(f"A spectrum needs at least {FFT_SIZE:,} complex samples.")
    frames_per_row = max(1, (frame_count + 159) // 160)
    rows = frame_count // frames_per_row
    frames = capture.iq[:rows * frames_per_row * FFT_SIZE].reshape(rows, frames_per_row, FFT_SIZE)
    # Bound the display cost independently of the rate. Raw IQ stays intact for analysis.
    stride = max(1, (frames_per_row + 7) // 8)
    window = np.hanning(FFT_SIZE).astype(np.float32)
    spectra = fft(frames[:, ::stride] * window, axis=-1)
    power = np.square(np.abs(spectra)).mean(axis=1) / (capture.rate_hz * np.square(window).sum())
    frequencies = fftshift(fftfreq(FFT_SIZE, d=1 / capture.rate_hz))
    times = np.arange(rows + 1) * frames_per_row * FFT_SIZE * (1000 / capture.rate_hz)
    return Spectrum(frequencies, times, 10 * np.log10(np.maximum(fftshift(power, axes=-1), 1e-20)))


def recording(path, rate_hz, start_seconds):
    start_sample = round(start_seconds * rate_hz)
    iq = _read_iq(path, rate_hz, start_sample=start_sample)
    return Capture(path.name, rate_hz, iq, start_sample)


def example():
    """Place three known, concurrent signals at distinct offsets in one 5 MS/s capture."""
    rate = 5_000_000
    count = rate * 300 // 1000
    rng = np.random.default_rng(140)
    iq = (.012 * (rng.standard_normal(count) + 1j * rng.standard_normal(count))).astype(np.complex64)
    sps = 40
    baud = rate / sps
    taps = firwin2(12 * sps + 1, [0, .325 * baud, .5 * baud, .675 * baud, rate / 2],
                   [1, 1, np.sqrt(.5), 0, 0], fs=rate)
    for order, frequency, start_ms, end_ms in ((2, -1_450_000, 20, 230), (4, -650_000, 45, 275)):
        start, end = start_ms * rate // 1000, end_ms * rate // 1000
        symbols = np.exp((2j * np.pi / order) * rng.integers(order, size=(end - start) // sps + 13))
        signal = upfirdn(taps, symbols, up=sps)[6 * sps:6 * sps + end - start]
        signal *= .12 / np.sqrt(np.mean(np.abs(signal)**2))
        iq[start:end] += signal * np.exp((2j * np.pi * frequency / rate) * np.arange(end - start))
    cell = resample_poly(waveform(pci=42, frames=28, rate=2_000_000, onset=0), 5, 2)
    cell *= .12 / np.sqrt(np.mean(np.abs(cell)**2))
    iq[:len(cell)] += cell * np.exp((2j * np.pi * 1_100_000 / rate) * np.arange(len(cell)))
    return Capture("Simultaneous BPSK, QPSK and LTE", rate, iq)


def _prepare_channel(capture, time_ms, lower_hz, upper_hz):
    width = upper_hz - lower_hz
    if capture.rf_bandwidth_hz is not None and max(abs(lower_hz), abs(upper_hz)) > capture.rf_bandwidth_hz / 2:
        raise ValueError("Select a band inside the configured Pluto RF bandwidth.")
    if AMC_WIDTH[0] <= width <= AMC_WIDTH[1]:
        rate = SAMPLE_RATE
        profile = "standalone"
        guard = (.37 * width, .46 * width)
        max_ms = WINDOW * 1000 / rate
        minimum = WINDOW
    elif LTE_WIDTH[0] <= width <= LTE_WIDTH[1]:
        rate = CHANNEL_LTE_RATE
        profile = "lte"
        guard = None
        max_ms = LTE_WINDOW_MS
        minimum = rate * LTE_MIN_MS // 1000
    else:
        raise ValueError("Select 220–500 kHz for modulation, or 1.20–1.80 MHz centered on an LTE carrier.")

    start = max(0, round(time_ms * capture.rate_hz / 1000))
    # Filter extra IQ around the requested start so the observation has no FIR edge transient.
    padding = capture.rate_hz // 1000
    begin = max(0, start - padding)
    end = start + int(np.ceil(max_ms * capture.rate_hz / 1000)) + 2 * padding
    filtered, leading = isolate_band(capture.iq[begin:end], capture.rate_hz, lower_hz, upper_hz, rate)
    skip = max(0, (start - begin) * rate // capture.rate_hz - leading)
    filtered = filtered[skip:skip + round(max_ms * rate / 1000)]
    if len(filtered) < minimum:
        raise ValueError(f"Select an earlier time with at least {1000 * minimum / rate:g} ms of IQ remaining.")
    source_time_ms = (capture.start_sample + begin) * 1000 / capture.rate_hz + (leading + skip) * 1000 / rate
    return filtered, rate, source_time_ms, profile, guard


class ChannelAnalyzer:
    """Keep the existing classifiers warm on one analysis worker."""

    @cached_property
    def _amc(self):
        checkpoint = WAVEFORMS / "positive_snr_release" / "model.joblib"
        if not checkpoint.is_file():
            raise ValueError(f"Standalone analysis requires the local checkpoint at {checkpoint}.")
        return WaveformClassifier(checkpoint)

    @cached_property
    def _lte(self):
        return WaveformClassifier()

    def analyze(self, capture, time_ms, lower_hz, upper_hz):
        filtered, rate, source_time_ms, profile, guard = _prepare_channel(capture, time_ms, lower_hz, upper_hz)
        classifier = self._amc if profile == "standalone" else self._lte
        decision = classifier.classify_iq(filtered, rate, capture_id=capture.name,
                                          profile=profile, noise_guard_hz=guard)
        return ChannelAnalysis(rate, source_time_ms, decision)


class PlutoMonitor:
    """Drain the receiver while the UI displays or analyzes a frozen IQ snapshot."""

    def __init__(self, uri, frequency_hz, rate_hz, bandwidth_hz, gain_db):
        stream = StreamInfo("wideband", "pluto-rx", rate_hz, frequency_hz)
        self.factory = PlutoSourceFactory(uri, stream, rf_bandwidth_hz=bandwidth_hz,
                                          gain_db=gain_db, wideband=True)
        self.rate = rate_hz
        self.frequency = frequency_hz
        self.bandwidth = bandwidth_hz
        self._limit = (rate_hz * 3 // 10 + self.factory.block_size - 1) // self.factory.block_size
        self._blocks = deque(maxlen=self._limit)
        self._lock = Lock()
        self._stop = Event()
        self.error = None
        self._thread = Thread(target=self._receive, daemon=True, name="wideband-pluto")
        self._thread.start()

    def _receive(self):
        try:
            source = self.factory()
            try:
                self.bandwidth = source.snapshot().rf_bandwidth_hz
                next_sample = 0
                while not self._stop.is_set():
                    envelope = source.read_envelope()
                    if envelope is None:
                        raise RuntimeError("Pluto input ended.")
                    block = envelope.block
                    if block.start_sample != next_sample or block.dropped_samples_before or block.overflow:
                        raise RuntimeError("Pluto reported an IQ discontinuity.")
                    next_sample = block.end_sample
                    with self._lock:
                        self._blocks.append(block)
            finally:
                source.close()
        except SourceCancelled:
            if not self._stop.is_set():
                self.error = "Pluto acquisition was cancelled."
        except Exception as exc:
            if not self._stop.is_set():
                self.error = str(exc)

    def snapshot(self, after_sample):
        with self._lock:
            if not self._blocks or self._blocks[-1].end_sample <= after_sample:
                return None
            blocks = tuple(self._blocks)
        return Capture("Pluto SDR", self.rate, np.concatenate([block.iq for block in blocks]),
                       blocks[0].start_sample, self.frequency, self.bandwidth)

    @property
    def stopped(self):
        return not self._thread.is_alive()

    def stop(self):
        self._stop.set()
