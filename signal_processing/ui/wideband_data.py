"""IQ sources, spectrum snapshots and selected-channel analysis for the RF workspace."""

from collections import deque
from dataclasses import dataclass
from functools import cached_property
from os import environ
from pathlib import Path
from threading import Event, Lock, Thread

import numpy as np
from scipy.fft import fft, fftfreq, fftshift
from scipy.signal import firwin2, resample_poly, upfirdn

from signal_processing.capture.iq_recording import IQRecorder, open_sigmf
from signal_processing.channelization import isolate_band
from signal_processing.classification.receiver import (
    LTE_MIN_MS,
    LTE_WINDOW_MS,
    Classification,
    WaveformClassifier,
)
from signal_processing.classification.waveform_features import SAMPLE_RATE, WINDOW
from signal_processing.core import IQBlock, StreamInfo
from signal_processing.lte.synth import waveform
from signal_processing.sources.pluto_source import PlutoSourceFactory
from signal_processing.sources.streaming import SourceCancelled
from signal_processing.ui.demo_data import WAVEFORMS, _read_iq

CAPTURE_RATES = (1_000_000, 1_920_000, 2_000_000, 2_400_000, 3_840_000, 4_000_000,
                 5_000_000, 7_680_000, 8_000_000, 10_000_000, 12_000_000, 15_360_000, 20_000_000,
                 23_040_000, 30_720_000)
LIVE_RATES = tuple(rate for rate in CAPTURE_RATES if 1_920_000 <= rate <= 20_000_000)
CHANNEL_LTE_RATE = 1_920_000
AMC_WIDTH = (220_000, 500_000)
OTA_AMC_WIDTH = (100_000, 1_000_000)
NARROW_FSK_MINIMUM_HZ = 400
NARROW_FSK_RATES = (4_000, 8_000, 16_000, 25_000, 50_000, 100_000, 200_000)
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
    power_linear: np.ndarray
    average_db: np.ndarray
    max_hold_db: np.ndarray


@dataclass(frozen=True)
class ChannelAnalysis:
    rate_hz: int
    source_time_ms: float
    decision: Classification
    iq: np.ndarray


@dataclass(frozen=True)
class ChannelSelection:
    source: Capture
    time_ms: float
    lower_hz: float
    upper_hz: float
    history: Spectrum | None = None
    trace_name: str = "Selected row"
    trace_db: np.ndarray | None = None

    @property
    def is_lte_width(self):
        return LTE_WIDTH[0] <= self.upper_hz - self.lower_hz <= LTE_WIDTH[1]

    @property
    def center_hz(self):
        if self.source.center_hz is not None:
            return round(self.source.center_hz + (self.lower_hz + self.upper_hz) / 2)
        return None


@dataclass(frozen=True)
class DemoChannel:
    name: str
    center_hz: int
    width_hz: int
    start_ms: int
    end_ms: int
    psk_order: int | None = None


DEMO_CHANNELS = (
    DemoChannel("BPSK", -1_450_000, 360_000, 20, 230, 2),
    DemoChannel("QPSK", -650_000, 360_000, 45, 275, 4),
    DemoChannel("LTE", 1_100_000, 1_300_000, 30, 280),
)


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
    normalization = capture.rate_hz * np.square(window).sum()
    with np.errstate(over="ignore", invalid="ignore"):
        frame_power = np.square(np.abs(spectra))
        power = fftshift(frame_power.mean(axis=1), axes=-1) / normalization
    if not np.isfinite(power).all():
        raise ValueError("The IQ samples exceed the numeric range of the spectrum preview.")
    average = power.mean(axis=0, dtype=np.float64)
    maximum = fftshift(frame_power.max(axis=(0, 1))) / normalization
    frequencies = fftshift(fftfreq(FFT_SIZE, d=1 / capture.rate_hz))
    times = np.arange(rows + 1) * frames_per_row * FFT_SIZE * (1000 / capture.rate_hz)
    return Spectrum(frequencies, times, _display_db(power), power,
                    _display_db(average), _display_db(maximum))


def _display_db(power):
    return 10 * np.log10(np.maximum(power, 1e-20))


def waterfall_levels(spectrum):
    low, high = np.percentile(spectrum.power_db, (10, 99.7))
    return float(low), float(max(high, low + 1))


def recording(path, rate_hz, start_seconds):
    if path.suffix.lower() == ".sigmf-meta":
        iq, rate, origin, center = open_sigmf(path)
        start = round(start_seconds * rate)
        return Capture(path.name, rate, iq[start:start + rate], origin + start, center)
    start_sample = round(start_seconds * rate_hz)
    iq = _read_iq(path, rate_hz, start_sample=start_sample)
    return Capture(path.name, rate_hz, iq, start_sample)


def record_snapshot(path, capture):
    """Save the displayed raw capture to SigMF without replaying the source."""
    recorder = IQRecorder(path, capture.rate_hz, capture.center_hz, capture.name,
                          len(capture.iq), queue_blocks=1)

    def feed():
        try:
            stream = StreamInfo("wideband-recording", capture.name, capture.rate_hz, capture.center_hz)
            recorder.offer(IQBlock(stream, 0, capture.start_sample, None, capture.iq))
        except (TypeError, ValueError) as exc:
            recorder.finish(str(exc))

    Thread(target=feed, daemon=True, name="wideband-record-snapshot").start()
    return recorder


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
    for channel in DEMO_CHANNELS:
        start = channel.start_ms * rate // 1000
        length = (channel.end_ms - channel.start_ms) * rate // 1000
        if channel.psk_order is not None:
            order = channel.psk_order
            symbols = np.exp((2j * np.pi / order) * rng.integers(order, size=length // sps + 13))
            signal = upfirdn(taps, symbols, up=sps)[6 * sps:6 * sps + length]
        else:
            frames = (channel.end_ms - channel.start_ms) // 10
            signal = resample_poly(waveform(pci=42, frames=frames, rate=2_000_000, onset=0), 5, 2)
        signal *= .12 / np.sqrt(np.mean(np.abs(signal)**2))
        iq[start:start + len(signal)] += signal * np.exp((2j * np.pi * channel.center_hz / rate) * np.arange(len(signal)))
    return Capture("Simultaneous BPSK, QPSK and LTE", rate, iq)


def _prepare_channel(capture, time_ms, lower_hz, upper_hz, amc=None):
    width = upper_hz - lower_hz
    if capture.rf_bandwidth_hz is not None and max(abs(lower_hz), abs(upper_hz)) > capture.rf_bandwidth_hz / 2:
        raise ValueError("Select a band inside the configured Pluto RF bandwidth.")
    adaptive = amc is not None and amc.uses_ota_features
    amc_width = OTA_AMC_WIDTH if adaptive else AMC_WIDTH
    transition = None
    if adaptive and amc.narrow_fsk_samples and NARROW_FSK_MINIMUM_HZ <= width < amc_width[0]:
        transition = .11 * width
        rate = next(value for value in NARROW_FSK_RATES if value >= width + 2 * transition)
        rate = min(rate, capture.rate_hz)
        profile, guard = "standalone", None
        count = minimum = amc.narrow_fsk_samples
        if amc.uses_standalone_demodulation:
            count = max(count, min(32768, rate // 8))
        max_ms = count * 1000 / rate
    elif amc_width[0] <= width <= amc_width[1]:
        rate = 2 * SAMPLE_RATE if width > AMC_WIDTH[1] else SAMPLE_RATE
        profile = "standalone"
        guard = None if adaptive else (.37 * width, .46 * width)
        count = amc.capture_samples(rate, profile) if adaptive else WINDOW
        max_ms = count * 1000 / rate
        minimum = amc.minimum_standalone_samples if adaptive else WINDOW
    elif LTE_WIDTH[0] <= width <= LTE_WIDTH[1]:
        rate = CHANNEL_LTE_RATE
        profile = "lte"
        guard = None
        max_ms = LTE_WINDOW_MS
        minimum = rate * LTE_MIN_MS // 1000
    else:
        low, high = (hz / 1000 for hz in amc_width)
        if adaptive and amc.narrow_fsk_samples:
            low = NARROW_FSK_MINIMUM_HZ / 1000
        raise ValueError(f"Select {low:g}–{high:g} kHz for modulation, or 1.20–1.80 MHz centered on LTE.")

    filtered, source_time_ms = _filter_channel(capture, time_ms, lower_hz, upper_hz,
                                               rate, max_ms, transition)
    if len(filtered) < minimum:
        raise ValueError(f"Select an earlier time with at least {1000 * minimum / rate:g} ms of IQ remaining.")
    return filtered, rate, source_time_ms, profile, guard


def _filter_channel(capture, time_ms, lower_hz, upper_hz, rate, max_ms, transition=None):
    start = max(0, round(time_ms * capture.rate_hz / 1000))
    # Filter extra IQ around the requested start so the observation has no FIR edge transient.
    padding = capture.rate_hz // 1000
    if transition is not None:
        padding = max(padding, round(8 * capture.rate_hz / transition))
    begin = max(0, start - padding)
    end = start + int(np.ceil(max_ms * capture.rate_hz / 1000)) + 2 * padding
    filtered, leading = isolate_band(capture.iq[begin:end], capture.rate_hz, lower_hz, upper_hz, rate,
                                     transition_hz=transition)
    skip = max(0, (start - begin) * rate // capture.rate_hz - leading)
    filtered = filtered[skip:skip + round(max_ms * rate / 1000)]
    source_time_ms = (capture.start_sample + begin) * 1000 / capture.rate_hz + (leading + skip) * 1000 / rate
    return filtered, source_time_ms


def inspect_selection(selection):
    """Isolate IQ for display and downstream analysis without running AMC."""
    capture, time_ms, lo, hi = (selection.source, selection.time_ms,
                                selection.lower_hz, selection.upper_hz)
    if selection.is_lte_width and capture.rate_hz >= CHANNEL_LTE_RATE:
        rate = CHANNEL_LTE_RATE
    else:
        # Use an integer decimation factor to keep the resampler filter bounded.
        target = max(48_000, round(2 * (hi - lo)))
        maximum = min(128, max(1, capture.rate_hz // target))
        factor = next(value for value in range(maximum, 0, -1) if capture.rate_hz % value == 0)
        rate = capture.rate_hz // factor
    clearance = min(capture.rate_hz / 2 - max(abs(lo), abs(hi)), (rate - (hi - lo)) / 2)
    transition = min(float(np.clip(.1 * (hi - lo), 10_000, 40_000)), .9 * clearance)
    iq, source_time_ms = _filter_channel(capture, time_ms, lo, hi, rate, LTE_WINDOW_MS, transition)
    if not len(iq):
        raise ValueError("Select an earlier point with more IQ remaining.")
    return Capture(capture.name, rate, iq, round(source_time_ms * rate / 1000), selection.center_hz)


class ChannelAnalyzer:
    """Keep the existing classifiers warm on one analysis worker."""

    def __init__(self, model_path=None):
        configured = model_path or environ.get("SIGNALX_AMC_CHECKPOINT")
        self._amc_path = (Path(configured) if configured else
                          WAVEFORMS / "positive_snr_release" / "model.joblib")

    @cached_property
    def _amc(self):
        if not self._amc_path.is_file():
            raise ValueError(f"Standalone analysis requires the local checkpoint at {self._amc_path}.")
        return WaveformClassifier(self._amc_path)

    @cached_property
    def _lte(self):
        return WaveformClassifier()

    def analyze(self, capture, time_ms, lower_hz, upper_hz, *, include_evidence=False):
        wide = LTE_WIDTH[0] <= upper_hz - lower_hz <= LTE_WIDTH[1]
        amc = None if wide else self._amc
        filtered, rate, source_time_ms, profile, guard = _prepare_channel(
            capture, time_ms, lower_hz, upper_hz, amc=amc)
        classifier = self._amc if profile == "standalone" else self._lte
        decision = classifier.classify_iq(filtered, rate, capture_id=capture.name,
                                            profile=profile, noise_guard_hz=guard, channelized=True,
                                            include_evidence=include_evidence)
        return ChannelAnalysis(rate, source_time_ms, decision, filtered)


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
        self._recorder = None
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
                        recorder = self._recorder
                    if recorder is not None:
                        recorder.offer(block)
            finally:
                source.close()
        except SourceCancelled:
            if not self._stop.is_set():
                self.error = "Pluto acquisition was cancelled."
        except Exception as exc:
            if not self._stop.is_set():
                self.error = str(exc)
        finally:
            self._stop.set()
            with self._lock:
                if self._recorder is not None:
                    self._recorder.finish(self.error or "Pluto stopped before recording finished.")

    def start_recording(self, path, seconds):
        with self._lock:
            if self._stop.is_set():
                raise ValueError(self.error or "Start Pluto before recording.")
            if self._recorder is not None and not self._recorder.done.is_set():
                raise ValueError("A Pluto recording is already in progress.")
            queue_blocks = min(256, max(8, round(.5 * self.rate / self.factory.block_size)))
            self._recorder = IQRecorder(path, self.rate, self.frequency, "Pluto SDR",
                                        round(seconds * self.rate), queue_blocks=queue_blocks)
            return self._recorder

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
